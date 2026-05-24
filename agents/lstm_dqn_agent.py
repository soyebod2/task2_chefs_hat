"""
LSTM-DQN Agent — Partial Observability Variant (ID mod 7 = 4)
=============================================================

Core idea
---------
The board state (obs[0:11]) is **hidden** from this agent, simulating
real-world partial observability (e.g. a player cannot see all cards
that have already been played).

A memoryless agent presented with only hand cards + valid actions has
insufficient context to play well.  An LSTM-DQN addresses this by
maintaining a running summary of the last `seq_len` observations,
allowing the network to infer board state from the *history* of
observed actions and hands.

Training strategy
-----------------
• A rolling history window (deque of `seq_len` partial obs) is kept
  in-episode.
• Each transition stores (obs_window, action, reward, next_obs_window).
• The LSTM processes the full window at each forward pass; the last
  time-step output feeds the Q-value head.
• Between training batches the LSTM hidden state is re-computed from
  scratch (TBPTT is not used here for simplicity; seq_len acts as the
  truncation horizon).
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ChefsHatGym.agents.base_classes.chefs_hat_player import ChefsHatPlayer

from agents.networks import LSTMQNetwork
from agents.replay_buffer import SequenceReplayBuffer


OBS_DIM = 228
ACTION_DIM = 200
BOARD_SLICE = slice(0, 11)


class LSTMDQNAgent(ChefsHatPlayer):
    """
    LSTM-DQN agent that operates under partial observability.

    Parameters
    ----------
    name          : unique agent name
    seq_len       : history window length fed to LSTM (default 5)
    lstm_hidden   : LSTM hidden units
    lr            : learning rate
    gamma         : discount factor
    epsilon_start : initial exploration rate
    epsilon_end   : minimum exploration rate
    epsilon_decay : multiplicative decay per match
    batch_size    : replay-buffer batch size
    buffer_size   : max replay-buffer capacity
    target_update : matches between target-network syncs
    """

    suffix = "LSTM_DQN"

    def __init__(
        self,
        name: str,
        seq_len: int = 5,
        lstm_hidden: int = 256,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        buffer_size: int = 10_000,
        target_update: int = 10,
        this_agent_folder: str = "",
        verbose_console: bool = False,
        verbose_log: bool = False,
        log_directory: str = "",
        use_sufix: bool = True,
    ):
        super().__init__(
            self.suffix,
            name,
            this_agent_folder,
            verbose_console,
            verbose_log,
            log_directory,
            use_sufix,
        )

        self.seq_len = seq_len
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update

        # Exploration
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Networks
        self.device = torch.device("cpu")
        self.policy_net = LSTMQNetwork(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM, lstm_hidden=lstm_hidden
        ).to(self.device)
        self.target_net = LSTMQNetwork(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM, lstm_hidden=lstm_hidden
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.buffer = SequenceReplayBuffer(buffer_size, seq_len)

        # In-episode state
        self._obs_history: deque = deque(maxlen=seq_len)
        self._last_window = None
        self._last_action = None
        self._lstm_hidden = None   # maintained across steps in the same match

        # Metrics
        self.episode_count = 0
        self.episode_rewards = []
        self.episode_losses = []
        self.match_scores = []
        self._ep_reward = 0.0
        self._ep_loss = []

    # ------------------------------------------------------------------ #
    #   Observation helpers                                               #
    # ------------------------------------------------------------------ #

    def _partial_obs(self, obs) -> np.ndarray:
        """Mask board-state dimensions (partial observability)."""
        obs_np = np.array(obs, dtype=np.float32)
        obs_np[BOARD_SLICE] = 0.0
        return obs_np

    def _get_window(self) -> np.ndarray:
        """
        Return (seq_len, OBS_DIM) window.
        Pads with zeros at the start of the episode when history is short.
        """
        pad = self.seq_len - len(self._obs_history)
        padded = [np.zeros(OBS_DIM, dtype=np.float32)] * pad
        padded += list(self._obs_history)
        return np.array(padded, dtype=np.float32)

    # ------------------------------------------------------------------ #
    #   ChefsHatPlayer interface                                          #
    # ------------------------------------------------------------------ #

    def update_start_match(self, cards, players, starting_player):
        """Reset all per-match state."""
        self._obs_history.clear()
        self._last_window = None
        self._last_action = None
        self._lstm_hidden = None    # fresh LSTM state each match
        self._ep_reward = 0.0
        self._ep_loss = []

    def get_action(self, observations) -> np.ndarray:
        """ε-greedy action using LSTM over partial observation history."""
        partial = self._partial_obs(observations)
        self._obs_history.append(partial)
        window = self._get_window()
        self._last_window = window.copy()

        possible = np.where(np.array(observations[28:]) == 1)[0].tolist()
        if not possible:
            possible = [0]

        if random.random() < self.epsilon:
            action_idx = random.choice(possible)
        else:
            seq_t = torch.FloatTensor(window).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_vals, self._lstm_hidden = self.policy_net(
                    seq_t, self._lstm_hidden
                )
                # Detach hidden so gradients don't flow across episodes
                self._lstm_hidden = (
                    self._lstm_hidden[0].detach(),
                    self._lstm_hidden[1].detach(),
                )
            q_np = q_vals.squeeze(0).cpu().numpy()
            masked = np.full(ACTION_DIM, -1e9)
            masked[possible] = q_np[possible]
            action_idx = int(np.argmax(masked))

        self._last_action = action_idx
        action_vec = np.zeros(ACTION_DIM, dtype=np.float32)
        action_vec[action_idx] = 1.0
        return action_vec

    def get_reward(self, info: dict) -> float:
        """Shape a step reward from match info."""
        this_player = info.get("Author_Index", 0)
        finished_players = info.get("Finished_Players", [])
        match_score = info.get("Match_Score", {})

        if this_player in finished_players:
            try:
                score_vals = list(match_score.values()) if isinstance(match_score, dict) else list(match_score)
                position = 3 - score_vals[this_player]
                return 1.0 + 0.25 * max(0, position)
            except (IndexError, TypeError):
                return 1.0
        return 0.0

    def update_my_action(self, info: dict):
        """Store sequence transition and run a training step."""
        if self._last_window is None or self._last_action is None:
            return

        # Build next window after receiving the observation
        next_partial = self._partial_obs(
            info.get("Observation_After", [0.0] * OBS_DIM)
        )
        # Temporarily append to history to get next window
        self._obs_history.append(next_partial)
        next_window = self._get_window()
        # Revert — get_action will add it again properly on the next call
        self._obs_history.pop()

        reward = self.get_reward(info)
        done = info.get("Game_Over", False)

        self.buffer.push(
            self._last_window, self._last_action, reward, next_window, done
        )
        self._ep_reward += reward

        loss = self._train_step()
        if loss is not None:
            self._ep_loss.append(loss)

    def update_action_others(self, info: dict):
        pass

    def update_end_match(self, info: dict):
        """Decay exploration, sync target network, record metrics."""
        self.episode_count += 1
        self.episode_rewards.append(self._ep_reward)
        if self._ep_loss:
            self.episode_losses.append(float(np.mean(self._ep_loss)))

        self.match_scores.append(info.get("Match_Score", {}))
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        if self.episode_count % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def update_game_over(self):
        pass

    def get_exhanged_cards(self, cards, amount):
        return sorted(cards[-amount:])

    def update_exchange_cards(self, cards_sent, cards_received):
        pass

    def do_special_action(self, info, specialAction):
        return True

    def observe_special_action(self, action_type, player):
        pass

    # ------------------------------------------------------------------ #
    #   LSTM-DQN training step                                           #
    # ------------------------------------------------------------------ #

    def _train_step(self):
        if len(self.buffer) < self.batch_size:
            return None

        obs_seqs, acts, rews, next_seqs, dones = self.buffer.sample(self.batch_size)

        obs_t = torch.FloatTensor(obs_seqs).to(self.device)     # (B, T, obs_dim)
        act_t = torch.LongTensor(acts).to(self.device)          # (B,)
        rew_t = torch.FloatTensor(rews).to(self.device)         # (B,)
        next_t = torch.FloatTensor(next_seqs).to(self.device)   # (B, T, obs_dim)
        done_t = torch.FloatTensor(dones).to(self.device)       # (B,)

        # Q(s, a) from policy net
        q_all, _ = self.policy_net(obs_t)           # (B, action_dim)
        q_current = q_all.gather(1, act_t.unsqueeze(1)).squeeze(1)  # (B,)

        # max Q(s', a') from target net
        with torch.no_grad():
            q_next_all, _ = self.target_net(next_t)
            q_next = q_next_all.max(1)[0]           # (B,)
            q_target = rew_t + self.gamma * q_next * (1.0 - done_t)

        loss = self.loss_fn(q_current, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    # ------------------------------------------------------------------ #
    #   Model persistence                                                 #
    # ------------------------------------------------------------------ #

    def save_model(self, path: str):
        torch.save(self.policy_net.state_dict(), path)

    def load_model(self, path: str):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())
