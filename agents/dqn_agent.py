"""
DQN Agent with MLP Q-network — operates on the FULL 228-dim observation.

Used as the performance upper-bound baseline (Experiment 1) and also as
the memory-less partial-obs baseline (Experiment 2) when partial=True.

Design:
  • ε-greedy exploration with linear decay
  • Target network updated every target_update_freq episodes
  • Trains after each valid action step (if replay buffer has enough samples)
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ChefsHatGym.agents.base_classes.chefs_hat_player import ChefsHatPlayer

from agents.networks import MLPQNetwork
from agents.replay_buffer import ReplayBuffer


OBS_DIM = 228
ACTION_DIM = 200
BOARD_SLICE = slice(0, 11)      # indices masked under partial observability


class DQNAgent(ChefsHatPlayer):
    """
    MLP-DQN agent for Chef's Hat.

    Parameters
    ----------
    name          : unique agent name
    partial_obs   : if True, zero out board-state dims before every network call
    lr            : learning rate
    gamma         : discount factor
    epsilon_start : initial exploration rate
    epsilon_end   : minimum exploration rate
    epsilon_decay : linear decay per episode end
    batch_size    : replay-buffer batch size
    buffer_size   : max replay-buffer capacity
    target_update : episodes between target-network syncs
    """

    suffix = "DQN"

    def __init__(
        self,
        name: str,
        partial_obs: bool = False,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        buffer_size: int = 20_000,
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

        self.partial_obs = partial_obs
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update

        # Exploration
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Networks
        self.device = torch.device("cpu")
        self.policy_net = MLPQNetwork(OBS_DIM, ACTION_DIM).to(self.device)
        self.target_net = MLPQNetwork(OBS_DIM, ACTION_DIM).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.buffer = ReplayBuffer(buffer_size)

        # Episode tracking
        self._last_obs = None
        self._last_action = None
        self.episode_count = 0

        # Metrics
        self.episode_rewards = []
        self.episode_losses = []
        self.match_scores = []
        self._ep_reward = 0.0
        self._ep_loss = []

    # ------------------------------------------------------------------ #
    #   Observation preprocessing                                         #
    # ------------------------------------------------------------------ #

    def _process_obs(self, obs: list) -> np.ndarray:
        """Convert raw obs to numpy; optionally mask board state."""
        obs_np = np.array(obs, dtype=np.float32)
        if self.partial_obs:
            obs_np[BOARD_SLICE] = 0.0   # hide board cards
        return obs_np

    # ------------------------------------------------------------------ #
    #   ChefsHatPlayer interface                                          #
    # ------------------------------------------------------------------ #

    def update_start_match(self, cards, players, starting_player):
        self._last_obs = None
        self._last_action = None
        self._ep_reward = 0.0
        self._ep_loss = []

    def get_action(self, observations) -> np.ndarray:
        """ε-greedy action selection from valid actions."""
        obs = self._process_obs(observations)
        self._last_obs = obs

        possible = np.where(np.array(observations[28:]) == 1)[0].tolist()
        if not possible:
            # Fallback: pass action (index 0)
            possible = [0]

        if random.random() < self.epsilon:
            action_idx = random.choice(possible)
        else:
            with torch.no_grad():
                t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                q_vals = self.policy_net(t).squeeze(0).cpu().numpy()
            # Mask invalid actions
            masked = np.full(ACTION_DIM, -1e9)
            masked[possible] = q_vals[possible]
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
        """Store transition and train after each of my valid actions."""
        if self._last_obs is None or self._last_action is None:
            return

        next_obs = self._process_obs(info.get("Observation_After", [0.0] * OBS_DIM))
        reward = self.get_reward(info)
        done = info.get("Game_Over", False)

        self.buffer.push(self._last_obs, self._last_action, reward, next_obs, done)
        self._ep_reward += reward

        loss = self._train_step()
        if loss is not None:
            self._ep_loss.append(loss)

    def update_action_others(self, info: dict):
        pass

    def update_end_match(self, info: dict):
        """End-of-match bookkeeping: decay ε, sync target network."""
        self.episode_count += 1
        self.episode_rewards.append(self._ep_reward)
        if self._ep_loss:
            self.episode_losses.append(float(np.mean(self._ep_loss)))

        score = info.get("Match_Score", {})
        self.match_scores.append(score)

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # Sync target network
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
    #   DQN training step                                                 #
    # ------------------------------------------------------------------ #

    def _train_step(self):
        if len(self.buffer) < self.batch_size:
            return None

        obs_b, act_b, rew_b, next_b, done_b = self.buffer.sample(self.batch_size)
        obs_t = torch.FloatTensor(obs_b).to(self.device)
        act_t = torch.LongTensor(act_b).to(self.device)
        rew_t = torch.FloatTensor(rew_b).to(self.device)
        next_t = torch.FloatTensor(next_b).to(self.device)
        done_t = torch.FloatTensor(done_b).to(self.device)

        # Current Q(s,a)
        q_current = self.policy_net(obs_t).gather(1, act_t.unsqueeze(1)).squeeze(1)

        # Target: r + γ max_a' Q_target(s', a')
        with torch.no_grad():
            q_next = self.target_net(next_t).max(1)[0]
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
