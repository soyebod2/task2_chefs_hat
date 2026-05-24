"""
Q-network architectures for DQN variants.

- MLPQNetwork   : standard feed-forward network for full/partial obs MLP-DQN
- LSTMQNetwork  : recurrent network for partial-observability LSTM-DQN

Observation structure (228 dims):
    [0:11]   board state   (masked to 0 under partial observability)
    [11:28]  hand cards    (always visible)
    [28:228] valid actions (always visible)

Action space: 200 discrete actions (one-hot encoded externally, index used here)
"""

import torch
import torch.nn as nn


class MLPQNetwork(nn.Module):
    """
    Three-layer MLP Q-network.
    Maps a single observation vector → Q-values for all 200 actions.
    """

    def __init__(self, obs_dim: int = 228, action_dim: int = 200, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, obs_dim)
        Returns:
            Q-values: (batch, action_dim)
        """
        return self.net(x)


class LSTMQNetwork(nn.Module):
    """
    LSTM Q-network for partial observability.

    Takes a *sequence* of partial observations and produces Q-values by
    summarising history through an LSTM.  The LSTM hidden state captures
    context that is absent from any individual masked observation (e.g.
    what was on the board in previous rounds).

    Architecture:
        Input sequence → LSTM (hidden_size) → last hidden state
                       → FC head → Q-values (action_dim)
    """

    def __init__(
        self,
        obs_dim: int = 228,
        action_dim: int = 200,
        lstm_hidden: int = 256,
        lstm_layers: int = 1,
        fc_hidden: int = 256,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=obs_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden, fc_hidden),
            nn.ReLU(),
            nn.Linear(fc_hidden, action_dim),
        )

    def forward(
        self,
        seq: torch.Tensor,
        hidden=None,
    ):
        """
        Args:
            seq   : (batch, seq_len, obs_dim)
            hidden: optional LSTM state (h_n, c_n) for online inference
        Returns:
            q_values : (batch, action_dim) — Q-values from last time-step
            hidden   : updated LSTM state  — carry forward during episode
        """
        lstm_out, hidden = self.lstm(seq, hidden)
        last = lstm_out[:, -1, :]   # take the final time-step output
        q_values = self.fc(last)
        return q_values, hidden
