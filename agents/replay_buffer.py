"""
Replay buffers for DQN training in Chef's Hat Gym.

Two buffer types:
  - ReplayBuffer       : standard single-step buffer for MLP-DQN
  - SequenceReplayBuffer: stores fixed-length observation sequences for LSTM-DQN
"""

import random
import numpy as np
from collections import deque


class ReplayBuffer:
    """Standard experience replay buffer for MLP-DQN."""

    def __init__(self, capacity: int = 20_000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ):
        self.buffer.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            np.array(obs, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_obs, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class SequenceReplayBuffer:
    """
    Experience replay buffer that stores fixed-length observation
    sequences, required for LSTM-DQN training under partial observability.

    Each stored transition is a tuple:
        (obs_seq, action, reward, next_obs_seq, done)
    where obs_seq has shape (seq_len, obs_dim).
    """

    def __init__(self, capacity: int = 10_000, seq_len: int = 5):
        self.buffer = deque(maxlen=capacity)
        self.seq_len = seq_len

    def push(
        self,
        obs_seq: np.ndarray,       # shape (seq_len, obs_dim)
        action: int,
        reward: float,
        next_obs_seq: np.ndarray,  # shape (seq_len, obs_dim)
        done: bool,
    ):
        self.buffer.append((obs_seq, action, reward, next_obs_seq, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        obs_seqs, actions, rewards, next_obs_seqs, dones = zip(*batch)
        return (
            np.array(obs_seqs, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_obs_seqs, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)
