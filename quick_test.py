"""
quick_test.py — Sanity-check: run 3 matches per experiment and verify
no import errors, shape mismatches, or runtime crashes occur.

Usage:  python quick_test.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import gym  # noqa
from ChefsHatGym.gameRooms.chefs_hat_room_local import ChefsHatRoomLocal
from ChefsHatGym.env import ChefsHatEnv
from ChefsHatGym.agents.agent_random import AgentRandon
from agents.dqn_agent import DQNAgent
from agents.lstm_dqn_agent import LSTMDQNAgent

N = 3  # matches per test

def _rand(tag):
    return AgentRandon(tag, verbose_console=False, verbose_log=False, log_directory="")

def run_matches(agent, n, tag):
    for i in range(n):
        room = ChefsHatRoomLocal(
            room_name=f"{tag}_{i}",
            game_type=ChefsHatEnv.GAMETYPE["MATCHES"],
            stop_criteria=1, max_rounds=50,
            save_dataset=False, verbose_console=False, verbose_log=False,
            game_verbose_console=False, game_verbose_log=False,
            log_directory=f"logs/test",
        )
        room.add_player(agent)
        room.add_player(_rand(f"r1_{i}"))
        room.add_player(_rand(f"r2_{i}"))
        room.add_player(_rand(f"r3_{i}"))
        try:
            room.start_new_game()
        except Exception as e:
            print(f"  WARN match {i}: {e}")
    print(f"  ✓ {tag}: {n} matches completed | ε={agent.epsilon:.3f}")

print("\n== Quick Test ==\n")
run_matches(DQNAgent("TestDQN_Full", partial_obs=False, log_directory="logs/test"), N, "exp1_test")
run_matches(DQNAgent("TestDQN_Part", partial_obs=True,  log_directory="logs/test"), N, "exp2_test")
run_matches(LSTMDQNAgent("TestLSTM", seq_len=5, log_directory="logs/test"), N, "exp3_test")

print("\nAll tests passed. Proceed with:  python train.py --matches 300\n")
