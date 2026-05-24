"""
train.py — Run all three experiments for the Partial Observability Variant
===========================================================================

Assigned variant: ID mod 7 = 4  (Partial Observability)
Student ID      : 16833492

Three experimental conditions
------------------------------
  EXP 1 | MLP-DQN  | FULL observations    → upper-bound baseline
  EXP 2 | MLP-DQN  | PARTIAL observations → memoryless partial-obs baseline
  EXP 3 | LSTM-DQN | PARTIAL observations → memory-based agent (main)

In each experiment the learning agent plays against three AgentRandon
opponents for N_MATCHES matches.  Performance (win score) and training
loss are logged after every match and saved as CSV/JSON for plotting.

Usage
-----
    python train.py [--matches 300] [--experiment 1|2|3|all]
"""

import os
import sys
import json
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ #
#   CLI args                                                          #
# ------------------------------------------------------------------ #

parser = argparse.ArgumentParser()
parser.add_argument(
    "--matches", type=int, default=300,
    help="Number of matches per experiment (default 300)"
)
parser.add_argument(
    "--experiment", type=str, default="all",
    choices=["1", "2", "3", "all"],
    help="Which experiment to run"
)
args = parser.parse_args()

N_MATCHES = args.matches
RUN = args.experiment

RESULTS_DIR = "results"
MODELS_DIR = "models"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ------------------------------------------------------------------ #
#   Imports (after arg parse so --help works even without packages)   #
# ------------------------------------------------------------------ #

import gym  # noqa: F401 — needed to register chefshat-v1 env
from ChefsHatGym.gameRooms.chefs_hat_room_local import ChefsHatRoomLocal
from ChefsHatGym.env import ChefsHatEnv
from ChefsHatGym.agents.agent_random import AgentRandon

from agents.dqn_agent import DQNAgent
from agents.lstm_dqn_agent import LSTMDQNAgent


# ------------------------------------------------------------------ #
#   Helpers                                                           #
# ------------------------------------------------------------------ #

def _make_random(tag: str):
    return AgentRandon(
        tag,
        this_agent_folder="",
        verbose_console=False,
        verbose_log=False,
        log_directory="",
        use_sufix=True,
    )


def run_experiment(
    exp_id: int,
    agent,
    n_matches: int,
    room_name: str,
):
    """
    Run `n_matches` matches with `agent` against 3 random opponents.

    Returns performance_scores: list[float]  — per-match cumulative scores
    """

    print(f"\n{'='*60}")
    print(f"  Experiment {exp_id}: {agent.get_name()}")
    print(f"  Matches: {n_matches}")
    print(f"{'='*60}")

    performance_per_match = []

    for match_idx in range(n_matches):
        # Create a fresh room each match (required by the API)
        room = ChefsHatRoomLocal(
            room_name=f"{room_name}_M{match_idx}",
            game_type=ChefsHatEnv.GAMETYPE["MATCHES"],
            stop_criteria=1,          # 1 match per room call
            max_rounds=200,
            save_dataset=False,
            verbose_console=False,
            verbose_log=False,
            game_verbose_console=False,
            game_verbose_log=False,
            log_directory=f"logs/exp{exp_id}",
        )

        room.add_player(agent)
        room.add_player(_make_random(f"R1_{match_idx}"))
        room.add_player(_make_random(f"R2_{match_idx}"))
        room.add_player(_make_random(f"R3_{match_idx}"))

        try:
            room.start_new_game()
        except Exception as e:
            # Occasionally the game terminates with an edge-case error;
            # log and continue to keep training stable.
            print(f"  [WARN] Match {match_idx} error: {e}")

        # Retrieve accumulated performance score for our agent
        score_dict = room.env.get_acumulated_performance_score() if hasattr(room, "env") else {}
        our_score = score_dict.get(agent.get_name(), 0.0)
        performance_per_match.append(our_score)

        if (match_idx + 1) % 50 == 0:
            recent = performance_per_match[-50:]
            print(
                f"  Match {match_idx+1}/{n_matches} | "
                f"Perf(last 50): {np.mean(recent):.3f} | "
                f"ε={agent.epsilon:.3f}"
            )

    return performance_per_match


def save_results(exp_id: int, agent, performance: list):
    """Save per-match performance and episode rewards to JSON."""
    data = {
        "experiment": exp_id,
        "agent": agent.get_name(),
        "n_matches": len(performance),
        "performance_scores": performance,
        "episode_rewards": agent.episode_rewards,
        "episode_losses": agent.episode_losses,
        "final_epsilon": agent.epsilon,
    }
    path = os.path.join(RESULTS_DIR, f"exp{exp_id}_results.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Results saved → {path}")

    # Also save trained model
    model_path = os.path.join(MODELS_DIR, f"exp{exp_id}_agent.pt")
    agent.save_model(model_path)
    print(f"  Model saved   → {model_path}")


# ------------------------------------------------------------------ #
#   Experiment definitions                                            #
# ------------------------------------------------------------------ #

def exp1_full_obs_mlp():
    """Experiment 1: MLP-DQN with FULL observations (upper-bound baseline)."""
    agent = DQNAgent(
        name="FullObs_MLP",
        partial_obs=False,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99,
        batch_size=64,
        buffer_size=20_000,
        target_update=10,
        log_directory="logs/exp1",
    )
    perf = run_experiment(1, agent, N_MATCHES, "Exp1Room")
    save_results(1, agent, perf)
    return agent, perf


def exp2_partial_obs_mlp():
    """Experiment 2: MLP-DQN with PARTIAL observations (memoryless baseline)."""
    agent = DQNAgent(
        name="PartialObs_MLP",
        partial_obs=True,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99,
        batch_size=64,
        buffer_size=20_000,
        target_update=10,
        log_directory="logs/exp2",
    )
    perf = run_experiment(2, agent, N_MATCHES, "Exp2Room")
    save_results(2, agent, perf)
    return agent, perf


def exp3_partial_obs_lstm():
    """Experiment 3: LSTM-DQN with PARTIAL observations (memory-based, main)."""
    agent = LSTMDQNAgent(
        name="PartialObs_LSTM",
        seq_len=5,
        lstm_hidden=256,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99,
        batch_size=64,
        buffer_size=10_000,
        target_update=10,
        log_directory="logs/exp3",
    )
    perf = run_experiment(3, agent, N_MATCHES, "Exp3Room")
    save_results(3, agent, perf)
    return agent, perf


# ------------------------------------------------------------------ #
#   Entry point                                                       #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    results = {}

    if RUN in ("1", "all"):
        agent1, perf1 = exp1_full_obs_mlp()
        results["exp1"] = perf1

    if RUN in ("2", "all"):
        agent2, perf2 = exp2_partial_obs_mlp()
        results["exp2"] = perf2

    if RUN in ("3", "all"):
        agent3, perf3 = exp3_partial_obs_lstm()
        results["exp3"] = perf3

    # Summary table
    print("\n" + "="*60)
    print("  FINAL SUMMARY (mean performance over all matches)")
    print("="*60)
    labels = {
        "exp1": "Exp1: MLP-DQN  Full-Obs",
        "exp2": "Exp2: MLP-DQN  Partial-Obs (memoryless)",
        "exp3": "Exp3: LSTM-DQN Partial-Obs (memory-based)",
    }
    for k, v in results.items():
        print(f"  {labels.get(k, k):45s} → {np.mean(v):.4f}")
    print("="*60)
    print("\nRun  python plot_results.py  to generate comparison plots.")
