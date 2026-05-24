"""
evaluate.py — Evaluate saved agents on fresh Chef's Hat games
=============================================================

Loads trained model weights and runs greedy evaluation (ε=0) against
3 random opponents for N_EVAL matches.  Prints a summary table and
saves results to results/eval_summary.json.

Usage
-----
    python evaluate.py [--matches 100]
"""

import os
import json
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--matches", type=int, default=100)
args = parser.parse_args()

N_EVAL = args.matches
RESULTS_DIR = "results"
MODELS_DIR = "models"
os.makedirs(RESULTS_DIR, exist_ok=True)

import gym  # noqa
from ChefsHatGym.gameRooms.chefs_hat_room_local import ChefsHatRoomLocal
from ChefsHatGym.env import ChefsHatEnv
from ChefsHatGym.agents.agent_random import AgentRandon

from agents.dqn_agent import DQNAgent
from agents.lstm_dqn_agent import LSTMDQNAgent


def _make_random(tag):
    return AgentRandon(
        tag,
        this_agent_folder="",
        verbose_console=False,
        verbose_log=False,
        log_directory="",
        use_sufix=True,
    )


def evaluate_agent(agent, n_matches: int, room_prefix: str) -> dict:
    """Run greedy evaluation and return performance statistics."""
    agent.epsilon = 0.0   # greedy policy

    scores = []
    for i in range(n_matches):
        room = ChefsHatRoomLocal(
            room_name=f"{room_prefix}_eval_{i}",
            game_type=ChefsHatEnv.GAMETYPE["MATCHES"],
            stop_criteria=1,
            max_rounds=200,
            save_dataset=False,
            verbose_console=False,
            verbose_log=False,
            game_verbose_console=False,
            game_verbose_log=False,
            log_directory=f"logs/eval",
        )
        room.add_player(agent)
        room.add_player(_make_random(f"R1_e{i}"))
        room.add_player(_make_random(f"R2_e{i}"))
        room.add_player(_make_random(f"R3_e{i}"))

        try:
            room.start_new_game()
        except Exception:
            pass

        score_dict = room.env.get_acumulated_performance_score() if hasattr(room, "env") else {}
        scores.append(score_dict.get(agent.get_name(), 0.0))

    return {
        "agent": agent.get_name(),
        "n_eval_matches": n_matches,
        "mean_performance": float(np.mean(scores)),
        "std_performance": float(np.std(scores)),
        "min_performance": float(np.min(scores)),
        "max_performance": float(np.max(scores)),
        "scores": scores,
    }


def main():
    summary = {}

    configs = [
        {
            "exp_id": 1,
            "label": "MLP-DQN Full-Obs",
            "agent": DQNAgent(
                "FullObs_MLP_Eval", partial_obs=False,
                log_directory="logs/eval"
            ),
            "model": os.path.join(MODELS_DIR, "exp1_agent.pt"),
        },
        {
            "exp_id": 2,
            "label": "MLP-DQN Partial-Obs (memoryless)",
            "agent": DQNAgent(
                "PartialObs_MLP_Eval", partial_obs=True,
                log_directory="logs/eval"
            ),
            "model": os.path.join(MODELS_DIR, "exp2_agent.pt"),
        },
        {
            "exp_id": 3,
            "label": "LSTM-DQN Partial-Obs (memory-based)",
            "agent": LSTMDQNAgent(
                "PartialObs_LSTM_Eval", seq_len=5,
                log_directory="logs/eval"
            ),
            "model": os.path.join(MODELS_DIR, "exp3_agent.pt"),
        },
    ]

    print(f"\nEvaluating agents over {N_EVAL} matches each (ε=0)...\n")
    for cfg in configs:
        if not os.path.exists(cfg["model"]):
            print(f"  [SKIP] {cfg['label']} — model not found at {cfg['model']}")
            continue

        cfg["agent"].load_model(cfg["model"])
        stats = evaluate_agent(cfg["agent"], N_EVAL, f"exp{cfg['exp_id']}")
        summary[f"exp{cfg['exp_id']}"] = stats

        print(
            f"  {cfg['label']:45s} | "
            f"mean={stats['mean_performance']:.4f} "
            f"± {stats['std_performance']:.4f}"
        )

    out = os.path.join(RESULTS_DIR, "eval_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEvaluation summary saved → {out}")


if __name__ == "__main__":
    main()
