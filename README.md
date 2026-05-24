# Task 2 — Reinforcement Learning: Partial Observability in Chef's Hat

**Module:** 7043SCN — Generative AI and Reinforcement Learning  
**Student ID:** 16833492  
**Variant:** `16833492 mod 7 = 4` → **Partial Observability Variant**

---

## Assigned Variant

**Partial Observability (ID mod 7 = 4)**

> *Restrict the agent's observations (e.g. limited history or hidden information) and investigate memory-based or recurrent approaches.*

In this project the **board state** (cards on the pizza table, `obs[0:11]` of the 228-dim observation vector) is hidden from the learning agent, simulating real-world scenarios where a player cannot see all cards that have already been played.  Three experimental conditions are compared:

| # | Agent | Observation | Approach |
|---|-------|------------|----------|
| 1 | MLP-DQN | **Full** (228-dim) | Upper-bound baseline |
| 2 | MLP-DQN | **Partial** (board masked) | Memoryless partial-obs baseline |
| 3 | LSTM-DQN | **Partial** (board masked) | Memory-based — **main contribution** |

The key hypothesis is that an LSTM agent, by processing a *window* of past partial observations, can infer missing board information from context and outperform the memoryless agent under partial observability.

---

## Repository Structure

```
task2_chefs_hat/
├── agents/
│   ├── __init__.py
│   ├── replay_buffer.py      # Standard and sequence replay buffers
│   ├── networks.py           # MLPQNetwork and LSTMQNetwork definitions
│   ├── dqn_agent.py          # MLP-DQN (full or partial obs, Exp 1 & 2)
│   └── lstm_dqn_agent.py     # LSTM-DQN partial obs agent (Exp 3)
├── train.py                  # Run all three experiments
├── evaluate.py               # Greedy evaluation of saved models
├── plot_results.py           # Generate all figures
├── quick_test.py             # Sanity-check (3 matches per agent)
├── requirements.txt
└── README.md
```

---

## Installation

**Requires Python 3.9+**

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install ChefsHatGym gym==0.26.2 torch numpy matplotlib pandas
```

---

## How to Run

### 1. Quick sanity check (3 matches per experiment)

```bash
python quick_test.py
```

### 2. Full training (all three experiments, 300 matches each)

```bash
python train.py --matches 300
```

Run a single experiment:

```bash
python train.py --matches 300 --experiment 1   # Full-obs MLP-DQN
python train.py --matches 300 --experiment 2   # Partial-obs MLP-DQN
python train.py --matches 300 --experiment 3   # Partial-obs LSTM-DQN
```

### 3. Evaluate trained models (greedy, 100 matches)

```bash
python evaluate.py --matches 100
```

### 4. Generate plots

```bash
python plot_results.py
```

Figures are saved to `results/figures/`:
- `fig1_learning_curves.png` — smoothed performance per match
- `fig2_final_performance.png` — bar chart final comparison  
- `fig3_loss_curves.png` — training loss
- `fig4_epsilon_decay.png` — exploration schedule

---

## Experiments Conducted

### Observation Masking (Partial Observability)

The raw 228-dim observation is structured as:

```
obs[0:11]   — Board state (cards on the pizza area) ← MASKED in Exp 2 & 3
obs[11:28]  — Current player's hand cards           ← always visible
obs[28:228] — Valid action mask (200 actions)        ← always visible
```

Masking sets `obs[0:11] = 0`, removing board information the agent would need to reason about which cards have already been played.

### LSTM-DQN Architecture

```
History window (seq_len=5 observations)
    ↓
LSTM (hidden=256, 1 layer)
    ↓ last hidden state
FC head (256 → 200 Q-values)
```

The LSTM processes the last 5 partial observations as a sequence, allowing the network to aggregate temporal context and partially recover board information from the history of plays.

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning rate | 1e-3 (Adam) |
| Discount factor γ | 0.99 |
| ε start / end | 1.0 / 0.05 |
| ε decay (per match) | 0.99 |
| Batch size | 64 |
| Target network update | every 10 matches |
| LSTM hidden units | 256 |
| History window (seq_len) | 5 |

### Reward Function

A finishing-position based reward encourages the agent to finish earlier:

```
reward = 1.0 + 0.25 × (3 - finishing_position)   if player finished this match
reward = 0.0                                       otherwise
```

---

## How to Interpret Results

- **Exp 1 (Full obs)**: highest performance — the agent sees the complete state.
- **Exp 2 (Partial, memoryless)**: lower performance — same MLP but missing board state; no mechanism to compensate.
- **Exp 3 (Partial, LSTM)**: should recover performance above Exp 2 by leveraging history; gap to Exp 1 quantifies the remaining uncertainty cost of partial observability.

The `results/eval_summary.json` file contains mean/std performance across 100 greedy evaluation matches for each agent.

---

## Limitations and Potential Improvements

1. **Reward sparsity**: The current reward is match-level (only on finishing). Denser intermediate rewards (e.g. per valid card discard) could accelerate learning.
2. **seq_len sensitivity**: The window size of 5 was chosen empirically; a hyperparameter sweep over {3, 5, 8, 10} would strengthen the analysis.
3. **Opponent stationarity**: All three random opponents use fixed random policies. Training against a mix of learned opponents (curriculum learning) would improve generalisation.
4. **LSTM alternative**: A Transformer-based attention mechanism over the history could be explored as an alternative to LSTM for longer sequences.
5. **Model size**: Both networks were kept small for CPU feasibility; GPU training with larger architectures would likely narrow the Exp1–Exp3 gap.

---

## Video Viva

Video link: *(link to be added before submission)*

The video covers:
- Overview of the Chef's Hat Gym environment
- Variant 4 (Partial Observability) motivation and design
- Observation masking strategy
- LSTM-DQN architecture walkthrough
- Demonstration of trained agents
- Experimental results and discussion
- Limitations and future work

---

## AI Use Declaration

| Tool | How used |
|------|----------|
| Claude (Anthropic) | Code scaffolding and structure suggestions; all logic reviewed, tested, and adapted manually |
| GitHub Copilot | Inline docstring completion |

All final code was reviewed, debugged, and validated by the student. The experimental design, variant interpretation, and analysis are the student's own work.
