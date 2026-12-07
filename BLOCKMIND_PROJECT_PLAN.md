# BlockMind-0.5B

## Project plan and execution specification

**Project:** A Tetris decision-making model trained with supervised
fine-tuning (SFT) and reinforcement learning (GRPO)\
**Base model:** `Qwen/Qwen2.5-0.5B-Instruct`\
**Target hardware:** 2 × NVIDIA T4 GPUs, 16 GB VRAM each\
**Available compute:** 20 Kaggle GPU hours total\
**Primary deliverable:** Reproducible training pipeline, evaluated
model, and Hugging Face release if results justify publication.

------------------------------------------------------------------------

## 1. Project objective

Build a compact language model that receives a structured Tetris board
state and chooses a legal piece placement. Train it in stages:

1.  Establish conventional Tetris baselines.
2.  Generate demonstrations from a heuristic or search-based teacher.
3.  Supervised-fine-tune Qwen 0.5B on those demonstrations.
4.  Investigate and run a simulator-grounded GRPO experiment if compute
    and implementation feasibility permit.
5.  Compare the base model, SFT model, RL-trained model, and
    conventional agents on unseen piece sequences.

The learning objective is broader than producing a Tetris player. This
project is intended to teach and demonstrate: - LLM fine-tuning and
LoRA. - Dataset generation and quality control. - Reward design and
reward hacking. - Policy optimisation with GRPO. - Evaluation of
sequential decision-making. - Reproducible experimentation and model
publication.

**Do not claim that an LLM is better than a conventional Tetris agent
unless the evaluation supports that claim.** A negative or mixed result
is still useful if the experiments are controlled and documented.

------------------------------------------------------------------------

## 2. Scope and non-goals

### In scope

-   Text/structured-state input; no screenshots or vision model in the
    initial version.
-   Standard Tetris rules with a clearly documented board size and
    piece-generation method.
-   Legal placement selection, including rotation and horizontal
    placement.
-   A deterministic simulator interface for reproducible experiments.
-   Random and heuristic baselines.
-   SFT using teacher-generated decisions.
-   A small, carefully profiled GRPO experiment.
-   Evaluation over held-out random seeds and piece sequences.

### Out of scope for the first version

-   Training a model from scratch.
-   Full visual gameplay or real-time screen control.
-   Multiplayer Tetris.
-   Claims of human-level play.
-   Large-scale online self-play before a stable baseline exists.
-   Spending the entire GPU budget before validating the simulator and
    training pipeline.

------------------------------------------------------------------------

## 3. Proposed system

### Input representation

Represent the board as a fixed-size grid. Use a documented, consistent
encoding, for example: - `.` for an empty cell. - `#` for an occupied
cell. - Current piece. - Optional next piece(s), if the chosen ruleset
exposes them. - A numbered list of legal actions.

Example:

``` text
GAME: TETRIS
BOARD_WIDTH: 10
BOARD_HEIGHT: 20

BOARD:
..........
..........
..........
..........
..........
..........
..........
..........
..........
..........
..........
..........
..........
..........
..........
..........
....##....
...###....
..####....
.#####....

CURRENT_PIECE: T
NEXT_PIECE: I

LEGAL_ACTIONS:
A: rotation=0, column=2
B: rotation=0, column=4
C: rotation=1, column=3
D: rotation=2, column=5

Choose exactly one legal action ID.
```

The example is illustrative. The simulator must validate board states
and legal actions; do not assume the example itself is a valid reachable
position.

### Output representation

Require a small, parseable response, preferably:

``` json
{"action": "C"}
```

The action must be one of the supplied legal action IDs. Do not require
chain-of-thought or lengthy natural-language reasoning. The model's
decision is the target; any explanation is optional and should not be
used as a correctness signal.

### Simulator interface

The simulator must expose functions equivalent to: - `reset(seed)` ---
initialise a game. - `get_observation()` --- return the structured board
state. - `get_legal_actions()` --- enumerate legal placements. -
`step(action)` --- execute a legal placement and return the next state,
reward information, and terminal status. - `get_metrics()` --- return
score, lines cleared, pieces placed, holes, aggregate height, bumpiness,
and game-over status.

Document the exact Tetris rules: board dimensions, rotation system, wall
kicks (if any), gravity assumptions, line clearing, top-out condition,
piece generator, and visibility of upcoming pieces. Keep rules fixed
across training and evaluation.

------------------------------------------------------------------------

## 4. Baselines

Implement and test these before training an LLM:

### A. Random legal-action baseline

Select uniformly from the legal actions. This validates that the
simulator and action interface work.

### B. Heuristic baseline

Implement a documented placement heuristic. Candidate board features: -
Aggregate column height. - Number of holes. - Bumpiness between adjacent
columns. - Lines cleared by the placement. - Maximum column height.

A possible linear heuristic is:

`score = w_lines * lines_cleared - w_holes * holes - w_height * aggregate_height - w_bump * bumpiness`

The weights are tunable parameters, not established truths. Tune them on
training/development seeds only. Do not tune on the final test seeds.

### C. Optional search teacher

If time permits, add a shallow lookahead or beam-search teacher using
known upcoming pieces. This can improve demonstrations but must be
evaluated separately. Do not let teacher generation consume the entire
project schedule.

Record baseline performance over many seeds, not one game.

------------------------------------------------------------------------

## 5. Dataset generation and SFT

### Demonstration generation

Generate observations from games played by the heuristic/search teacher.
For each state, save: - State representation. - Legal action list. -
Teacher-selected action. - Seed and step index. - Teacher
version/configuration. - Optional resulting board features.

Keep the training examples reproducible and deduplicate repeated states
where appropriate.

### Data splits

Split by game seed or complete game trajectory, not by randomly
splitting adjacent states. This prevents near-identical states from the
same game leaking between train and test.

Create: - `train` - `validation` - `test`

The final test seeds must remain untouched until final evaluation.

### SFT format

Use instruction-response examples where the instruction contains the
structured state and legal actions, and the response contains only the
selected action ID.

Train the model to: 1. Follow the input schema. 2. Select only from
legal actions. 3. Return valid structured output.

Use LoRA/QLoRA as appropriate. Do not assume a particular
quantisation/training library will work on Kaggle T4 without a pilot.
Verify package versions, model loading, tokenizer behaviour, gradient
checkpointing, and memory use.

### SFT evaluation

Measure: - Exact action match against teacher. - Invalid-action rate. -
Performance in full simulator games. - Lines cleared, score, pieces
placed, and survival. - Generalisation to unseen seeds and states.

Teacher imitation accuracy is not the same as playing strength. Report
both.

------------------------------------------------------------------------

## 6. GRPO / reinforcement-learning experiment

### Why RL is being investigated

SFT teaches imitation of the teacher. RL should test whether simulator
feedback can improve decisions beyond imitation.

### Important implementation decision

Do not assume that a standard text-only GRPO example automatically
supports sequential game interaction. Investigate the selected
framework's support for custom rewards, grouped completions, rollout
collection, environment interaction, and policy updates. Document the
chosen implementation before training.

### Initial controlled experiment

Start with a small experiment: 1. Sample a fixed set of training board
states. 2. For each state, sample a group of candidate action responses
from the current policy. 3. Parse and validate each action. 4. Apply
each candidate action to the same starting state and controlled piece
sequence. 5. Evaluate outcomes using the simulator. 6. Compute
group-relative advantages and update the policy using the chosen GRPO
implementation.

A one-step reward can be misleading. Prefer a short, fixed-horizon
rollout or a controlled continuation policy after the candidate action.
Use identical future piece sequences/seed conditions when comparing
candidate actions where possible.

### Reward design

Begin with transparent components and ablations. Possible signals: -
Game score or lines cleared. - Terminal win/survival outcome. - Change
in board features such as holes, aggregate height, and bumpiness. -
Invalid-action penalty.

Do not settle on arbitrary weights without experiments. Keep reward
components separately logged. Normalise or scale rewards carefully. Test
whether the reward can be exploited.

An example conceptual reward is:

`R = a * lines_cleared - b * holes - c * aggregate_height - d * bumpiness`

This is a starting hypothesis only. A reward that overvalues immediate
line clears may create short-sighted play. Evaluate the model on actual
game outcomes, not only its training reward.

### GRPO safeguards

-   Ensure all candidates in a group are evaluated from equivalent
    starting conditions.
-   Mask or penalise malformed/illegal actions consistently.
-   Log sampled completions, parsed actions, reward components,
    advantages, KL, entropy, and policy loss.
-   Compare against SFT with the same evaluation seeds.
-   Watch for reward hacking, output-format collapse, repetitive
    actions, and loss of legal-action compliance.
-   Keep a checkpoint before RL.
-   Stop if the experiment is unstable or consumes the remaining budget
    without useful learning.

### Alternative

If GRPO integration is too costly or unstable on the available hardware,
run a preference-optimisation experiment only if it can be built from
reliable comparisons. Clearly label DPO as preference optimisation, not
conventional online RL. Do not claim that DPO is GRPO/PPO.

------------------------------------------------------------------------

## 7. Evaluation protocol

Use separate seed sets for: - Teacher/data generation. - Development and
hyperparameter selection. - Final held-out evaluation.

Evaluate at least: 1. Random legal-action agent. 2. Heuristic/search
teacher. 3. Base Qwen 0.5B. 4. SFT Qwen 0.5B. 5. SFT + GRPO Qwen 0.5B,
if successfully trained.

Report means and variability over multiple games/seeds. Include
confidence intervals or standard deviations where appropriate.

### Primary metrics

-   Average lines cleared per game.
-   Average game score.
-   Average pieces placed / survival duration.
-   Game-over rate at fixed horizons.
-   Invalid-action rate.

### Secondary metrics

-   Teacher action-match accuracy.
-   Average holes, aggregate height, and bumpiness.
-   Output parse success.
-   Inference latency and memory use.

The primary claim should be based on full-game performance over held-out
seeds. Do not use teacher action accuracy alone as evidence of stronger
play.

------------------------------------------------------------------------

## 8. Compute budget

Total available: **20 Kaggle GPU hours across two T4 GPUs, each with 16
GB VRAM.** The GPUs do not form one 32 GB memory pool.

Proposed planning allocation (revise after profiling): - 2 hours: model
loading, environment integration, baseline profiling. - 2 hours: small
SFT/GRPO pipeline smoke tests. - 6 hours: SFT experiments. - 5 hours:
GRPO pilot and, only if successful, a limited run. - 2 hours: final
evaluation/inference tests. - 3 hours: contingency.

This is a budget, not a guarantee of throughput. Environment
development, CPU simulation and data inspection should happen before GPU
training where possible. Track actual GPU time and VRAM per experiment.

Do not use both GPUs merely because they are available. First establish
whether single-GPU training is sufficient. If using both, configure
distributed training explicitly and verify that it actually improves
throughput.

------------------------------------------------------------------------

## 9. Repository structure

Suggested structure:

``` text
blockmind/
├── README.md
├── pyproject.toml
├── configs/
│   ├── environment.yaml
│   ├── sft.yaml
│   └── grpo.yaml
├── src/
│   ├── tetris/
│   │   ├── environment.py
│   │   ├── pieces.py
│   │   ├── actions.py
│   │   └── scoring.py
│   ├── agents/
│   │   ├── random_agent.py
│   │   ├── heuristic_agent.py
│   │   └── search_agent.py
│   ├── data/
│   │   ├── generate.py
│   │   ├── validate.py
│   │   └── split.py
│   ├── training/
│   │   ├── sft.py
│   │   ├── grpo.py
│   │   └── rewards.py
│   └── evaluation/
│       ├── evaluate.py
│       └── metrics.py
├── tests/
├── data/
│   ├── raw/
│   └── processed/
├── runs/
├── results/
└── docs/
    ├── decisions.md
    ├── experiment_log.md
    └── evaluation_protocol.md
```

Claude Code may adjust this structure if there is a clear engineering
reason. Keep modules small and tests close to the relevant components.

------------------------------------------------------------------------

## 10. Milestones and acceptance criteria

### M0 --- Repository and specification

-   Document rules and state/action schemas.
-   Create reproducible configuration.
-   Add a decision log.

**Accept when:** another developer can understand the rules and run the
project setup.

### M1 --- Simulator

-   Implement reset, observation, legal actions, step, terminal
    conditions.
-   Add unit tests for collisions, rotations, line clearing, top-out,
    and edge cases.
-   Verify deterministic replay for a fixed seed.

**Accept when:** tests pass and identical seeds produce identical game
trajectories for identical actions.

### M2 --- Baselines

-   Random and heuristic agents work through the same interface.
-   Evaluate on a fixed seed set.
-   Save metrics and example trajectories.

**Accept when:** baselines are reproducible and clearly stronger than
random where expected.

### M3 --- Dataset and SFT

-   Generate and validate demonstrations.
-   Split by trajectory/seed.
-   Run a tiny overfit test, then a short pilot, then the main SFT run
    if justified.

**Accept when:** the model produces parseable legal actions and shows
measurable learning without test leakage.

### M4 --- GRPO

-   Validate rollout/reward/update loop on a tiny run.
-   Confirm group comparisons are fair.
-   Run a limited experiment only if stable and within budget.

**Accept when:** the pipeline updates the policy, logs all key metrics,
and can be compared fairly with SFT.

### M5 --- Final evaluation and release

-   Run all agents on held-out seeds.
-   Produce tables, plots and sample trajectories.
-   Publish only after verifying model behaviour, licences, model card
    and reproducibility.

**Accept when:** results are reproducible and limitations are
documented.

------------------------------------------------------------------------

## 11. Instructions for Claude Code

Work incrementally. Do not implement the entire project in one pass.

1.  Start by inspecting the repository and proposing a concise
    implementation plan.
2.  Implement M0 and M1 only.
3.  Add tests before proceeding.
4.  Run the tests and report exact results.
5.  Implement M2 and benchmark the baselines.
6.  Present measured results before starting dataset generation.
7.  Implement SFT only after the environment and baseline are stable.
8.  Investigate GRPO framework compatibility and GPU requirements before
    implementing it.
9.  Never claim a test passed unless it was actually run.
10. Never silently change game rules, reward definitions, data splits or
    evaluation seeds. Record changes in `docs/decisions.md`.
11. Preserve raw experiment outputs and configurations.
12. Ask before starting long GPU runs or using a substantial portion of
    the 20-hour budget.

At every milestone, report: - Files changed. - Commands executed. -
Tests and their results. - Known limitations. - GPU time used (if
any). - Next proposed milestone.

------------------------------------------------------------------------

## 12. Risks and honest limitations

-   A 0.5B language model may struggle with long-horizon spatial
    planning.
-   Text serialisation may make board geometry harder to learn than a
    purpose-built neural policy.
-   Teacher-generated SFT data can cause imitation without strategic
    improvement.
-   A poorly designed reward can encourage reward hacking.
-   GRPO rollout generation may be too slow for the available GPU
    budget.
-   Tetris results depend heavily on the exact rules, piece generator,
    lookahead information and evaluation seeds.
-   A conventional heuristic or search agent may outperform the LLM.
    That comparison is part of the project, not a failure.

**Publication rule:** publish the model as an experimental
research/learning artifact. Do not claim state-of-the-art performance
without a fair, reproducible comparison.

------------------------------------------------------------------------

## 13. First task to execute

Begin with **M0 and M1 only**:

1.  Inspect the repository.
2.  Write the Tetris rules and state/action schema.
3.  Implement a deterministic simulator.
4.  Implement legal placement enumeration.
5.  Add unit tests for core mechanics and edge cases.
6.  Verify seeded reproducibility.
7.  Report results and wait for approval before proceeding to baselines.

**Do not download model weights, start fine-tuning, or consume Kaggle
GPU hours during this first milestone.**
