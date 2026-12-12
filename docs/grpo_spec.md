# M4 specification: GRPO from the SFT policy

Status: implemented and tested on CPU and the Mac; the GPU runs are pending.
The reward and implementation decisions are in `docs/decisions.md` D-021.

## 1. Framework choice

This is a custom loop in PyTorch and PEFT (`blockmind.rl.grpo`), not TRL's
`GRPOTrainer`. The reasons:

- **A prompt is a game state, not text.** The reward comes from simulator
  rollouts out of a cloned environment, and every candidate for a state must
  see the same future pieces.
- **The reference policy is the SFT model.** It is built by merging the SFT
  LoRA into the base weights and training a fresh LoRA on top, so
  `model.disable_adapter()` is the reference exactly. No second model copy is
  needed.
- **Kaggle compatibility is unknown.** TRL has not been validated with the
  Kaggle stack (Python 3.13, torch 2.11, transformers 5.26). The loop needs
  about 300 lines and gives full control over logging.

## 2. One GRPO step

1. **States.** Take `states_per_step` snapshots from the state pool.
   - The pool holds cloned `TetrisEnv`s taken every 7 pieces from games
     played by the tuned 2-ply heuristic with ε = 0.05 random moves, which is
     the data-v1 behaviour.
   - Training states come from `DATA_TRAIN_SEEDS` 1,500,000 onwards.
     Held-out reward-eval states come from 1,600,000 onwards. SFT used
     1,000,000–1,000,599. DEV and TEST seeds are never used for training.
2. **Sampling.** Draw `group_size` replies per state from the current policy
   with temperature 1.0, no top-k/top-p and no repetition penalty, using the
   prompt-v2 format.
3. **Parsing.** Parse each reply strictly. An unparseable reply or an
   illegal action gets reward `-invalid_penalty` and no rollout.
4. **Reward.** A valid action is applied to a clone of the snapshot, and the
   tuned 1-ply heuristic then plays `horizon` = 3 more pieces. The clone
   carries the RNG state, so every candidate of a state sees identical
   future pieces. Identical (state, action) pairs share one rollout. The
   reward is:

   `w_lines * lines_in_rollout − (w_holes * holes + w_agg * aggregate_height + w_bump * bumpiness)(final board) − 20 * topped_out`

   The `w_*` are the tuned heuristic weights (D-008). All components are
   logged separately.
5. **Advantages.** A = r − mean(group). There is no std scaling by default;
   see D-021. Groups whose rewards are all equal carry no signal and are not
   trained on.
6. **Loss.** For each sampled reply token:
   `−A · exp(logp − logp.detach()) + β · (exp(ref − logp) − (ref − logp) − 1)`
   (the k3 KL estimator).
   - The loss is averaged over the tokens of a reply, then over the replies
     trained in the step.
   - There is one optimiser step per sampled batch, so the ratio is 1 and no
     clipping is needed.
   - Logits are computed only at reply positions (D-016).
7. **Optimiser.** AdamW on the fresh LoRA only, with grad-norm clip 1.0 and
   fp16 autocast with a GradScaler on CUDA.

## 3. Logging

`metrics.jsonl` gets one row per step with:

- **Rewards:** reward mean and std.
- **Validity and signal:** valid-reply rate, fraction of groups with signal,
  distinct actions per group.
- **Rollout components:** lines, holes, aggregate height, bumpiness,
  top-out rate.
- **Optimisation:** loss, KL, entropy proxy (mean −log p of sampled
  tokens), grad norm, number of replies trained.
- **Timing:** generation, reward and train time.
- **Samples:** the first `log_samples` replies with their reward and
  advantage.

Eval rows, at the start, every `eval_every` steps and at the end, report the
greedy policy on 64 held-out states:

- mean reward;
- valid rate;
- agreement with the 2-ply teacher.

## 4. Evaluation against SFT

The GRPO adapter is evaluated with
`--base-adapter <sft adapter> --adapter <grpo adapter>`, which reproduces the
training stack. It uses the same protocol as the SFT model:

- val500 offline teacher match and regret;
- DEV games at 500 pieces, with the same seeds as SFT.

Primary claims come from game outcomes, not from training reward.

## 5. Safeguards (plan §6)

- **Fair comparison:** candidates for a state share the snapshot and the
  future pieces.
- **Invalid replies:** penalised consistently and logged as the valid rate.
- **Drift:** the KL to the SFT policy is penalised and logged.
- **Checkpoints:** the SFT adapter is the pre-RL checkpoint. GRPO
  checkpoints are saved every `save_every` steps.
- **Collapse:** watch distinct actions per group, the entropy proxy and the
  valid rate.
- **Stop condition:** stop if the eval reward or the valid rate collapses,
  or if KL grows without any gain in eval reward.
