# HW2 Parts 1 and 2 experiments

These experiments use `+experiment=...` Hydra groups and a process launcher.
W&B uses project **robot-learning-hw2**, with distinct run names below. Creating
the profiles does not launch training.

Run from the repository root with the simulator environment activated. Use the
existing course checkout for imports:

```bash
export PYTHONPATH="$PWD/../LIBERO-course${PYTHONPATH:+:$PYTHONPATH}"
```

The common profile uses the fixed offline demonstrations, the existing
training-only action/pose statistics, split seed 42, training seed 1337, and
evaluation seed 0. Evaluation uses five bundled initial states for each of the
ten LIBERO spatial tasks, with a 500-step limit. Keeping the data fixed avoids
changing the training population between comparisons; online collection can be
enabled explicitly with `use_random_data=true`.

Training profiles start with 50 epochs, validation every five epochs, and
world-model simulation every ten epochs plus the final epoch. An epoch currently
performs one accumulated optimizer update. Inspect validation curves and increase
the budgets with `use_policy.num_epochs=...` or `world_model.num_epochs=...` as
needed. All CEM profiles use three iterations and disable previous-plan initialization.

| Profile | W&B run name | Purpose |
| --- | --- | --- |
| `01_01_simple_cem` | `q1_simple_cem` | Train the world model; evaluate baseline CEM, horizon 10, 100 candidates |
| `01_02_cem_eval` | `q1_cem_h<H>_n<N>` | Evaluate an existing world model with baseline CEM |
| `01_03_horizon5`, `01_04_horizon10`, `01_05_horizon15` | `q1_horizon5`, etc. | Horizon comparison with 100 candidates and 10 elites |
| `01_06_samples50`, `01_07_samples100`, `01_08_samples200` | `q1_samples50`, etc. | Candidate-count comparison at horizon 10, keeping 10 elites |
| `02_01_policy_training` | `q2_policy_training` | Train policy first; evaluate policy alone; no world-model training |
| `02_02_policy_lr_ablation` | `q2_policy_lr_ablation` | Same policy training, learning rate 0.0003 instead of 0.001 |
| `02_03_policy_only` | `q2_policy_only` | Evaluate a saved policy directly |
| `02_04_policy_cem` | `q2_policy_cem` | Evaluate fixed world model and policy, 50 candidates and 5 elites |
| `02_05_policy_cem100` | `q2_policy_cem100` | Policy-guided CEM with 100 candidates and 10 elites |
| `02_06_policy_cem_lr_ablation` | `q2_policy_cem_lr_ablation` | Evaluate the alternative-learning-rate policy with 50 candidates |

## Train the checkpoints

```bash
python hw2/run_experiments.py 01_01_simple_cem 02_01_policy_training
```

The launcher runs sequentially by default and captures console logs in
`data/hw2/launch_logs/`. Each process gets its own W&B run and directory:

```text
data/hw2/<experiment.name>/seed_<r_seed>/<timestamp>/
```

The directory contains `.hydra/`, `training_config.yaml`, `run_metadata.json`,
`training_logs.jsonl`, evaluation JSON files, videos, and applicable checkpoints.
`02_01_policy_training` produces `policy.pth`; `01_01_simple_cem` produces `miniGRP.pth` and
periodic world-model checkpoints. Use absolute checkpoint paths: Hydra changes
the process working directory to its run directory.

After training, set these to the actual files from the two output directories:

```bash
export HW2_POLICY="/absolute/path/to/q2_policy_training/run/policy.pth"
export HW2_WORLD_MODEL="/absolute/path/to/q1_simple_cem/run/miniGRP.pth"
```

Checkpoint-based profiles deliberately require explicit paths; they do not guess
which previous run to use.

## Part 1: fixed-checkpoint comparisons

```bash
python hw2/run_experiments.py \
  01_03_horizon5 01_04_horizon10 01_05_horizon15 01_06_samples50 01_08_samples200 \
  --override "world_model.checkpoints.path=$HW2_WORLD_MODEL"
```

`01_04_horizon10`, `01_07_samples100`, and default `01_02_cem_eval` have identical planning settings,
so reuse `01_04_horizon10` as the 100-candidate reference rather than rerunning it.
These profiles perform evaluation only and never retrain the loaded world model.

## Part 2: policy-only and policy-guided comparisons

```bash
python hw2/run_experiments.py \
  02_03_policy_only 02_04_policy_cem 02_05_policy_cem100 \
  --override "world_model.checkpoints.path=$HW2_WORLD_MODEL" \
  --override "use_policy.checkpoints.path=$HW2_POLICY"
```

`02_03_policy_only` ignores the world-model checkpoint because loading is disabled in
that profile. Compare `02_04_policy_cem` against the Part 1 100-candidate reference for
the homework's efficiency question. `02_05_policy_cem100` provides a comparison with
the same candidate and elite counts. Keep checkpoints, initial states, horizon,
and evaluation seed fixed.

Train the required policy-training ablation, then evaluate its saved policy:

```bash
python hw2/run_experiments.py 02_02_policy_lr_ablation
export HW2_ABLATION_POLICY="/absolute/path/to/q2_policy_lr_ablation/run/policy.pth"
python hw2/run_experiments.py 02_06_policy_cem_lr_ablation \
  --override "world_model.checkpoints.path=$HW2_WORLD_MODEL" \
  --override "use_policy.checkpoints.path=$HW2_ABLATION_POLICY"
```

For Part 1's required failure-case change, rerun `01_02_cem_eval` with the chosen
override and a distinct `experiment.name`. Choose that change after inspecting
the baseline failure, and report its effect using the same evaluation cases.

## Dense reward labels for the LIBERO demonstrations

Use the course LIBERO fork for replay so the reward matches simulation during
training. If `import gym` fails in the active environment, install the legacy
Gym version required by the course fork.

```bash
python -m pip install 'gym==0.25.2'
```

From the repository root, download the raw HDF5 for task 0.

```bash
hf download yifengzhu-hf/LIBERO-datasets \
  libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5 \
  --repo-type dataset --local-dir data/hw2/raw_libero
```

Check the first demonstration before relabeling the full dataset.

```bash
export PYTHONPATH="$PWD/../LIBERO-course${PYTHONPATH:+:$PYTHONPATH}"
python hw2/utils/relabel_libero_rewards.py \
  --raw-dir data/hw2/raw_libero --output-dir data/hw2/libero_spatial_dense_pilot \
  --limit 1
```

After the pilot passes, download the rest of the raw HDF5s and relabel all demos.

```bash
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset \
  --include 'libero_spatial/*' --local-dir data/hw2/raw_libero
python hw2/utils/relabel_libero_rewards.py \
  --raw-dir data/hw2/raw_libero --output-dir data/hw2/libero_spatial_dense \
  --allow-unsuccessful-replays
```

The script matches each row to its saved reset state by
`source_file` and `demo_key` and replays the original HDF5 actions at their
original precision after checking them against the exported action sequence.
It follows the original task seed and numeric demo order, including earlier
raw demos needed to reproduce the simulator state. It checks pre-action
poses and simulator success before writing a new
`train.parquet`. It preserves the input row order and every
column except `rewards`. Use `--dataset` to read from a local Parquet directory
or a different source repository.

If a replay on the relabeling machine matches the saved poses but misses the
goal, `--allow-unsuccessful-replays` keeps the simulator's measured dense
rewards and lists the affected demos in the log. The pose check still applies.
When replay and training run on different machines, generate the Parquet on
the machine whose replay matches and sync the completed file before training.

For the dense-label experiment, pass
`--override "dataset.to_name=$PWD/data/hw2/libero_spatial_dense"` to the
`01_01_simple_cem` launcher. Use `use_random_data=false` for the offline comparison
and `use_random_data=true` to also collect rollouts. The simple model's buffer
loads only the action, pose, reward, and termination data. Use the same training
split and planner settings for the comparisons. For held-out evaluation of the
online run, use initial states that were excluded from collection.

`eval_vid_iters` sets the interval between simulator evaluations. With online
collection enabled, those evaluations also add rollouts to the buffer. For
example, use `--override eval_vid_iters=10` for the online run and keep the
default of 50 for the offline run. `01_01_simple_cem` saves videos after the first,
middle, and final epochs (`sim.video_interval=milestones`). A separate midpoint
evaluation is added if it falls between scheduled evaluations. That extra
evaluation does not add rollouts to the buffer. Metrics are logged at every
evaluation. Set `sim.video_interval=0` to record only the final evaluation,
`null` to record every evaluation, or a positive multiple of `eval_vid_iters`
to record at a regular interval and at the end.

## Overrides, seeds, and previews

Direct Hydra commands also work:

```bash
python hw2/dreamer_model_trainer.py +experiment=01_01_simple_cem
python hw2/dreamer_model_trainer.py --multirun \
  +experiment=02_01_policy_training r_seed=1337,1338,1339
```

Training seeds affect initialization and shuffling; `sim.seed` controls evaluation
randomness. Keep `dataset.split_seed=42` and the dataset unchanged to match the
precomputed normalization statistics. For multiple trained seeds, pair each
policy/world-model checkpoint explicitly during evaluation.

Preview the launcher without starting processes:

```bash
python hw2/run_experiments.py 01_01_simple_cem 02_01_policy_training --dry-run
```

An initial short check can use one epoch, one task, one initial state, and five
environment steps:

```bash
python hw2/run_experiments.py 01_01_simple_cem \
  --override world_model.num_epochs=1 \
  --override 'sim.eval_tasks=[0]' \
  --override sim.eval_episodes=1 \
  --override sim.episode_length=5
```

`--parallel 2` is available as in HW1; default sequential execution avoids sharing
GPU memory between runs. W&B remains online unless `WANDB_MODE=offline` is set.

## Train Dreamer, then train the image policy

Run from the repository root with the course LIBERO checkout on `PYTHONPATH`,
as above. Use the same dataset, normalization, and goal-conditioning settings
for both stages. The Dreamer profiles use the local dense-reward demonstrations
for LIBERO Spatial task ID 1 and evaluate that same task. Both training profiles
run for 100 epochs by default.

```bash
trainer=hw2/dreamer_model_trainer.py
# Part 3. Train Dreamer and evaluate plain CEM.
python "$trainer" +experiment=03_dreamer_cem

# Part 4. Set this to the miniGRP.pth produced by that run.
world_checkpoint="/absolute/path/to/q3_dreamer_cem/run/miniGRP.pth"
python "$trainer" +experiment=04_01_dreamer_policy \
  "world_model.checkpoints.path=$world_checkpoint" \
  use_policy.cache_image_embeddings=true

# Evaluate with the same world model and the selected behavior-cloning policy.
policy_checkpoint="/absolute/path/to/q4_dreamer_policy/run/policy.pth"
python "$trainer" +experiment=04_02_dreamer_policy_cem \
  "world_model.checkpoints.path=$world_checkpoint" \
  "use_policy.checkpoints.path=$policy_checkpoint"
```

The policy stage freezes Dreamer and saves the policy with the lowest held-out
behavior-cloning loss. Its final rollout uses the policy directly. The last
command evaluates policy-guided CEM with 50 candidates. Use the same task set,
initial states, and horizon when comparing with the SimpleWorldModel runs.
For the robustness check, repeat evaluation with another `sim.seed`.

Evaluation saves one MP4 per task run and initial state. W&B logs each video
under its own `eval/task_<id>/run_<run>/init_<id>/video` key, with matching
success, return, and length metrics. Video captions identify the instruction
and outcome. `evaluation_results_<iteration>.json` maps those task IDs and
instructions to local video paths. Videos include the initial and final frames.

`use_policy.cache_image_embeddings=true` encodes the training and validation
images once before behavior cloning, using the same preprocessing as uncached
training. Embeddings stay in CPU RAM and replace RGB inputs only during policy
training. Dreamer states are still sampled each pass, and subsequent world-model
training uses the original images. The cache is rebuilt for each invocation and
defaults to disabled. With the experiment launcher, pass:

```bash
python hw2/run_experiments.py 04_01_dreamer_policy \
  --override "world_model.checkpoints.path=$world_checkpoint" \
  --override use_policy.cache_image_embeddings=true
```

### Resume a completed world-model run

At the end of training, the trainer writes `training_state.pth` with the model,
Adam state, learning-rate scheduler, and completed epoch count. To run 50 more
epochs from a completed run, pass its absolute path.

Enable `save_on_interrupt=true` to write the same checkpoint when Ctrl-C arrives
during world-model training or its evaluation. With `run_experiments.py`, pass
`--override save_on_interrupt=true`. An active optimizer update finishes before
saving. An interrupted batch's accumulated gradients are discarded, and the
completed epoch count identifies the last finished update. The trainer exits
with status 130 after saving in the run directory. Resume rebuilds the replay
buffer using the existing dataset-loading path.

```bash
python "$trainer" +experiment=03_dreamer_cem world_model.num_epochs=50 \
  resume_training.path=/absolute/path/to/training_state.pth \
  resume_training.continue_learning_schedule=false
```

With `false`, the new schedule starts at `learning_rate` and decays over the
additional epochs while preserving Adam's state. With `true`, the original
schedule is restored and a finished schedule stays at its final learning rate.
Keep the original dataset, split seed, and model settings for the continuation.
Each invocation uses a new run directory, and epoch numbers continue from the
saved count. Use the new run's `miniGRP.pth` for policy training.
