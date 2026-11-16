"""Replay LIBERO Spatial demonstrations and export a dense-reward Parquet dataset."""

import argparse
from contextlib import closing
from itertools import groupby
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from datasets import Dataset, Features, Sequence, Value, concatenate_datasets, load_dataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SETTLING_ACTION = [0, 0, 0, 0, 0, 0, -1]
SETTLING_STEPS = 10
REPLAY_COLUMNS = ['source_file', 'demo_key', 'action', 'poses']
POSE_COMPONENTS = ('x', 'y', 'z', 'axis-angle x', 'axis-angle y', 'axis-angle z', 'gripper')


def original_actions(raw_actions, exported_actions=None):
    # Match the course dataset regeneration's no-op filter. The Parquet export
    # rounded actions to float32 after generating poses with the raw actions.
    actions = []
    for action in raw_actions:
        gripper_unchanged = not actions or action[-1] == actions[-1][-1]
        if np.linalg.norm(action[:-1]) < 1e-4 and gripper_unchanged:
            continue
        actions.append(action)
    actions = np.asarray(actions)
    if exported_actions is not None and not np.array_equal(
        actions.astype(np.float32), np.asarray(exported_actions, dtype=np.float32),
    ):
        raise ValueError('Original actions after no-op filtering do not match the exported sequence')
    return actions


def reset_demo(env, init_state):
    env.reset()
    observation = env.set_init_state(init_state)
    for _ in range(SETTLING_STEPS):
        observation, _, _, _ = env.step(SETTLING_ACTION)
    return observation


def replay_demo(env, init_state, actions, poses, pose_from_observation, pose_atol):
    poses = np.asarray(poses, dtype=np.float32)
    if actions.ndim != 2 or not actions.size or actions.shape[1] != 7 or poses.shape != actions.shape:
        raise ValueError('Expected a nonempty sequence of paired 7-D actions and poses')
    if not np.isfinite(actions).all() or not np.isfinite(poses).all():
        raise ValueError('The saved actions and poses must be finite')

    observation = reset_demo(env, init_state)

    rewards = np.empty(len(actions), dtype=np.float32)
    success = False
    max_error = 0.0
    for step, (action, pose) in enumerate(zip(actions, poses)):
        differences = np.abs(pose_from_observation(observation) - pose)
        component = int(differences.argmax())
        error = float(differences[component])
        if not np.isfinite(error) or error > pose_atol:
            raise ValueError(
                f'Pre-action pose mismatch at step {step}, {POSE_COMPONENTS[component]}: '
                f'{error:.6g} (limit {pose_atol:g})'
            )
        max_error = max(max_error, error)
        observation, reward, _, _ = env.step(action.tolist())
        rewards[step] = reward
        success = success or bool(env.check_success())

    if not np.isfinite(rewards).all():
        raise ValueError('Replay produced a nonfinite reward')
    return rewards.tolist(), max_error, success


def relabel(dataset, raw_dir, pose_atol, *, allow_unsuccessful_replays=False):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import DenseRewardEnv
    from sim_eval import pose_from_observation

    suite = benchmark.get_benchmark_dict()['libero_spatial']()
    bddl_root = Path(get_libero_path('bddl_files'))
    tasks = {task.name + '_demo.hdf5': task for task in suite.tasks}
    dense_rewards = [None] * len(dataset)
    max_error = 0.0
    unsuccessful = 0
    completed = 0

    rows = enumerate(dataset.select_columns(REPLAY_COLUMNS))
    for source_file, demos in groupby(rows, key=lambda entry: entry[1]['source_file']):
        if source_file not in tasks:
            raise ValueError(f'No LIBERO Spatial task matches {source_file!r}')
        pending = {}
        for index, row in demos:
            demo_key = row['demo_key']
            if demo_key in pending:
                raise ValueError(f'Duplicate exported demonstration: {source_file}/{demo_key}')
            pending[demo_key] = (index, row)
        task = tasks[source_file]
        raw_path = raw_dir / source_file
        if not raw_path.is_file():
            raw_path = raw_dir / 'libero_spatial' / source_file
        if not raw_path.is_file():
            raise FileNotFoundError(f'Could not find {source_file} in {raw_dir} or its libero_spatial directory')

        env = DenseRewardEnv(
            bddl_file_name=str(bddl_root / task.problem_folder / task.bddl_file),
            use_camera_obs=False,
            ignore_done=True,
        )
        with closing(env), h5py.File(raw_path, 'r') as raw:
            # The course regeneration seeds each task once, then replays raw
            # demos in numeric order. Earlier demos advance the simulator's RNG.
            env.seed(0)
            raw_demos = raw['data']
            for demo_key in sorted(raw_demos, key=lambda key: int(key.removeprefix('demo_'))):
                try:
                    demo = raw_demos[demo_key]
                    if demo_key not in pending:
                        reset_demo(env, demo['states'][0])
                        for action in original_actions(demo['actions'][()]):
                            env.step(action.tolist())
                        continue

                    index, row = pending.pop(demo_key)
                    actions = original_actions(demo['actions'][()], row['action'])
                    rewards, error, success = replay_demo(
                        env, demo['states'][0], actions, row['poses'], pose_from_observation, pose_atol,
                    )
                    if not success and not allow_unsuccessful_replays:
                        raise ValueError('Replay never reached LIBERO success')
                except (KeyError, IndexError, ValueError, RuntimeError) as exc:
                    raise ValueError(f'{source_file}/{demo_key}: {exc}') from exc
                if not success:
                    unsuccessful += 1
                    print(f'{source_file}/{demo_key}: replay missed the goal; keeping measured rewards', flush=True)
                dense_rewards[index] = rewards
                max_error = max(max_error, error)
                completed += 1
                if not pending:
                    break
        if pending:
            raise ValueError(f'{source_file}: raw HDF5 is missing {sorted(pending)}')
        print(f'{source_file}: {completed}/{len(dataset)} demonstrations relabeled', flush=True)
    return dense_rewards, max_error, unsuccessful


def export_dataset(dataset, dense_rewards, output):
    rewards = Dataset.from_dict(
        {'rewards': dense_rewards},
        features=Features({'rewards': Sequence(Value('float32'))}),
    )
    dense_dataset = concatenate_datasets([dataset.remove_columns('rewards'), rewards], axis=1)
    dense_dataset = dense_dataset.select_columns(dataset.column_names)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        dense_dataset.to_parquet(staged, batch_size=8)
        os.link(staged, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True,
                        help='Directory containing the raw LIBERO Spatial HDF5 files')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='Directory to create train.parquet in')
    parser.add_argument('--dataset', default='gberseth/libero_spatial_sequence',
                        help='Source dataset repo ID or local Parquet directory')
    parser.add_argument('--limit', type=int, help='Replay only the first N demonstrations for a pilot')
    parser.add_argument('--pose-atol', type=float, default=0.01,
                        help='Maximum absolute error in any pre-action pose component (default: 0.01)')
    parser.add_argument('--allow-unsuccessful-replays', action='store_true',
                        help='Keep measured rewards for pose-aligned replays that miss the LIBERO goal')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if not np.isfinite(args.pose_atol) or args.pose_atol <= 0:
        parser.error('--pose-atol must be finite and positive')
    if not args.raw_dir.is_dir():
        parser.error(f'Raw HDF5 directory does not exist: {args.raw_dir}')
    output = args.output_dir / 'train.parquet'
    if output.exists():
        parser.error(f'Output already exists: {output}')

    dataset = load_dataset(args.dataset, split='train')
    missing = set(REPLAY_COLUMNS + ['rewards']) - set(dataset.column_names)
    if missing or not len(dataset):
        parser.error(f'Expected a nonempty training split with replay columns. Missing: {sorted(missing)}')
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    try:
        dense_rewards, max_error, unsuccessful = relabel(
            dataset, args.raw_dir, args.pose_atol,
            allow_unsuccessful_replays=args.allow_unsuccessful_replays,
        )
        export_dataset(dataset, dense_rewards, output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Wrote {len(dataset)} demonstrations to {output} (maximum pose error: {max_error:.6g}, '
          f'unsuccessful replays: {unsuccessful})')


if __name__ == '__main__':
    main()
