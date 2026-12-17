"""Compare Dreamer checkpoints on held-out LIBERO actions and ablate plain CEM."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import csv
import json
from pathlib import Path
import sys
import random

import dill
import h5py
import numpy as np
from omegaconf import OmegaConf
import pyarrow.parquet as pq
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamerV3 import DreamerV3
from planning import CEMPlanner
from utils.relabel_libero_rewards import original_actions, reset_demo
from sim_eval import eval_libero, pose_from_observation

DATA_DIR = Path(__file__).resolve().parents[2] / 'data' / 'hw2'
ABLATIONS = ((5, 3), (10, 1), (10, 3), (10, 5), (20, 3))


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def append_record(path, row):
    with path.open('a') as file:
        file.write(json.dumps(row, allow_nan=False) + '\n')


def save_table(path, rows):
    if rows:
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def load_planner(cfg, checkpoint):
    channels = cfg.image_shape[2]
    model = DreamerV3(obs_shape=(channels, *cfg.image_shape[:2]), action_dim=cfg.action_dim, cfg=cfg)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', pickle_module=dill, weights_only=False))
    model.to(cfg.device).eval()
    return CEMPlanner(model, cfg.action_dim, cfg).eval()


def heldout_demos(dataset, indices, tasks, count):
    parquet = pq.ParquetFile(dataset)
    keys = parquet.read(columns=['source_file', 'demo_key']).to_pylist()
    if any(i < 0 or i >= len(keys) for i in indices):
        raise ValueError('The saved validation indices do not fit this Parquet dataset.')
    chosen = defaultdict(list)
    sources = {task.name + '_demo.hdf5': task_id for task_id, task in tasks.items()}
    for index in sorted(indices):
        task_id = sources.get(keys[index]['source_file'])
        if task_id is not None and len(chosen[task_id]) < count:
            chosen[task_id].append(index)
    missing = set(tasks) - chosen.keys()
    if missing:
        print(f'No held-out demos for task IDs {sorted(missing)}.', flush=True)
    wanted = {index: task_id for task_id, indices in chosen.items() for index in indices}
    yield from read_demo_rows(parquet, wanted)


def read_demo_rows(parquet, wanted):
    if any(i < 0 or i >= parquet.metadata.num_rows for i in wanted):
        raise ValueError('Candidate indices do not fit this Parquet dataset.')
    offset = 0
    for group in range(parquet.num_row_groups):
        length = parquet.metadata.row_group(group).num_rows
        selected = [i for i in sorted(wanted) if offset <= i < offset + length]
        if selected:
            columns = ['source_file', 'demo_key', 'img', 'action', 'poses', 'rewards']
            table = parquet.read_row_group(group, columns=columns)
            for index in selected:
                row = table.slice(index - offset, 1).to_pylist()[0]
                yield index, wanted[index], row
        offset += length


def load_saved_banks(args, tasks):
    by_demo = defaultdict(list)
    with args.rescore_saved_bank.open() as file:
        for line in file:
            row = json.loads(line)
            if row['task_id'] in tasks:
                by_demo[row['dataset_row']].append(row)
    wanted = {index: rows[0]['task_id'] for index, rows in by_demo.items()}
    banks = []
    for index, task_id, demo in read_demo_rows(pq.ParquetFile(args.dataset), wanted):
        rows = by_demo[index]
        frames = np.asarray(demo['img'][:max(row['anchor'] for row in rows) + 1])
        actions = np.asarray(demo['action'])
        for row in rows:
            if (row['source_file'], row['demo_key']) != (demo['source_file'], demo['demo_key']):
                raise ValueError(f'Saved episode key does not match dataset row {index}.')
            if any(len(c['actions']) < max(args.horizons) for c in row['candidates']):
                raise ValueError('Requested horizon exceeds the saved candidate length.')
            banks.append((row, frames, actions, tasks[task_id].language))
    if not banks:
        raise ValueError('No saved candidate banks matched the requested tasks.')
    return banks


def record_reward_errors(output, epoch, bank, trace, horizons, totals, step_errors):
    for candidate, predictions in zip(bank['candidates'], trace):
        actual = np.asarray(candidate['sim_rewards'][:max(horizons)])
        predicted = predictions[:len(actual), 0].astype(np.float64)
        error = predicted - actual
        absolute = np.abs(error)
        append_record(output / 'reward_predictions.jsonl', {
            'epoch': epoch, 'task_id': bank['task_id'], 'dataset_row': bank['dataset_row'],
            'demo_key': bank['demo_key'], 'anchor': bank['anchor'], 'candidate': candidate['name'],
            'sim_rewards': actual.tolist(), 'predicted_rewards': predicted.tolist(),
        })
        for step, value in enumerate(absolute, 1):
            step_errors[step].append(float(value))
        for horizon in horizons:
            window = error[:horizon]
            if len(window):
                totals[horizon].append((float(absolute[:horizon].sum()), len(window), abs(float(window.sum()))))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def observe_anchors(model, frames, actions, anchors, instruction):
    """The state at index t observes image t and uses the action at t-1."""
    device = model.cfg.device
    images = model.preprocess_image_batch(torch.as_tensor(frames, device=device)).flip((-1,))
    embeddings = model.encode_images(images)
    actions = model.encode_action(torch.as_tensor(actions, dtype=torch.float32, device=device))
    state = model.get_initial_state(1, device)
    previous = torch.zeros_like(actions[:1])
    goal = None
    if model.cfg.world_model.use_text_goal:
        goal = model.goal_proj(model.encode_text_goal(instruction, model.tokenizer, model.text_model))
    states = {}
    for step in range(max(anchors) + 1):
        state = model.rssm_step(state, previous, embeddings[step:step + 1])
        if step in anchors:
            states[step] = {key: state[key] for key in ('h', 'z')}
        previous = actions[step:step + 1]
    return states, goal


def start_branch(env, init_state, prefix, seed):
    """Replay the same prefix to restore simulator and controller history."""
    seed_all(seed)
    env.seed(seed)
    observation = reset_demo(env, init_state)
    for action in prefix:
        observation, _, done, _ = env.step(action.tolist())
        if done or env.check_success():
            raise ValueError('The expert already ended the episode before this anchor.')
    return observation, env.env.sim.get_state().flatten().copy()


def simulator_rewards(env, actions):
    rewards = []
    success = False
    for action in actions:
        _, reward, done, _ = env.step(action.tolist())
        rewards.append(float(reward))
        success = bool(env.check_success())
        if done or success:
            break
    return rewards, success


def candidate_bank(expert, previous_gripper, rng, perturbations, proposal):
    noop = np.zeros_like(expert)
    noop[:, -1] = previous_gripper
    candidates = [('expert', expert), ('hold_still', noop)]
    for i in range(perturbations):
        perturbed = expert.copy()
        perturbed[:, :-1] += rng.normal(0, .2, size=expert[:, :-1].shape)
        candidates.append((f'perturbed_{i + 1}', perturbed.clip(-1, 1)))
    candidates.append(('cem', proposal))
    return candidates


@torch.no_grad()
def collect_banks(args, cfg, tasks, suite_path, checkpoints, metadata, output):
    from libero.libero.envs import DenseRewardEnv

    horizon = max(args.horizons)
    proposal_epoch = max(checkpoints)
    cfg.planner.horizon = horizon
    cfg.planner.initialize_prev = False
    planner = load_planner(cfg, checkpoints[proposal_epoch])
    model = planner.wm
    banks = []
    for index, task_id, demo in heldout_demos(args.dataset, metadata['validation_episode_indices'],
                                             tasks, args.demos_per_task):
        task = tasks[task_id]
        raw_path = args.raw_dir / demo['source_file']
        with h5py.File(raw_path, 'r') as file:
            raw = file['data'][demo['demo_key']]
            init_state = raw['states'][0]
            actions = original_actions(raw['actions'][()], demo['action'])
        if len(actions) < horizon:
            print(f'Skipping task {task_id} {demo["demo_key"]}. Shorter than horizon {horizon}.', flush=True)
            continue
        anchors = sorted(set(np.linspace(0, len(actions) - horizon, args.anchors).astype(int).tolist()))
        frames = np.asarray(demo['img'][:max(anchors) + 1])
        seed_all(args.seed + index)
        states, goal = observe_anchors(model, frames, actions, anchors, task.language)
        bddl = suite_path / task.problem_folder / task.bddl_file
        with closing(DenseRewardEnv(bddl_file_name=str(bddl), use_camera_obs=False)) as env:
            for anchor in anchors:
                seed = args.seed + index * 1000 + anchor
                try:
                    observation, reference = start_branch(env, init_state, actions[:anchor], seed)
                except ValueError as exc:
                    print(f'Skipping row {index} step {anchor}. {exc}', flush=True)
                    continue
                pose_error = float(np.max(np.abs(pose_from_observation(observation) - demo['poses'][anchor])))
                if pose_error > args.pose_atol:
                    print(f'Skipping row {index} step {anchor}. Demo pose error {pose_error:.4g}.', flush=True)
                    continue

                seed_all(seed)
                plan, _ = planner.plan(states[anchor], text_goal=goal)
                proposal = model.decode_action(plan).clamp(-1, 1).cpu().numpy()
                expert = actions[anchor:anchor + horizon]
                previous_gripper = actions[anchor - 1, -1] if anchor else -1
                candidates = candidate_bank(expert, previous_gripper, np.random.default_rng(seed),
                                            args.perturbations, proposal)
                results = []
                for name, sequence in candidates:
                    _, initial = start_branch(env, init_state, actions[:anchor], seed)
                    np.testing.assert_allclose(initial, reference, rtol=0, atol=1e-7,
                                               err_msg=f'Candidate reset mismatch at row {index}, step {anchor}')
                    rewards, success = simulator_rewards(env, sequence)
                    results.append({'name': name, 'actions': sequence.tolist(),
                                    'sim_rewards': rewards, 'sim_success': success})
                bank = {'dataset_row': index, 'task_id': task_id, 'demo_key': demo['demo_key'],
                        'source_file': demo['source_file'], 'anchor': anchor, 'seed': seed,
                        'pose_max_error': pose_error, 'proposal_epoch': proposal_epoch,
                        'expert_recorded_rewards': demo['rewards'][anchor:anchor + horizon],
                        'candidates': results}
                append_record(output / 'candidate_bank.jsonl', bank)
                banks.append((bank, frames, actions, task.language))
                print(f'Collected bank for task {task_id}, {demo["demo_key"]}, step {anchor}.', flush=True)
    if not banks:
        raise ValueError('No candidate banks passed the replay checks.')
    return banks


def ranking_metrics(predicted, measured):
    """Regret uses simulator return and the candidate chosen by Dreamer."""
    selected = int(np.argmax(predicted))
    upper = np.triu_indices(len(predicted), k=1)
    actual_diff = (measured[:, None] - measured[None, :])[upper]
    predicted_diff = (predicted[:, None] - predicted[None, :])[upper]
    untied = ~np.isclose(actual_diff, 0, atol=1e-6)
    agreement = None
    if untied.any():
        agreement = float((np.sign(actual_diff[untied]) == np.sign(predicted_diff[untied])).mean())
    return selected, float(measured.max() - measured[selected]), agreement


@torch.no_grad()
def score_banks(args, cfg, checkpoints, banks, output):
    summary, reward_summary, step_summary = [], [], []
    for epoch, checkpoint in sorted(checkpoints.items()):
        planner = load_planner(cfg, checkpoint)
        model = planner.wm
        by_demo = defaultdict(list)
        rows = defaultdict(list)
        totals, step_errors = defaultdict(list), defaultdict(list)
        for entry in banks:
            by_demo[entry[0]['dataset_row']].append(entry)
        for index, starts in by_demo.items():
            _, frames, actions, instruction = starts[0]
            seed_all(args.seed + index)
            states, goal = observe_anchors(model, frames, actions, [b[0]['anchor'] for b in starts], instruction)
            for bank, _, _, _ in starts:
                candidates = bank['candidates']
                sequences = model.encode_action(torch.tensor([c['actions'] for c in candidates],
                                                              dtype=torch.float32, device=cfg.device))
                seed_all(bank['seed'])
                trace = planner._evaluate_sequences_dreamer(
                    states[bank['anchor']], sequences.repeat_interleave(args.latent_samples, dim=0),
                    goal, return_trace=True,
                )
                trace = trace.reshape(len(candidates), args.latent_samples, sequences.shape[1], 3).mean(1).cpu().numpy()
                if args.rescore_saved_bank:
                    record_reward_errors(output, epoch, bank, trace, args.horizons, totals, step_errors)
                    continue
                for horizon in args.horizons:
                    predicted = trace[:, horizon - 1, 2]
                    measured = np.array([sum(c['sim_rewards'][:horizon]) for c in candidates])
                    selected, regret, agreement = ranking_metrics(predicted, measured)
                    expert_mae = float(np.abs(trace[0, :horizon, 0] - bank['expert_recorded_rewards'][:horizon]).mean())
                    metrics = {'selection_regret': regret, 'pairwise_agreement': agreement,
                               'expert_step_reward_mae': expert_mae,
                               'expert_recorded_return_error': abs(float(predicted[0]) - sum(bank['expert_recorded_rewards'][:horizon])),
                               'picked_best': regret <= 1e-6}
                    append_record(output / 'checkpoint_scores.jsonl', {
                        'epoch': epoch, 'horizon': horizon, 'dataset_row': index, 'task_id': bank['task_id'],
                        'anchor': bank['anchor'], **metrics, 'selected': candidates[selected]['name'],
                        'expert_predicted_step_rewards': trace[0, :horizon, 0].tolist(),
                        'expert_predicted_continue': trace[0, :horizon, 1].tolist(),
                        'candidates': [{'name': c['name'], 'predicted_return': float(p), 'sim_return': float(y)}
                                       for c, p, y in zip(candidates, predicted, measured)],
                    })
                    rows[horizon].append(metrics)
        if args.rescore_saved_bank:
            for horizon, values in sorted(totals.items()):
                errors, counts, return_errors = zip(*values)
                reward_summary.append({'epoch': epoch, 'horizon': horizon, 'matched_steps': sum(counts),
                                       'candidate_sequences': len(values),
                                       'reward_mae': sum(errors) / sum(counts),
                                       'matched_return_mae': float(np.mean(return_errors))})
            for step, errors in sorted(step_errors.items()):
                step_summary.append({'epoch': epoch, 'step': step, 'matched_steps': len(errors),
                                     'reward_mae': float(np.mean(errors))})
            save_table(output / 'reward_error_summary.csv', reward_summary)
            save_table(output / 'reward_error_by_step.csv', step_summary)
        for horizon, metrics in sorted(rows.items()):
            aggregate = {}
            for key in metrics[0]:
                values = [r[key] for r in metrics if r[key] is not None]
                aggregate[key] = float(np.mean(values)) if values else None
            summary.append({'epoch': epoch, 'horizon': horizon, 'anchors': len(metrics), **aggregate})
        save_table(output / 'checkpoint_summary.csv', summary)
        print(f'Scored epoch {epoch}.', flush=True)
    return summary


def run_ablation(args, cfg, checkpoint, epoch, output):
    results = []
    model = load_planner(cfg, checkpoint).wm
    for horizon, iterations in args.ablation_settings:
        cfg.planner.horizon = horizon
        cfg.planner.num_iterations = iterations
        cfg.planner.initialize_prev = False
        cfg.sim.eval_tasks = args.tasks
        cfg.sim.seed = args.seed
        cfg.sim.libero_init_state_file = cfg.sim.libero_init_state_hf_repo = ''
        if args.episode_length is not None:
            cfg.sim.episode_length = args.episode_length
        planner = CEMPlanner(model, cfg.action_dim, cfg).eval()
        folder = output / f'cem_h{horizon}_i{iterations}'
        folder.mkdir()
        result = eval_libero(planner, cfg.device, cfg, log_dir=str(folder),
                             tokenizer=getattr(model, 'tokenizer', None), text_model=getattr(model, 'text_model', None),
                             checkpoint_ids={'world_model': {'path': str(checkpoint)}},
                             collect_observations=False, collect_infos=False, save_videos=args.videos,
                             init_state_indices=args.ablation_init_states)
        results.append({'epoch': epoch, 'horizon': horizon, 'iterations': iterations,
                        'candidates': cfg.planner.num_samples, 'elites': cfg.planner.num_elites,
                        'episodes': len(result['traj']), 'success_rate': result['success_rate'],
                        'mean_episode_return': float(np.mean([sum(t['rewards']) for t in result['traj']])),
                        'planning_time_ms': result['planning_time_ms']})
        save_table(output / 'cem_ablation.csv', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='World-model run with checkpoints and saved configs.')
    parser.add_argument('--epochs', type=int, nargs='+', required=True, help='One-based checkpoint epochs.')
    parser.add_argument('--dataset', type=Path, default=DATA_DIR / 'libero_spatial_dense' / 'train.parquet')
    parser.add_argument('--raw-dir', type=Path, default=DATA_DIR / 'raw_libero' / 'libero_spatial')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--tasks', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--horizons', type=int, nargs='+', default=[1, 5, 10, 20])
    parser.add_argument('--demos-per-task', type=int, default=1)
    parser.add_argument('--anchors', type=int, default=3, help='Number of starting frames per demo.')
    parser.add_argument('--perturbations', type=int, default=4)
    parser.add_argument('--latent-samples', type=int, default=8)
    parser.add_argument('--pose-atol', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--ablation-init-states', type=int, nargs='+', default=[1])
    parser.add_argument('--ablation-epoch', type=int, help='Defaults to the checkpoint with minimum 10-step regret.')
    parser.add_argument('--ablation-settings', nargs='+', default=[f'{h}x{i}' for h, i in ABLATIONS],
                        help='Horizon x iterations pairs, for example 10x3.')
    parser.add_argument('--episode-length', type=int, help='Override the closed-loop time limit, useful for smoke tests.')
    parser.add_argument('--rescore-saved-bank', type=Path,
                        help='Compute reward errors from a saved candidate_bank.jsonl without simulator rollouts.')
    parser.add_argument('--skip-ablation', action='store_true')
    parser.add_argument('--skip-probe', action='store_true')
    parser.add_argument('--videos', action='store_true', help='Save closed-loop videos.')
    args = parser.parse_args()
    if args.rescore_saved_bank:
        if args.skip_probe:
            parser.error('--rescore-saved-bank requires scoring.')
        args.skip_ablation = True
    if args.skip_probe and args.skip_ablation:
        parser.error('Choose at least one evaluation stage.')
    try:
        args.ablation_settings = [tuple(map(int, pair.split('x'))) for pair in args.ablation_settings]
        if any(len(pair) != 2 or min(pair) <= 0 for pair in args.ablation_settings):
            raise ValueError
    except ValueError:
        parser.error('--ablation-settings expects positive pairs such as 10x3.')
    if min(*args.horizons, args.demos_per_task, args.anchors, args.latent_samples) < 1 or args.perturbations < 0:
        parser.error('Counts and horizons must be positive. Perturbations can be zero.')
    if args.ablation_epoch is not None and args.ablation_epoch not in args.epochs:
        parser.error('--ablation-epoch must be among --epochs.')

    from libero.libero import benchmark, get_libero_path

    cfg = OmegaConf.load(args.run_dir / 'training_config.yaml')
    if cfg.world_model.type != 'dreamer' or cfg.sim.task_set != 'libero_spatial':
        parser.error('This script expects a LIBERO Spatial Dreamer run.')
    cfg.device = args.device
    cfg.testing = True
    if 'legacy_image_range' not in cfg.world_model:
        cfg.world_model.legacy_image_range = True
    suite = benchmark.get_benchmark_dict()['libero_spatial']()
    tasks = {task_id: suite.get_task(task_id) for task_id in args.tasks}
    metadata = json.loads((args.run_dir / 'run_metadata.json').read_text())
    checkpoints = {}
    for epoch in args.epochs:
        matches = sorted(args.run_dir.glob(f'model_epoch_{epoch}_batch_*.pth'))
        if len(matches) != 1:
            parser.error(f'Expected one model_epoch_{epoch}_batch_*.pth, found {len(matches)}.')
        checkpoints[epoch] = matches[0].resolve()

    output = args.output_dir or args.run_dir / 'planning_evals' / datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output.mkdir(parents=True, exist_ok=False)
    manifest = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    save_json(output / 'settings.json', dict(manifest, checkpoints={e: str(p) for e, p in checkpoints.items()},
                                            planner=OmegaConf.to_container(cfg.planner, resolve=True)))
    print(f'Writing results to {output}', flush=True)

    if not args.skip_probe:
        if args.rescore_saved_bank:
            banks = load_saved_banks(args, tasks)
        else:
            banks = collect_banks(args, cfg, tasks, Path(get_libero_path('bddl_files')), checkpoints, metadata, output)
        summary = score_banks(args, cfg, checkpoints, banks, output)
    else:
        summary = []
    if not args.skip_ablation:
        selection_horizon = 10 if 10 in args.horizons else max(args.horizons)
        eligible = [row for row in summary if row['horizon'] == selection_horizon]
        selected = args.ablation_epoch or (min(eligible, key=lambda row: row['selection_regret'])['epoch']
                                           if eligible else max(checkpoints))
        run_ablation(args, cfg, checkpoints[selected], selected, output)


if __name__ == '__main__':
    main()
