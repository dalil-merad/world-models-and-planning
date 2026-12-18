"""Generate HW2 report plots and tables from existing experiment artifacts."""

import argparse
from datetime import datetime
from functools import lru_cache
import csv
import json
import math
from pathlib import Path
import sys
import shutil
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2] / 'data' / 'hw2'
RUNS = {
    'simple_train': 'q1_dense_online',
    'horizon5': 'q1_horizon5', 'horizon10': 'q1_horizon10', 'horizon15': 'q1_horizon15',
    'samples50': 'q1_samples50', 'samples200': 'q1_samples200',
    'simple_policy_train': 'q2_policy_training',
    'simple_policy_only': 'q2_policy_only',
    'simple_cem50': 'q2_policy_cem', 'simple_cem100': 'q2_policy_cem100',
    'dreamer_train': 'q3_dreamer_10tasks_online',
    'dreamer_policy_train': 'q4_dreamer_10tasks_bc',
    'dreamer_cem': 'q4_dreamer_10tasks_policy_cem_n100_h10',
}
LOSS_KEYS = ('total_loss', 'pose_loss', 'recon_loss', 'reward_loss', 'continue_loss', 'dyn_loss', 'rep_loss')


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as file:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def average(values):
    values = list(values)
    return mean(values) if values else None


def choose_run(path):
    if (path / 'training_config.yaml').is_file():
        return path
    runs = [p.parent for p in path.glob('*/training_config.yaml')]
    runs += [p.parent for p in path.glob('seed_*/*/training_config.yaml')]
    return max(runs, key=lambda p: p.name) if runs else None


def load_metrics(path):
    rows = []
    if path.is_file():
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    if i != len(lines) - 1:
                        raise
                    print(f'Skipping incomplete final line in {path}')
    return rows


def resolve_checkpoint(path, root):
    if not path:
        return None
    path = Path(path)
    if path.is_file():
        return path.resolve()
    for i in range(len(path.parts) - 1):
        if path.parts[i:i + 2] == ('data', 'hw2'):
            relocated = root.joinpath(*path.parts[i + 2:])
            if relocated.is_file():
                return relocated.resolve()
    return None


@lru_cache(maxsize=None)
def parameter_count(path):
    if path is None:
        return None
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    buffers = ('.running_mean', '.running_var', '.num_batches_tracked')
    return sum(v.numel() for k, v in state.items()
               if torch.is_tensor(v) and k != 'reward_bins' and not k.endswith(buffers))


def summarize_eval(role, cfg, file, root, count_parameters):
    result = json.loads(file.read_text())
    episodes = result.get('episodes', [])
    times = [ms for ep in episodes for ms in ep.get('planning_times_ms', [])]
    successes = sum(bool(ep['success']) for ep in episodes)
    policy_enabled = cfg['use_policy']['enable']
    policy_only = policy_enabled and cfg['use_policy'].get('policy_only', False)
    uses_world = not policy_only or cfg['world_model'].get('type') == 'dreamer'
    ids = result.get('checkpoint_ids', {})
    world = resolve_checkpoint(ids.get('world_model', {}).get('path'), root)
    policy = resolve_checkpoint(ids.get('policy', {}).get('path'), root)
    if policy is None and policy_enabled:
        local = file.parent / 'policy.pth'
        policy = local.resolve() if local.is_file() else None
    world_n = parameter_count(world) if count_parameters and uses_world else None
    policy_n = parameter_count(policy) if count_parameters and policy_enabled else None
    total = None
    if count_parameters and (not uses_world or world_n is not None) and (not policy_enabled or policy_n is not None):
        total = (world_n or 0) + (policy_n or 0)
    return {
        'role': role, 'experiment': result.get('experiment', cfg['experiment']['name']),
        'training_seed': result.get('training_seed', cfg.get('r_seed')),
        'evaluation_seed': result.get('evaluation_seed', cfg['sim'].get('seed')),
        'eval_index': int(file.stem.rsplit('_', 1)[1]),
        **{key: None if policy_only else cfg['planner'].get(config_key)
           for key, config_key in [('horizon', 'horizon'), ('candidates', 'num_samples'),
                                   ('elites', 'num_elites'), ('iterations', 'num_iterations')]},
        'episodes': len(episodes), 'successes': successes,
        'success_rate': successes / len(episodes) if episodes else None,
        'mean_return': average(ep['return'] for ep in episodes),
        'mean_planning_ms': mean(times) if times else result.get('planning_time_ms'),
        'timed_actions': len(times), 'world_parameters': world_n, 'policy_parameters': policy_n,
        'model_parameters': total,
        'world_checkpoint_sha256': ids.get('world_model', {}).get('sha256'),
        'policy_checkpoint_sha256': ids.get('policy', {}).get('sha256'),
        'evaluation_file': str(file),
    }, episodes


def plot_losses(role, cfg, rows, output):
    pairs = [(key.replace('_', ' '), 'world_model/epoch', 'world_model/' + key,
              'world_model/val_' + key) for key in LOSS_KEYS]
    pairs += [('Behavior-cloning loss', 'policy_epoch', 'train_loss', 'val_loss'),
              ('Action MSE', 'policy_epoch', 'policy/train_action_mse', 'policy/val_action_mse')]
    pairs = [p for p in pairs if any(p[2] in row or p[3] in row for row in rows)]
    if not pairs:
        return
    nrows = math.ceil(len(pairs) / 2)
    fig, axes = plt.subplots(nrows, 2, squeeze=False, figsize=(10, 3.1 * nrows), layout='constrained')
    for ax, (label, epoch, train, val) in zip(axes.flat, pairs):
        for key, name in ((train, 'Train'), (val, 'Validation')):
            data = [(r[epoch], r[key]) for r in rows
                    if epoch in r and isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
            if data:
                ax.plot(*zip(*data), label=name, marker='.' if name == 'Validation' else None)
        ax.set(title=label, xlabel='Epoch', ylabel='Loss')
        ax.legend()
        ax.grid(alpha=.25)
    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)
    fig.suptitle(f"{cfg['experiment']['name']} (seed {cfg.get('r_seed', '?')})")
    fig.savefig(output / f'{role}_losses.png', dpi=160)
    plt.close(fig)


def summarize_simple_validation(cfg, rows, run, root, output):
    import pyarrow.parquet as pq
    import torch
    from omegaconf import OmegaConf
    from simple_world_model import SimpleWorldModel

    metadata = json.loads((run / 'run_metadata.json').read_text())
    indices = metadata['validation_episode_indices']
    checkpoint = resolve_checkpoint(metadata['checkpoints']['world_model']['path'], root)
    dataset_name = Path(metadata['dataset']['repo_id'])
    dataset = dataset_name / 'train.parquet'
    if not dataset.is_file():
        dataset = root / dataset_name.name / 'train.parquet'
    if checkpoint is None or not dataset.is_file():
        raise FileNotFoundError('Simple validation requires the saved checkpoint and local training Parquet')

    table = pq.read_table(dataset, columns=['poses', 'action', 'rewards']).take(indices)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = SimpleWorldModel(action_dim=cfg['action_dim'],
                             hidden_dim=state['wm.0.weight'].shape[0],
                             cfg=OmegaConf.create({**cfg, 'device': 'cpu'}))
    model.load_state_dict(state)
    model.eval()
    errors = {key: [] for key in ('x_m', 'y_m', 'z_m', 'reward')}
    fig, axes = plt.subplots(4, 1, figsize=(9, 8), layout='constrained')
    with torch.inference_mode():
        for i, episode in enumerate(table.to_pylist()):
            pose, action, reward = (torch.tensor(episode[k], dtype=torch.float32)
                                    for k in ('poses', 'action', 'rewards'))
            next_pose, pred_reward = model.predict_next_pose(model.encode_pose(pose), action)
            targets = (*pose[1:, :3].T, reward)
            predictions = (*next_pose[:-1, :3].T, pred_reward.squeeze(-1))
            for ax, key, target, prediction in zip(axes, errors, targets, predictions):
                errors[key].append(prediction - target)
                if i == 0:
                    ax.plot(target, label='Recorded')
                    ax.plot(prediction, label='Predicted')
                    ax.set(ylabel=key)
                    ax.grid(alpha=.25)

    axes[0].legend()
    axes[-1].set(xlabel='Action timestep')
    fig.suptitle(f'{checkpoint.stem} | Held-out demo {indices[0]} | One-step predictions')
    fig.savefig(output / 'simple_validation_trajectory.png', dpi=160)
    plt.close(fig)

    metrics = []
    for key, chunks in errors.items():
        error = torch.cat(chunks)
        metrics.append({'target': key, 'count': error.numel(),
                        'mae': error.abs().mean().item(),
                        'rmse': error.square().mean().sqrt().item()})
    write_csv(output / 'simple_validation_errors.csv', metrics)
    lines = ['## Simple world model validation', '',
             f'One-step evaluation of `{checkpoint.name}` on {len(indices)} held-out demos. '
             'Each prediction starts from the recorded pose and action. '
             'Pose targets use the next recorded frame, and rewards use the current action.', '',
             '| Target | MAE | RMSE | Targets |', '|---|---:|---:|---:|']
    for metric in metrics:
        lines.append(f"| {metric['target']} | {metric['mae']:.4f} | "
                     f"{metric['rmse']:.4f} | {metric['count']} |")
    lines += ['', '### Loss trends', '']
    for loss in ('pose_loss', 'reward_loss'):
        for split, prefix in (('Training', ''), ('Validation', 'val_')):
            key = f'world_model/{prefix}{loss}'
            values = sorted((row['world_model/epoch'], row[key]) for row in rows
                            if key in row and math.isfinite(row[key]))
            if values:
                first, last = values[0], values[-1]
                best = min(values, key=lambda item: item[1])
                lines.append(f'- {split} {loss.replace("_", " ")} went from {first[1]:.4g} '
                             f'(epoch {first[0]}) to {last[1]:.4g} (epoch {last[0]}), '
                             f'with a minimum of {best[1]:.4g} at epoch {best[0]}.')
    (output / 'simple_validation.md').write_text('\n'.join(lines) + '\n')


def plot_sweep(rows, x, output):
    rows = sorted((r for r in rows if r.get(x) is not None), key=lambda r: r[x])
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    for ax, metric, label, scale in ((axes[0], 'success_rate', 'Success rate (%)', 100),
                                     (axes[1], 'mean_planning_ms', 'Planning time (ms/action)', 1)):
        points = [(r[x], r[metric] * scale) for r in rows if r.get(metric) is not None]
        if points:
            ax.plot(*zip(*points), marker='o')
        ax.set(xlabel=x.capitalize(), ylabel=label, xticks=sorted({r[x] for r in rows}))
        ax.grid(alpha=.25)
    fig.suptitle('\n'.join(f"{r['experiment']} (train {r['training_seed']}, eval {r['evaluation_seed']})" for r in rows),
                 fontsize=10)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def training_summary(role, cfg, rows, directory):
    metadata_file = directory / 'run_metadata.json'
    metadata = json.loads(metadata_file.read_text()) if metadata_file.is_file() else {}
    result = {'role': role, 'experiment': cfg['experiment']['name'], 'seed': cfg.get('r_seed'),
              'train_demo_episodes': len(metadata['train_episode_indices']) if 'train_episode_indices' in metadata else None,
              'val_demo_episodes': len(metadata['validation_episode_indices']) if 'validation_episode_indices' in metadata else None,
              'dataset': cfg['dataset'].get('to_name'), 'run_dir': str(directory)}
    for epoch, key, label in (('world_model/epoch', 'world_model/total_loss', 'train'),
                              ('world_model/epoch', 'world_model/val_total_loss', 'val'),
                              ('policy_epoch', 'train_loss', 'train'), ('policy_epoch', 'val_loss', 'val')):
        matches = [r for r in rows if epoch in r and key in r]
        if matches:
            result[f'{label}_epoch'], result[f'{label}_loss'] = matches[-1][epoch], matches[-1][key]
    elapsed = ((directory / 'training_logs.jsonl').stat().st_mtime -
               (directory / 'training_config.yaml').stat().st_mtime) / 60
    result['elapsed_minutes_estimate'] = elapsed if elapsed > 0 else None
    if metadata.get('policy_selection'):
        result['selected_policy_epoch'] = metadata['policy_selection']['epoch']
    return result


def compare_starts(name, base, guided):
    def key(ep):
        return ep['task_id'], ep['init_state_id'], ep['seed']
    left, right = ({key(ep): ep for ep in group} for group in (base, guided))
    return [{'comparison': name, 'task_id': k[0], 'init_state_id': k[1], 'seed': k[2],
             'base_success': left[k]['success'], 'guided_success': right[k]['success'],
             'guided_only_success': bool(right[k]['success'] and not left[k]['success']),
             'base_return': left[k]['return'], 'guided_return': right[k]['return'],
             'base_video': left[k].get('video_url'), 'guided_video': right[k].get('video_url')}
            for k in sorted(left.keys() & right.keys())]


def report_tables(latest, training):
    def fmt(value, scale=1, places=2):
        return f'{value * scale:.{places}f}' if value is not None else '—'

    lines = ['# HW2 results', '',
             'Latency is averaged over all timed actions. Training time is estimated from the saved configuration to the last metrics write. It includes intermediate evaluations and depends on preserved timestamps.',
             'Final losses refer to the last logged epoch for each split. The models optimize different objectives.',
             'Parameter totals include the frozen text encoder when present and the policy when used.', '']
    for heading, entries in (
        ('Part 2 — Policy-guided planning', [('Random CEM (100)', 'horizon10'),
                                             ('Policy-guided CEM (50)', 'simple_cem50'), ('Policy alone', 'simple_policy_only')]),
        ('Part 4 — Final methods', [('Simple + Random CEM', 'horizon10'),
                                    ('Simple + Policy-guided CEM', 'simple_cem100'),
                                    ('Dreamer + Random CEM', 'dreamer_train'), ('Dreamer + Policy-guided CEM', 'dreamer_cem')]),
    ):
        lines += [f'## {heading}', '',
                  '| Method (experiment) | Train / eval seed | Success | Mean ms/action | Parameters (M) |',
                  '|---|---|---:|---:|---:|']
        for label, role in entries:
            if role in latest:
                r = latest[role]
                lines.append(f"| {label} ({r['experiment']}) | {r['training_seed']} / {r['evaluation_seed']} | "
                             f"{r['successes']}/{r['episodes']} | {fmt(r['mean_planning_ms'])} | "
                             f"{fmt(r['model_parameters'], 1e-6, 3)} |")
        lines.append('')
    lines += ['## Part 3 — World-model training', '',
              '| Model (experiment) | Train / eval seed | Elapsed min (est.) | Final train loss | Last validation loss | Success |',
              '|---|---|---:|---:|---:|---:|']
    for label, role in [('SimpleWorldModel', 'simple_train'), ('DreamerV3', 'dreamer_train')]:
        if role in training:
            t, r = training[role], latest.get(role, {})
            lines.append(f"| {label} ({t['experiment']}) | {t['seed']} / {r.get('evaluation_seed', '—')} | "
                         f"{fmt(t['elapsed_minutes_estimate'])} | {fmt(t.get('train_loss'))} | {fmt(t.get('val_loss'))} | "
                         f"{r.get('successes', '—')}/{r.get('episodes', '—')} |")
    lines += ['', 'These tables preserve the budgets and starts in the saved runs. Check comparison_evaluations.csv and episodes.csv before treating rows as matched comparisons.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--run', action='append', default=[], metavar='ROLE=PATH',
                        help='Use a specific saved run for a role, or add an extra role.')
    parser.add_argument('--list-roles', action='store_true')
    parser.add_argument('--skip-parameters', action='store_true')
    args = parser.parse_args()
    if args.list_roles:
        for role, name in RUNS.items():
            print(f'{role}: {name}')
        return
    locations = {role: args.data_dir / name for role, name in RUNS.items()}
    for value in args.run:
        role, separator, path = value.partition('=')
        if not separator or not role or not path or '/' in role:
            parser.error('--run expects ROLE=PATH')
        locations[role] = Path(path)
        if choose_run(Path(path)) is None:
            parser.error(f'No saved run in {path}')
    runs = {role: path for role, location in locations.items() if (path := choose_run(location))}
    if not runs:
        parser.error('No saved training_config.yaml files found.')
    output = args.output_dir or args.data_dir / 'report_results' / datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output.mkdir(parents=True, exist_ok=False)

    evaluations, episode_rows, training, latest, last_episodes = [], [], {}, {}, {}
    for role, path in runs.items():
        print(f'{role}: {path}', flush=True)
        cfg = yaml.safe_load((path / 'training_config.yaml').read_text())
        rows = load_metrics(path / 'training_logs.jsonl')
        if rows:
            training[role] = training_summary(role, cfg, rows, path)
            plot_losses(role, cfg, rows, output)
            if role == 'simple_train':
                summarize_simple_validation(cfg, rows, path, args.data_dir, output)
        files = sorted(path.glob('evaluation_results_*.json'), key=lambda f: int(f.stem.rsplit('_', 1)[1]))
        for file in files:
            is_latest = file == files[-1]
            result, episodes = summarize_eval(role, cfg, file, args.data_dir, is_latest and not args.skip_parameters)
            evaluations.append(result)
            for ep in episodes:
                episode_rows.append({**{k: result[k] for k in ('role','experiment','eval_index','training_seed','evaluation_seed')},
                                     **{k: ep.get(k) for k in ('task_id','init_state_id','seed','success','return','length','video_url')},
                                     'mean_planning_ms': average(ep.get('planning_times_ms', []))})
            if is_latest:
                latest[role], last_episodes[role] = result, episodes

    write_csv(output / 'training_summary.csv', list(training.values()))
    write_csv(output / 'all_evaluations.csv', evaluations)
    write_csv(output / 'comparison_evaluations.csv', list(latest.values()))
    write_csv(output / 'episodes.csv', episode_rows)
    for axis, roles in [('horizon', ('horizon5','horizon10','horizon15')),
                        ('candidates', ('samples50','horizon10','samples200'))]:
        plot_sweep([latest[r] for r in roles if r in latest], axis, output / f'part1_{axis}_sweep.png')
    pairs = [('Simple policy alone vs CEM', 'simple_policy_only', 'simple_cem50'),
             ('Dreamer policy alone vs CEM', 'dreamer_policy_train', 'dreamer_cem')]
    write_csv(output / 'matched_policy_cases.csv',
              [r for name, a, b in pairs if a in last_episodes and b in last_episodes
               for r in compare_starts(name, last_episodes[a], last_episodes[b])])
    if 'dreamer_train' in runs:
        dreamer = runs['dreamer_train']
        frames = sorted((dreamer / 'reconstructions').glob('epoch_*.png'))
        if frames:
            for frame in {frames[0], frames[len(frames)//2], frames[-1]}:
                shutil.copyfile(frame, output / f'dreamer_reconstruction_{frame.name}')
        for name in ('reward_error_summary.csv', 'reward_error_by_step.csv', 'cem_ablation.csv'):
            files = sorted(dreamer.glob(f'planning_evals/*/{name}'))
            if files:
                shutil.copyfile(files[-1], output / name)
    (output / 'results.md').write_text(report_tables(latest, training))
    (output / 'selected_runs.json').write_text(json.dumps({k: str(v) for k, v in runs.items()}, indent=2))
    print(f'Results saved to {output}')


if __name__ == '__main__':
    main()
