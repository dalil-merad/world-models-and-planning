"""Replay a Task 1 expert prefix before handing control to a saved Dreamer policy."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

import dill
import h5py
import imageio.v2 as imageio
import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamerV3 import DreamerV3
from planning import PolicyPlanner
from utils.relabel_libero_rewards import original_actions, SETTLING_ACTION, SETTLING_STEPS

DATA_DIR = Path(__file__).resolve().parents[2] / 'data' / 'hw2'


def load_policy(run_dir, world_checkpoint, device):
    cfg = OmegaConf.load(run_dir / 'training_config.yaml')
    cfg.device = device
    cfg.use_policy.policy_only = True
    # Older training configs predate the [0, 1] image range setting.
    if 'legacy_image_range' not in cfg.world_model:
        cfg.world_model.legacy_image_range = True
    image_shape = list(cfg.image_shape)
    model = DreamerV3(obs_shape=(image_shape[2], *image_shape[:2]),
                     action_dim=cfg.action_dim, cfg=cfg).to(device)
    model.load_state_dict(torch.load(world_checkpoint, map_location='cpu',
                                     pickle_module=dill, weights_only=False))
    features = model.deter_dim + model.stoch_dim * model.discrete_dim + getattr(model, 'goal_dim', 0)
    output_dim = cfg.action_dim if getattr(cfg.use_policy, 'binary_gripper', False) else 2 * cfg.action_dim
    policy = nn.Sequential(nn.Linear(features, 256), nn.ReLU(), nn.Linear(256, 256),
                           nn.ReLU(), nn.Linear(256, output_dim)).to(device)
    policy.load_state_dict(torch.load(run_dir / 'policy.pth', map_location='cpu', weights_only=True))
    return PolicyPlanner(model, policy, cfg.action_dim, cfg).eval()


@torch.no_grad()
def replay(planner, env, init_state, actions, goal, expert_steps, seed):
    from sim_eval import DictWrapper

    cfg = planner.cfg
    torch.manual_seed(seed)
    np.random.seed(seed)
    env.seed(seed)
    wrapper = DictWrapper(env, obs_key='agentview_image')
    obs, _ = wrapper.reset(options={'init_state': init_state})
    for _ in range(SETTLING_STEPS):
        obs, _, _, _, _ = wrapper.step(SETTLING_ACTION)
    planner.reset()
    previous = torch.zeros(1, 1, cfg.action_dim, device=cfg.device)
    bowl = env.env.object_states_dict['akita_black_bowl_1']
    start_height = float(bowl.get_geom_state()['pos'][2])
    frames, records = [], []
    success = False
    for step in range(cfg.sim.episode_length):
        if step == expert_steps:
            print(f'Takeover after {step} expert actions', flush=True)
        expert_control = step < expert_steps
        frame = torch.as_tensor(planner.preprocess_state(obs), device=cfg.device)[None, None]
        if expert_control:
            # Update the RSSM once using this frame and the action that really ran.
            planner._observe_dreamer(frame, previous, goal)
            action = actions[step].astype(np.float32)
        else:
            output = planner.forward(observations=frame, prev_actions=previous, text_goal=goal)
            action = planner.decode_action(output['actions'][0]).cpu().numpy()
        frames.append(np.ascontiguousarray(obs))
        obs, reward, done, truncated, _ = wrapper.step(action)
        previous = planner.encode_action(torch.as_tensor(action, device=cfg.device))[None, None]
        success = bool(env.check_success())
        records.append({
            'step': step + 1,
            'controller': 'expert' if expert_control else 'policy',
            'action': action.tolist(),
            'reward': float(reward),
            'bowl_height_change_m': float(bowl.get_geom_state()['pos'][2]) - start_height,
            'success': success,
        })
        if success or done or truncated:
            break
    return frames, {
        'success': success,
        'expert_steps_requested': expert_steps,
        'policy_steps_executed': sum(row['controller'] == 'policy' for row in records),
        'bowl_lift_at_takeover_m': records[expert_steps - 1]['bowl_height_change_m']
        if 0 < expert_steps < len(records) else None,
        'steps': records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-run', type=Path, required=True, help='Directory with policy.pth and training_config.yaml.')
    parser.add_argument('--world-checkpoint', type=Path, required=True, help='Matching frozen Dreamer miniGRP.pth.')
    parser.add_argument('--demo-key', default='demo_0')
    parser.add_argument('--after', type=int, nargs='+', default=[55, 80],
                        help='Number of expert actions to execute before takeover. Use 0 for full policy control.')
    parser.add_argument('--output-dir', type=Path, default=DATA_DIR / 'visualizations' / 'policy_takeover')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import DenseRewardEnv

    task = benchmark.get_benchmark_dict()['libero_spatial']().get_task(1)
    raw = DATA_DIR / 'raw_libero' / 'libero_spatial' / f'{task.name}_demo.hdf5'
    with h5py.File(raw, 'r') as handle:
        demo = handle['data'][args.demo_key]
        init_state = demo['states'][0]
        actions = original_actions(demo['actions'][()])
    planner = load_policy(args.policy_run, args.world_checkpoint, args.device)
    if any(n < 0 or n > len(actions) or n >= planner.cfg.sim.episode_length for n in args.after):
        parser.error('--after must fall within the expert action sequence and allow at least one policy step.')

    with torch.no_grad():
        wm = planner.wm
        goal = (wm.encode_text_goal(task.language, wm.tokenizer, wm.text_model)
                if planner.cfg.world_model.use_text_goal else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    with closing(DenseRewardEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)) as env:
        for n in args.after:
            frames, result = replay(planner, env, init_state, actions, goal, n, seed=0)
            stem = args.output_dir / f'{args.demo_key}-expert-{n}'
            imageio.mimsave(stem.with_suffix('.mp4'), frames, fps=20)
            stem.with_suffix('.json').write_text(json.dumps(result, indent=2))
            summary = {key: value for key, value in result.items() if key != 'steps'}
            print(json.dumps(summary), stem.with_suffix('.mp4'), flush=True)


if __name__ == '__main__':
    main()
