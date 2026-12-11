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
