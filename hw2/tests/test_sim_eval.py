"""Evaluation lifecycle checks with real observation stacking and a fake simulator."""

import ast
from contextlib import redirect_stdout
import io
import json
import random
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import torch


class EvaluationTests(unittest.TestCase):
    def test_initial_states_episode_count_success_timing_and_cleanup(self):
        environments = []

        class Environment(gym.Env):
            def __init__(self, bddl_file_name, **kwargs):
                self.task_id = int(Path(bddl_file_name).stem.split('_')[-1])
                self.initial_states = []
                self.actions = []
                self.reset_count = 0
                self.closed = False
                environments.append(self)

            def observation(self):
                return {
                    'agentview_image': np.full((256, 256, 3), self.steps, dtype=np.uint8),
                    'robot0_eef_pos': np.array([float(self.state), 0., 0.]),
                    'robot0_eef_quat': np.array([0., 0., 0., 1.]),
                    'robot0_gripper_qpos': np.array([self.gripper]),
                }

            def seed(self, seed):
                pass

            def reset(self):
                self.reset_count += 1
                self.state = -1
                self.steps = 0
                self.gripper = 0.02
                return self.observation()

            def set_init_state(self, state):
                self.state = int(state[0])
                self.initial_states.append(self.state)
                return self.observation()

            def step(self, action):
                assert self.state in (10, 20), 'Selected initial state was overwritten'
                self.steps += 1
                self.actions.append(np.asarray(action))
                if action[-1] == -1:
                    self.gripper = 0.03879
                return self.observation(), 1., False, {}

            def check_success(self):
                return self.task_id == 0

            def close(self):
                self.closed = True

        suite = NS(
            get_task=lambda i: NS(name=f'task_{i}', language=f'task {i}',
                                  problem_folder='', bddl_file=f'task_{i}.bddl'),
            get_task_init_states=lambda i: [np.array([10]), np.array([20]), np.array([30])],
        )
        benchmark = NS(get_benchmark_dict=lambda: {'test': lambda: suite})
        imports = {
            'libero': NS(), 'libero.libero': NS(benchmark=benchmark),
            'libero.libero.envs': NS(OffScreenRenderEnv=Environment, DenseRewardEnv=Environment),
            'libero.libero.utils': NS(get_libero_path=lambda key: '/tasks'),
        }
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'sim_eval.py').read_text())
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in {'DictWrapper', 'eval_libero', 'pose_from_observation', 'preserve_rng'}]
        namespace = dict(
            gym=gym, np=np, torch=torch, perf_counter=perf_counter,
            random=random, contextmanager=contextmanager,
            quat2axisangle=lambda q: np.zeros(3),
            get_blocked_mask=lambda *a, **kw: None,
            get_text_tokens=lambda *a, **kw: np.zeros((1, 16)),
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<evaluation>', 'exec'), namespace)
        observed_states = []
        observed_gripper = []

        def forward(**kwargs):
            self.assertFalse(torch.is_grad_enabled())
            observed_states.append(float(kwargs['pose'][0, 0]))
            observed_gripper.append(float(kwargs['pose'][0, 6]))
            return {'actions': torch.zeros(1, 7), 'planning_metrics': [{
                'num_samples': 4, 'num_iterations': 2, 'candidates_evaluated': 9,
                'initial_predicted_return': 0., 'final_predicted_return': 1., 'clipping_fraction': 0.1,
            }]}

        planner = NS(
            reset=Mock(), forward=forward, encode_pose=lambda p: p,
            encode_action=lambda a: a, decode_action=lambda a: a,
            preprocess_state=lambda obs: np.zeros((3, 64, 64)),
            preprocess_goal_image=lambda obs: np.zeros((3, 64, 64)),
        )
        cfg = NS(testing=True, action_dim=7, r_seed=7, experiment=NS(name='test'),
                 policy=NS(obs_stacking=1, action_stacking=1),
                 sim=NS(seed=0, task_set='test', eval_tasks=[0, 0, 1], eval_episodes=2, episode_length=2))
        simulator_imports = patch.dict(sys.modules, imports)
        simulator_imports.start()
        self.addCleanup(simulator_imports.stop)
        rng_before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        with tempfile.TemporaryDirectory() as directory, \
                patch('imageio.mimsave') as save_video, patch('cv2.resize') as resize, \
                redirect_stdout(io.StringIO()):
            result = namespace['eval_libero'](
                planner, 'cpu', cfg, iter_=7, log_dir=directory, collect_observations=False,
            )
            saved = json.loads((Path(directory) / 'evaluation_results_7.json').read_text())

        self.assertEqual(len(result['traj']), 6)
        self.assertEqual(planner.reset.call_count, 6)
        self.assertEqual([e.initial_states for e in environments], [[10, 20]] * 3)
        self.assertEqual([e.reset_count for e in environments], [2, 2, 2])
        self.assertTrue(all(e.closed for e in environments))
        self.assertEqual(observed_states, [10, 20, 10, 20, 10, 10, 20, 20])
        self.assertAlmostEqual(result['success_rate'], 4 / 6)
        self.assertEqual([len(t['actions']) for t in result['traj']], [1, 1, 1, 1, 2, 2])
        self.assertTrue(all(t['observations'] is None for t in result['traj']))
        self.assertTrue(all(t['infos'] is None for t in result['traj']))
        resize.assert_not_called()
        self.assertGreater(result['planning_time_ms'], 0)
        self.assertEqual(saved['success_rate'], result['success_rate'])
        self.assertEqual(len(saved['episodes']), 6)
        self.assertEqual(len({call.args[0] for call in save_video.call_args_list}), 6)
        for call, trajectory in zip(save_video.call_args_list, result['traj']):
            frames = call.args[1]
            self.assertEqual(len(frames), len(trajectory['actions']) + 1)
            self.assertTrue(np.all(frames[0] == 0))
            self.assertTrue(np.all(frames[-1] == len(trajectory['actions'])))
        self.assertEqual([episode['seed'] for episode in saved['episodes']], [0, 1, 0, 1, 10000, 10001])
        self.assertEqual(result['planning_metrics']['candidates_evaluated'], 9)
        self.assertEqual(random.getstate(), rng_before[0])
        np.testing.assert_equal(np.random.get_state(), rng_before[1])
        torch.testing.assert_close(torch.get_rng_state(), rng_before[2])

        cfg.testing = False
        cfg.sim.warmup_steps = 10
        wandb = Mock()
        with tempfile.TemporaryDirectory() as directory, \
                patch('imageio.mimsave') as save_video, redirect_stdout(io.StringIO()):
            without_videos = namespace['eval_libero'](
                planner, 'cpu', cfg, iter_=8, log_dir=directory, wandb=wandb,
                collect_observations=True, collect_infos=False, save_videos=False,
            )
            saved_without_videos = json.loads((Path(directory) / 'evaluation_results_8.json').read_text())

        save_video.assert_not_called()
        wandb.Video.assert_not_called()
        wandb.log.assert_called_once()
        self.assertIsNone(without_videos['video_url'])
        self.assertEqual(without_videos['success_rate'], result['success_rate'])
        self.assertEqual([t['rewards'] for t in without_videos['traj']], [t['rewards'] for t in result['traj']])
        for trajectory in without_videos['traj']:
            self.assertIsNone(trajectory['infos'])
            frames = np.asarray(trajectory['observations'])
            self.assertEqual(frames.shape, (len(trajectory['actions']), 64, 64, 3))
            self.assertEqual(frames.dtype, np.uint8)
        self.assertEqual(saved_without_videos['warmup_steps'], 10)
        np.testing.assert_allclose(observed_gripper, [0.02] * 8 + [0.03879] * 8)
        for env in environments[3:]:
            warmup_actions = [a for a in env.actions if a[-1] < 0]
            np.testing.assert_array_equal(warmup_actions, [[0, 0, 0, 0, 0, 0, -1]] * 20)
        self.assertTrue(all(episode['video_url'] is None for episode in saved_without_videos['episodes']))

        cfg.sim.warmup_steps = 0
        wandb.reset_mock()
        with tempfile.TemporaryDirectory() as directory, \
                patch('imageio.mimsave'), redirect_stdout(io.StringIO()):
            uploaded = namespace['eval_libero'](
                planner, 'cpu', cfg, iter_=9, log_dir=directory, wandb=wandb,
                collect_observations=False,
            )
        self.assertEqual(wandb.Video.call_count, 6)
        wandb.log.assert_called_once()
        metrics = wandb.log.call_args.args[0]
        video_keys = [key for key in metrics if key.endswith('/video')]
        self.assertEqual(len(video_keys), 6)
        for index, (call, trajectory) in enumerate(zip(wandb.Video.call_args_list, uploaded['traj'])):
            key = (f'eval/task_{trajectory["task_id"]}/run_{index // 2}'
                   f'/init_{trajectory["init_state_id"]}')
            self.assertEqual(call.args[0], trajectory['video_url'])
            self.assertEqual(call.kwargs['format'], 'mp4')
            self.assertIn(f'success={trajectory["success"]}', call.kwargs['caption'])
            self.assertEqual(metrics[f'{key}/success'], trajectory['success'])
            self.assertEqual(metrics[f'{key}/length'], len(trajectory['actions']))
            self.assertEqual(trajectory['task_name'], f'task_{trajectory["task_id"]}')


if __name__ == '__main__':
    unittest.main()
