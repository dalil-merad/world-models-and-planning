"""Epoch accumulation and logging checks without LIBERO or a W&B connection."""

import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import math
import os
import pickle
import random
import signal
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch, mock_open

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

HW2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW2))
from planning import CEMPlanner, PolicyPlanner
from simple_world_model import SimpleWorldModel


def config():
    return NS(
        device='cpu', r_seed=7, batch_size=3, learning_rate=0.004, testing=False,
        eval_interval=1, eval_vid_iters=1, use_random_data=False,
        experiment=NS(project='test', name='test'),
        sim=NS(video_interval='milestones'),
        use_policy=NS(enable=True, train_policy=True, policy_only=False, num_epochs=2, learning_rate=0.006,
                      checkpoints=NS(enable=False)),
        world_model=NS(type='simple', train_model=True, num_epochs=2, checkpoints=NS(enable=False)),
        dataset=NS(val_split=0.2, split_seed=42, load_dataset=False, data_dir='/test',
                   action_mean=[0.2]*7, action_std=[0.5]*7,
                   pose_mean=[0.1]*7, pose_std=[0.2]*7),
        planner=NS(horizon=2, num_iterations=2, num_samples=4, num_elites=2, initialize_prev=False),
        policy=NS(action_stacking=1),
    )

def batch(lengths):
    mask = torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
    poses = torch.randn(*mask.shape, 7) * 0.1
    actions = torch.randn_like(poses) * 0.1
    return (torch.zeros(*mask.shape, 1), actions, torch.zeros_like(mask, dtype=torch.float),
            torch.zeros_like(mask, dtype=torch.float), poses, mask)


class EpochTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_accumulation_matches_one_combined_batch(self):
        cfg = config()
        policy = torch.nn.Linear(7, 14)
        planner = PolicyPlanner(torch.nn.Identity(), deepcopy(policy), 7, cfg)
        planner.optimizer = torch.optim.SGD(planner.policy.parameters(), lr=0.1)
        planner.scheduler = torch.optim.lr_scheduler.LinearLR(
            planner.optimizer, start_factor=1.0, end_factor=0.1, total_iters=2)
        reference_optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        batches = [batch([2, 1]), batch([5])]
        before = deepcopy(planner.policy.state_dict())
        first = batches[0]
        loss = planner.update(first[4], first[1], first[5], step_optimizer=False)
        self.assertFalse(loss.requires_grad)
        self.assertEqual(planner.iter, 0)
        self.assertEqual(planner.scheduler.last_epoch, 0)
        for name, value in planner.policy.state_dict().items():
            torch.testing.assert_close(value, before[name])
        last = batches[1]
        planner.update(last[4], last[1], last[5], step_optimizer=True)

        states = torch.cat([b[4][b[5]] for b in batches])
        actions = torch.cat([b[1][b[5]] for b in batches])
        mean, log_std = policy(states).chunk(2, dim=-1)
        variance = (2 * log_std).exp() + 0.02**2
        torch.nn.functional.gaussian_nll_loss(mean, actions, variance).backward()
        reference_optimizer.step()
        for actual, expected in zip(planner.policy.parameters(), policy.parameters()):
            torch.testing.assert_close(actual, expected)
            self.assertIsNone(actual.grad)
        self.assertEqual(planner.iter, 1)
        self.assertEqual(planner.scheduler.last_epoch, 1)
        self.assertEqual(planner._accumulated_transitions, 0)

    def test_planning_diagnostics_and_repeatable_sampling(self):
        cfg = config()
        model = SimpleWorldModel(hidden_dim=8, cfg=cfg)
        for planner in (CEMPlanner(model, 7, cfg),
                        PolicyPlanner(model, torch.nn.Linear(7, 14), 7, cfg)):
            torch.manual_seed(12)
            first = planner.forward(pose=torch.zeros(2, 7))
            torch.manual_seed(12)
            second = planner.forward(pose=torch.zeros(2, 7))
            torch.testing.assert_close(first['actions'], second['actions'])
            self.assertEqual(len(first['planning_metrics']), 2)
            for metrics in first['planning_metrics']:
                self.assertEqual(metrics['candidates_evaluated'], 9)
                self.assertTrue(0 <= metrics['clipping_fraction'] <= 1)
                self.assertTrue(np.isfinite(metrics['initial_predicted_return']))
                self.assertTrue(np.isfinite(metrics['final_predicted_return']))

    def test_policy_only_clips_actions_without_planning_or_world_model(self):
        cfg = config()
        cfg.use_policy.policy_only = True
        world_model = SimpleWorldModel(hidden_dim=8, cfg=cfg)
        policy = torch.nn.Linear(7, 14)
        with torch.no_grad():
            policy.weight.zero_()
            policy.bias.fill_(5.)
        planner = PolicyPlanner(world_model, policy, 7, cfg)
        with patch.object(planner, 'plan', side_effect=AssertionError('CEM must not run')), \
                patch.object(world_model, 'forward', side_effect=AssertionError('World model must not run')):
            for full_sequence in (False, True):
                output = planner.forward(pose=torch.zeros(2, 7), return_full_sequence=full_sequence)
                shape = (2, 1, 7) if full_sequence else (2, 7)
                self.assertEqual(tuple(output['actions'].shape), shape)
                self.assertFalse(output['actions'].requires_grad)
                torch.testing.assert_close(planner.decode_action(output['actions']), torch.ones(shape))
                self.assertIsNone(output['predicted_reward'])
                self.assertEqual(output['planning_metrics'], [])

    def test_pose_and_reward_metrics_use_separate_valid_counts(self):
        tree = ast.parse((HW2 / 'dreamer_model_trainer.py').read_text())
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in {'ModelTrainingWrapper', 'record_metrics'}]
        namespace = {'torch': torch}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<losses>', 'exec'), namespace)
        model = SimpleWorldModel(hidden_dim=8, cfg=config())
        wrapper = namespace['ModelTrainingWrapper'](model, 'simple', 'cpu')
        inputs = batch([2, 4])
        poses, mask = inputs[4], inputs[5]
        rewards = inputs[2]
        rewards[0, 1], rewards[1, 3] = 2., 4.
        output = (torch.zeros_like(poses), torch.zeros(*mask.shape, 1))
        losses = wrapper.compute_loss(output, inputs[0], rewards, inputs[3], poses, inputs[1], mask)
        self.assertEqual(wrapper.loss_counts['pose_loss'], 4)
        self.assertEqual(wrapper.loss_counts['reward_loss'], 6)
        self.assertAlmostEqual(losses['reward_loss'].item(), 20 / 6, places=6)
        sums, counts = {}, {}
        namespace['record_metrics'](sums, counts, losses, wrapper.loss_counts)
        self.assertEqual(counts['pose_loss'], 4)
        self.assertEqual(counts['reward_loss'], 6)

    def test_collate_preserves_images_only_when_present(self):
        tree = ast.parse((HW2 / 'dreamer_model_trainer.py').read_text())
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == 'collate_fn']
        namespace = {'torch': torch, 'pad_sequence': pad_sequence}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<collation>', 'exec'), namespace)
        episodes = [tuple(tensor[0] for tensor in batch([length])[:5]) for length in (2, 4)]
        with_images = namespace['collate_fn'](episodes)
        without_images = namespace['collate_fn']([(None, *episode[1:]) for episode in episodes])
        self.assertEqual(with_images[0].shape, (2, 4, 1))
        self.assertIsNone(without_images[0])
        for actual, expected in zip(without_images[1:], with_images[1:]):
            torch.testing.assert_close(actual, expected)

    def test_rgb_cache_preserves_dataset_order_pixels_and_padding(self):
        import datasets
        import pyarrow as pa

        tree = ast.parse((HW2 / 'dreamer_model_trainer.py').read_text())
        nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in {'LIBERODatasetLeRobot', 'collate_fn'}]
        namespace = dict(datasets=datasets, torch=torch, pa=pa, np=np, pad_sequence=pad_sequence)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<RGB cache>', 'exec'), namespace)
        load = namespace['LIBERODatasetLeRobot']
        collate = namespace['collate_fn']
        cfg = NS(dataset=NS(buffer_size=2))
        shape = (2, 3, 3)

        for pixel_dtype, rgb_feature in (
            (torch.uint8, datasets.Sequence(datasets.Array3D(shape=shape, dtype='uint8'))),
            (torch.float32, datasets.Sequence(datasets.Sequence(datasets.Sequence(
                datasets.Sequence(datasets.Value('float32')))))),
        ):
            with self.subTest(pixel_dtype=pixel_dtype):
                frames = [torch.full((steps, *shape), value, dtype=pixel_dtype)
                          for steps, value in ((1, 7), (2, 30), (3, 90))]
                if pixel_dtype == torch.float32:
                    frames = [episode + 0.5 for episode in frames]
                rows = datasets.Dataset.from_dict({
                    'img': [episode.tolist() for episode in frames],
                    'action': [[[0.0] * 7] * len(episode) for episode in frames],
                    'text_goal': ['one', 'two', 'three'],
                }).cast_column('img', rgb_feature).select([2, 0])
                with patch.object(datasets, 'load_dataset', return_value=rows) as read:
                    cached = load('test', cfg=cfg)
                    poses_only = load('test', cfg=cfg, include_images=False)
                read.assert_called_with('test', split='train[:2]', keep_in_memory=False)
                self.assertEqual(cached.dataset_fingerprint, rows._fingerprint)
                self.assertNotIn('img', cached._dataset.column_names)
                self.assertNotIn('img', poses_only._dataset.column_names)
                self.assertIsNone(poses_only[0][0])
                first_episode = cached[0][0]
                self.assertTrue(first_episode.is_contiguous())
                self.assertIs(first_episode, cached[0][0])
                rgb, *_, mask, goals = collate([cached[0], cached[1]])
                self.assertEqual(goals, ['three', 'one'])
                self.assertEqual(mask.sum(dim=1).tolist(), [3, 1])
                torch.testing.assert_close(rgb[0], frames[2])
                torch.testing.assert_close(rgb[1, :1], frames[0])
                torch.testing.assert_close(rgb[1, 1:], torch.zeros_like(rgb[1, 1:]))

    def test_replay_preserves_byte_images_and_legacy_float_pixels(self):
        tree = ast.parse((HW2 / 'dreamer_model_trainer.py').read_text())
        nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in {'CircularBufferDataset', 'collate_fn'}]
        images, *demo_labels = (tensor[0].numpy() for tensor in batch([2])[:5])
        legacy_images = images + 0.5
        byte_images = np.full(images.shape, 17, dtype=np.uint8)

        def read_demo(demo_images, *, include_images):
            return [(demo_images if include_images else None, *demo_labels)]

        hdf5_reader = Mock(side_effect=lambda *a, include_images, **kw: read_demo(
            legacy_images, include_images=include_images))
        hf_reader = Mock(side_effect=lambda *a, include_images, **kw: read_demo(
            byte_images, include_images=include_images))
        namespace = {'torch': torch, 'np': np, 'pad_sequence': pad_sequence,
                     'transforms': NS(ToTensor=lambda: None),
                     'LIBERODataset': hdf5_reader, 'LIBERODatasetLeRobot': hf_reader}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<rollout rewards>', 'exec'), namespace)
        cfg = config()
        cfg.dataset.buffer_size = 2
        cfg.dataset.to_name = 'test'
        actions, _, dones, poses = demo_labels
        for load_dataset, reader, demo_images in ((False, hdf5_reader, legacy_images),
                                                  (True, hf_reader, byte_images)):
            for include_images in (False, True):
                with self.subTest(load_dataset=load_dataset, include_images=include_images):
                    cfg.dataset.load_dataset = load_dataset
                    buffer = namespace['CircularBufferDataset'](cfg=cfg, include_images=include_images)
                    self.assertEqual(reader.call_args.kwargs['include_images'], include_images)
                    buffer.add_trajectory(
                        byte_images if include_images else None, actions,
                        np.array([0.5, 0.75], dtype=np.float64), dones, poses,
                    )

                    batch_images, _, rewards, *_ = namespace['collate_fn']([buffer[1], buffer[0]])
                    if include_images:
                        torch.testing.assert_close(buffer[0][0], torch.from_numpy(demo_images))
                        torch.testing.assert_close(buffer[1][0], torch.from_numpy(byte_images))
                        expected = torch.from_numpy(np.stack([byte_images, demo_images]))
                        torch.testing.assert_close(batch_images, expected)
                        reversed_images = namespace['collate_fn']([buffer[0], buffer[1]])[0]
                        torch.testing.assert_close(reversed_images, expected.flip((0,)))
                    else:
                        self.assertIsNone(batch_images)
                    torch.testing.assert_close(rewards, torch.tensor([[0.5, 0.75], [0., 0.]]))
                    predicted_rewards = torch.zeros_like(rewards, requires_grad=True)
                    torch.nn.functional.mse_loss(predicted_rewards, rewards).backward()

    def test_trainer_logs_weighted_epoch_losses_and_steps_before_evaluation(self):
        # Load the actual entry point and wrapper while skipping module-level
        # simulator/dataset imports and the Hydra CLI decorator.
        tree = ast.parse((HW2 / 'dreamer_model_trainer.py').read_text())
        nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in {'ModelTrainingWrapper', 'TrainingCheckpoint', 'my_main', 'seed_worker', 'record_metrics', 'log_metrics'}]
        for node in nodes:
            node.decorator_list = []
        train_batches = [(None, *batch(lengths)[1:]) for lengths in ([2, 3], [5])]
        val_batches = [(None, *batch(lengths)[1:]) for lengths in ([2], [4, 3])]
        train_records, val_records, wm_records, planners = [], [], [], []
        policy_val_losses = (0.25, -0.25, -math.inf, 0.0)
        evaluated_policies = {}

        class RecordingPlanner(PolicyPlanner):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                planners.append(self)

            def update(self, states, actions, mask, step_optimizer=True):
                result = super().update(states, actions, mask, step_optimizer=step_optimizer)
                train_records.append((result.item(), int(mask.sum()), step_optimizer))
                return result

            def evaluate_policy(self, states, actions):
                result = super().evaluate_policy(states, actions)
                result = result.new_tensor(policy_val_losses[self.iter - 1])
                evaluated_policies[self.iter] = deepcopy(self.policy.state_dict())
                val_records.append((result.item(), len(states)))
                return result

        cfg = config()
        cfg.use_policy.num_epochs = len(policy_val_losses)
        cfg.world_model.num_epochs = 6
        cfg.eval_vid_iters = 4
        normalization = deepcopy(vars(cfg.dataset))
        model = SimpleWorldModel(hidden_dim=8, cfg=cfg)
        model.encode_action = Mock(wraps=model.encode_action)
        model.encode_pose = Mock(wraps=model.encode_pose)
        episodes = []
        for length in range(2, 7):
            episode = batch([length])
            episodes.append(tuple(tensor[0] for tensor in episode[:5]))
        original_loss = model.compute_loss

        def record_loss(pred_pose, target_pose, pred_reward, target_reward):
            result = original_loss(pred_pose, target_pose, pred_reward, target_reward)
            if model.training:
                wm_records.append((result['total_loss'].detach().item(), len(target_pose)))
            return result

        model.compute_loss = record_loss
        logger = Mock()
        snapshots = [deepcopy(model.state_dict())]
        video_schedule = []

        def evaluate(planner, *args, **kwargs):
            video_schedule.append((kwargs['iter_'], kwargs['save_videos']))
            current = model.state_dict()
            self.assertTrue(any(not torch.equal(current[k], snapshots[-1][k]) for k in current))
            snapshots.append(deepcopy(current))
            self.assertFalse(model.training)
            for name, value in planner.policy.state_dict().items():
                torch.testing.assert_close(value, evaluated_policies[2][name])
            return {}

        namespace = dict(
            torch=torch, DictConfig=object, np=np, random=random, json=json, os=os, math=math,
            signal=signal, Path=Path,
            checkpoint_id=lambda path: {'path': path, 'sha256': 'test'},
            OmegaConf=NS(to_container=lambda cfg, **kw: {}, save=Mock()),
            create_model=lambda *args, **kwargs: model,
            PolicyPlanner=RecordingPlanner,
            LIBERODataset=Mock(return_value=episodes),
            transforms=NS(ToTensor=lambda: None),
            random_split=torch.utils.data.random_split,
            DataLoader=Mock(side_effect=[train_batches, val_batches]),
            collate_fn=None, eval_libero=evaluate, dill=pickle,
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(HW2 / 'dreamer_model_trainer.py'), 'exec'), namespace)
        run_directory = TemporaryDirectory()
        self.addCleanup(run_directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(run_directory.name)
        with patch.dict(sys.modules, {'wandb': logger}), patch.object(torch.cuda, 'is_available', return_value=False), \
                redirect_stdout(io.StringIO()):
            namespace['my_main'](cfg)

        namespace['LIBERODataset'].assert_called_once_with('/test', transform=None, include_images=False)
        self.assertEqual(vars(cfg.dataset), normalization)
        expected_batches = (train_batches + val_batches) * (cfg.use_policy.num_epochs + cfg.world_model.num_epochs)
        self.assertEqual(model.encode_action.call_count, len(expected_batches))
        self.assertEqual(model.encode_pose.call_count, len(expected_batches))
        for action_call, pose_call, raw in zip(
                model.encode_action.call_args_list, model.encode_pose.call_args_list, expected_batches):
            torch.testing.assert_close(action_call.args[0], raw[1])
            torch.testing.assert_close(pose_call.args[0], raw[4])
        namespace['OmegaConf'].save.assert_called_once_with(cfg, 'training_config.yaml')

        logs = [call.args[0] for call in logger.log.call_args_list]
        self.assertEqual(len(logs), cfg.use_policy.num_epochs + cfg.world_model.num_epochs)
        def average(records):
            return sum(row[0] * row[1] for row in records) / sum(row[1] for row in records)
        for epoch, row in enumerate(logs[:cfg.use_policy.num_epochs]):
            start = epoch * len(train_batches)
            self.assertAlmostEqual(row['train_loss'], average(train_records[start:start + len(train_batches)]))
            start = epoch * len(val_batches)
            self.assertAlmostEqual(row['val_loss'], average(val_records[start:start + len(val_batches)]))
        self.assertIn('policy/train_action_mse', logs[0])
        self.assertIn('policy/val_std_mean', logs[0])
        self.assertEqual([row['val_loss'] for row in logs[:4]], list(policy_val_losses))
        for epoch in range(cfg.world_model.num_epochs):
            world_log = logs[cfg.use_policy.num_epochs + epoch]
            self.assertAlmostEqual(world_log['world_model/total_loss'], average(wm_records[2*epoch:2*epoch+2]))
            self.assertIn('world_model/pose_loss', world_log)
            self.assertIn('world_model/reward_loss', world_log)
            self.assertIn('world_model/val_pose_loss', world_log)
            self.assertIn('world_model/val_reward_loss', world_log)
        self.assertEqual([row[2] for row in train_records], [False, True] * cfg.use_policy.num_epochs)
        self.assertEqual(planners[0].iter, cfg.use_policy.num_epochs)
        self.assertEqual(planners[0].scheduler.last_epoch, cfg.use_policy.num_epochs)
        self.assertEqual(planners[0].optimizer.param_groups[0]['initial_lr'], cfg.use_policy.learning_rate)
        self.assertAlmostEqual(logs[-1]['world_model/learning_rate'], cfg.learning_rate * 0.01)
        self.assertEqual(namespace['DataLoader'].call_args_list[0].kwargs['batch_size'], cfg.batch_size)
        saved_policy = torch.load('policy.pth', weights_only=True)
        for name, value in saved_policy.items():
            torch.testing.assert_close(value, evaluated_policies[2][name])
        self.assertTrue(any(not torch.equal(value, evaluated_policies[4][name])
                            for name, value in saved_policy.items()))
        self.assertTrue(Path('miniGRP.pth').is_file())
        self.assertFalse(Path('policy.pth.tmp').exists())
        self.assertEqual(json.loads(Path('run_metadata.json').read_text())['policy_selection'],
                         {'epoch': 2, 'val_loss': -0.25})
        self.assertTrue(all(not p.requires_grad for p in planners[0].policy.parameters()))
        self.assertEqual(len(snapshots), 5)
        self.assertEqual(video_schedule, [(0, True), (2, True), (4, False), (5, True)])

        # Load fixed checkpoints and evaluate without any training updates.
        cfg.use_policy.train_policy = False
        cfg.use_policy.checkpoints = NS(enable=True, path='loaded_policy.pth')
        cfg.world_model.checkpoints = NS(enable=True, path='loaded_world_model.pth')
        cfg.world_model.train_model = False
        namespace['DataLoader'].side_effect = [train_batches, val_batches]
        namespace['eval_libero'] = Mock(return_value={})
        with patch.dict(sys.modules, {'wandb': logger}), patch.object(torch.cuda, 'is_available', return_value=False), \
                patch.object(torch, 'save'), patch.object(torch, 'load', side_effect=[
                    deepcopy(model.state_dict()), deepcopy(planners[0].policy.state_dict()),
                ]) as load, patch('builtins.open', mock_open()), redirect_stdout(io.StringIO()):
            namespace['my_main'](cfg)
        self.assertEqual([call.args[0] for call in load.call_args_list],
                         ['loaded_world_model.pth', 'loaded_policy.pth'])
        self.assertEqual(planners[-1].iter, 0)
        self.assertEqual(len(wm_records), len(train_batches) * cfg.world_model.num_epochs)
        namespace['eval_libero'].assert_called_once()


if __name__ == '__main__':
    unittest.main()
