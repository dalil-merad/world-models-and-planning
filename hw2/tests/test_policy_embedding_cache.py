"""Frozen image caching preserves episode alignment and policy updates."""

import ast
from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset

HW2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW2))
from dreamerV3 import DreamerV3
from planning import PolicyPlanner
from utils.policy_embedding_cache import PolicyImageEmbeddingDataset, cache_policy_image_embeddings

# Avoid importing simulator dependencies when exercising training preprocessing.
nodes = [node for node in ast.parse((HW2 / 'dreamer_model_trainer.py').read_text()).body
         if isinstance(node, (ast.ClassDef, ast.FunctionDef))
         and node.name in {'ModelTrainingWrapper', 'collate_fn'}]
namespace = dict(torch=torch, pad_sequence=pad_sequence)
exec(compile(ast.Module(body=nodes, type_ignores=[]), '<training helpers>', 'exec'), namespace)
ModelTrainingWrapper, collate_fn = namespace['ModelTrainingWrapper'], namespace['collate_fn']


class PolicyEmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = NS(
            device='cpu', world_model=NS(type='dreamer', use_text_goal=False),
            loss_coeffs={'pred_coeff': 1., 'dyn_coeff': 1., 'rep_coeff': .1},
            planner=NS(horizon=2, num_iterations=1, num_samples=4, num_elites=2,
                       initialize_prev=False),
            use_policy=NS(learning_rate=.001, num_epochs=2),
            dataset=NS(action_mean=[0.] * 7, action_std=[1.] * 7,
                       pose_mean=[0.] * 7, pose_std=[1.] * 7),
        )
        self.model = DreamerV3(obs_shape=(3, 16, 16), action_dim=7, stoch_dim=2,
                               discrete_dim=4, deter_dim=8, hidden_dim=8,
                               obs_embedding_dim=8, cfg=self.cfg).eval()
        self.wrapper = ModelTrainingWrapper(self.model, 'dreamer', 'cpu')
        self.episodes = [
            (torch.randint(256, (length, 20, 18, 3), dtype=torch.uint8),
             torch.randn(length, 7), torch.randn(length), torch.zeros(length),
             torch.randn(length, 7), str(index))
            for index, length in enumerate((2, 5, 3))
        ]

    def test_chunked_features_match_live_preprocessing_and_keep_labels(self):
        subset = Subset(self.episodes, [2, 0, 1])
        for legacy_range in (False, True):
            self.model.legacy_image_range = legacy_range
            with patch.object(self.model, 'encode_images', wraps=self.model.encode_images) as encode:
                cached = PolicyImageEmbeddingDataset(subset, self.wrapper, 'cpu', frame_batch_size=2)
            self.assertEqual(encode.call_count, 6)
            self.assertTrue(all(call.args[0].shape[0] <= 2 for call in encode.call_args_list))
            for original, sample in zip(subset, cached):
                with torch.no_grad():
                    expected = self.model.encode_images(
                        self.wrapper.preprocess_dataset_images(original[0]))
                torch.testing.assert_close(sample[0], expected, atol=1e-6, rtol=1e-5)
                self.assertFalse(sample[0].requires_grad)
                self.assertEqual(sample[0].device.type, 'cpu')
                for actual, label in zip(sample[1:], original[1:]):
                    self.assertIs(actual, label)
            self.assertEqual(subset[0][0].shape, (3, 20, 18, 3))

    def test_shuffled_epochs_reuse_features_without_changing_rng_or_padding(self):
        def loader():
            return DataLoader(self.episodes, batch_size=2, shuffle=True, collate_fn=collate_fn,
                              generator=torch.Generator().manual_seed(19))

        original, reference = loader(), loader()
        rng_before = original.generator.get_state().clone()
        with patch.object(self.model, 'encode_images', wraps=self.model.encode_images) as encode:
            cached = cache_policy_image_embeddings(original, self.wrapper, 'cpu')
            torch.testing.assert_close(original.generator.get_state(), rng_before)
            self.assertEqual(encode.call_count, len(self.episodes))
            for _ in range(2):
                for raw, features in zip(reference, cached):
                    for actual, expected in zip(features[1:6], raw[1:6]):
                        torch.testing.assert_close(actual, expected)
                    self.assertEqual(features[6], raw[6])
                    self.assertEqual(features[0].shape[:2], raw[5].shape)
                    torch.testing.assert_close(features[0][~features[5]],
                                               torch.zeros_like(features[0][~features[5]]))
            self.assertEqual(encode.call_count, len(self.episodes))
        self.assertIs(original.dataset, self.episodes)

    def test_cached_features_preserve_stochastic_policy_loss_and_update(self):
        raw_loader = DataLoader(self.episodes, batch_size=3, collate_fn=collate_fn)
        cached_loader = cache_policy_image_embeddings(raw_loader, self.wrapper, 'cpu')
        raw, cached = next(iter(raw_loader)), next(iter(cached_loader))
        with torch.no_grad():
            live = self.model.encode_images(self.wrapper.preprocess_dataset_images(raw[0]))
        policy = torch.nn.Linear(16, 14)
        reference = PolicyPlanner(self.model, deepcopy(policy), 7, self.cfg)
        candidate = PolicyPlanner(self.model, deepcopy(policy), 7, self.cfg)
        torch.manual_seed(42)
        expected = reference.update(raw[4], raw[1], raw[5], img_embed=live)
        torch.manual_seed(42)
        actual = candidate.update(cached[4], cached[1], cached[5], img_embed=cached[0])
        torch.testing.assert_close(actual, expected)
        for first, second in zip(candidate.policy.parameters(), reference.policy.parameters()):
            torch.testing.assert_close(first, second)
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_training_encoder_is_rejected(self):
        self.model.train()
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            PolicyImageEmbeddingDataset(self.episodes, self.wrapper, 'cpu')

    def test_training_loop_caches_both_splits_and_keeps_raw_loaders(self):
        tree = ast.parse((HW2 / 'dreamer_model_trainer.py').read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == 'my_main')
        start = next(index for index, node in enumerate(main.body)
                     if isinstance(node, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id == 'best_policy_epoch'
                         for target in node.targets))
        helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == 'record_metrics']
        policy_phase = ast.Module(body=helpers + main.body[start:start + 3], type_ignores=[])
        self.cfg.use_policy.enable = self.cfg.use_policy.train_policy = True
        self.cfg.use_policy.cache_image_embeddings = True
        self.cfg.r_seed, self.cfg.eval_interval = 7, 1
        train = DataLoader(self.episodes[:2], batch_size=1, collate_fn=collate_fn)
        validation = DataLoader(self.episodes[2:], batch_size=1, collate_fn=collate_fn)
        planner = PolicyPlanner(self.model, torch.nn.Linear(16, 14), 7, self.cfg)
        logs = []
        env = dict(torch=torch, math=math, os=os, cfg=self.cfg, model=self.model,
                   model_wrapper=self.wrapper, model_type='dreamer', device='cpu',
                   planner=planner, train_loader=train, val_loader=validation, wandb=None,
                   cache_policy_image_embeddings=cache_policy_image_embeddings,
                   log_metrics=lambda metrics, _: logs.append(metrics))
        with patch.object(self.model, 'encode_images', wraps=self.model.encode_images) as encode, \
                patch.object(torch, 'save'), patch.object(os, 'replace'):
            exec(compile(policy_phase, '<policy training>', 'exec'), env)
        self.assertEqual(encode.call_count, len(self.episodes))
        self.assertEqual(len(logs), 2)
        self.assertTrue(all('val_loss' in metrics for metrics in logs))
        self.assertEqual(planner.iter, 2)
        self.assertEqual(next(iter(train))[0].shape[-3:], (20, 18, 3))
        self.assertEqual(next(iter(validation))[0].shape[-3:], (20, 18, 3))


if __name__ == '__main__':
    unittest.main()
