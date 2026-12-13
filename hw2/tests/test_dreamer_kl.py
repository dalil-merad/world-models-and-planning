"""Dreamer KL reduction, uniform mixing, and stop-gradient regression checks."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dreamerV3 import DreamerV3


class DreamerKLTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        cfg = NS(device='cpu', world_model=NS(use_text_goal=False),
                 loss_coeffs={'pred_coeff': 1., 'dyn_coeff': 1., 'rep_coeff': .1})
        self.model = DreamerV3(
            obs_shape=(3, 16, 16), action_dim=7, stoch_dim=32, discrete_dim=32,
            deter_dim=16, hidden_dim=16, obs_embedding_dim=8, cfg=cfg,
        )
        self.mask = torch.tensor([[True, True, False], [True, False, False]])

    def losses(self, prior, posterior):
        images = torch.zeros(2, 3, 3, 16, 16)
        output = {
            'reconstructions': images.clone(),
            'rewards': torch.zeros(2, 3, len(self.model.reward_bins)),
            'continues': torch.zeros(2, 3, 1),
            'priors_logits': prior,
            'posts_logits': posterior,
        }
        return self.model.compute_loss(
            output, images, torch.zeros(2, 3), torch.zeros(2, 3), 'cpu', self.mask,
        )

    def test_sum_groups_then_clamp_each_valid_timestep_then_average(self):
        prior = torch.zeros(2, 3, 32, 32)
        posterior = prior.clone()
        posterior[0, 1, :, 0] = 1.5
        posterior[~self.mask] = float('nan')
        p = prior[self.mask].softmax(-1) * .99 + .01 / 32
        q = posterior[self.mask].softmax(-1) * .99 + .01 / 32
        per_group = (q * (q.log() - p.log())).sum(-1)
        self.assertLess(per_group.max().item(), 1.)
        self.assertGreater(per_group.sum(-1).max().item(), 1.)
        expected = per_group.sum(-1).clamp_min(1.).mean()
        actual = self.losses(prior, posterior)
        torch.testing.assert_close(actual['dyn_loss'], expected)
        torch.testing.assert_close(actual['rep_loss'], expected)
        self.assertGreater(actual['dyn_loss'].item(), 1.)

    def test_free_bits_floor_has_zero_gradient_below_threshold(self):
        prior = torch.zeros(2, 3, 32, 32, requires_grad=True)
        posterior = torch.zeros_like(prior, requires_grad=True)
        losses = self.losses(prior, posterior)
        for name, target in (('dyn_loss', prior), ('rep_loss', posterior)):
            self.assertEqual(losses[name].item(), 1.)
            gradient, = torch.autograd.grad(losses[name], target, retain_graph=True)
            torch.testing.assert_close(gradient, torch.zeros_like(gradient))

    def test_stop_gradients_and_configured_weights(self):
        prior = torch.randn(2, 3, 32, 32, requires_grad=True)
        posterior = torch.randn(2, 3, 32, 32, requires_grad=True)
        losses = self.losses(prior, posterior)
        dyn_prior, dyn_post = torch.autograd.grad(
            losses['dyn_loss'], (prior, posterior), retain_graph=True, allow_unused=True,
        )
        rep_prior, rep_post = torch.autograd.grad(
            losses['rep_loss'], (prior, posterior), retain_graph=True, allow_unused=True,
        )
        self.assertIsNone(dyn_post)
        self.assertIsNone(rep_prior)
        self.assertGreater(dyn_prior.abs().sum().item(), 0.)
        self.assertGreater(rep_post.abs().sum().item(), 0.)
        torch.testing.assert_close(dyn_prior[~self.mask], torch.zeros_like(dyn_prior[~self.mask]))
        torch.testing.assert_close(rep_post[~self.mask], torch.zeros_like(rep_post[~self.mask]))
        prediction = losses['recon_loss'] + losses['reward_loss'] + losses['continue_loss']
        torch.testing.assert_close(
            losses['total_loss'], prediction + losses['dyn_loss'] + .1 * losses['rep_loss'],
        )
        torch.testing.assert_close(losses['dyn_loss'], losses['rep_loss'])

    def test_uniform_mix_is_used_in_sampling_and_both_kl_distributions(self):
        prior = torch.full((2, 3, 32, 32), -1000.)
        posterior = prior.clone()
        prior[..., 0] = 1000.
        posterior[..., 1] = 1000.
        categorical = torch.distributions.Categorical
        with patch('dreamerV3.Categorical', wraps=categorical) as constructor:
            losses = self.losses(prior, posterior)
        self.assertEqual(constructor.call_count, 4)
        for call in constructor.call_args_list:
            probs = call.kwargs['probs']
            self.assertGreaterEqual(probs.min().item(), torch.tensor(.01 / 32).item())
            torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs.sum(-1)))
        self.assertTrue(torch.isfinite(losses['dyn_loss']))
        with patch.object(torch.distributions, 'Categorical', wraps=categorical) as constructor:
            sampled = self.model.sample_stochastic(prior[self.mask])
        expected = prior[self.mask].softmax(-1) * .99 + .01 / 32
        torch.testing.assert_close(constructor.call_args.kwargs['probs'], expected)
        self.assertEqual(tuple(sampled.shape), (3, 32 * 32))


if __name__ == '__main__':
    unittest.main()
