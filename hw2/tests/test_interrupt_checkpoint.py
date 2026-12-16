"""Ctrl-C checkpoint consistency checks using CPU training state."""

import ast
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch


source = Path(__file__).resolve().parents[1] / 'dreamer_model_trainer.py'
checkpoint_class = next(
    node for node in ast.parse(source.read_text()).body
    if isinstance(node, ast.ClassDef) and node.name == 'TrainingCheckpoint'
)
namespace = dict(torch=torch, os=os, Path=Path, signal=signal)
exec(compile(ast.Module(body=[checkpoint_class], type_ignores=[]), str(source), 'exec'), namespace)
TrainingCheckpoint = namespace['TrainingCheckpoint']


class InterruptCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.directory.name)
        self.model = torch.nn.Linear(2, 1)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=1., end_factor=.1, total_iters=10,
        )
        self.previous_handler = signal.getsignal(signal.SIGINT)

    def checkpoint(self, enabled=True):
        return TrainingCheckpoint(self.model, self.optimizer, self.scheduler, 4, enabled)

    def backward(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.model(torch.ones(1, 2)).square().mean().backward()

    def test_interrupt_with_partial_gradients_saves_resumable_completed_update(self):
        with self.assertRaises(SystemExit) as stopped, redirect_stdout(io.StringIO()):
            with self.checkpoint() as checkpoint:
                self.backward()
                checkpoint.step()
                self.backward()
                signal.raise_signal(signal.SIGINT)
        self.assertEqual(stopped.exception.code, 130)
        state = torch.load('training_state.pth', weights_only=True)
        self.assertEqual(state['completed_epochs'], 5)
        self.assertEqual(state['scheduler'], self.scheduler.state_dict())
        resumed = torch.nn.Linear(2, 1)
        resumed.load_state_dict(state['model'])
        optimizer = torch.optim.Adam(resumed.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1., end_factor=.1, total_iters=10,
        )
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        for model, optim, schedule in (
            (self.model, self.optimizer, self.scheduler), (resumed, optimizer, scheduler),
        ):
            optim.zero_grad(set_to_none=True)
            model(torch.ones(1, 2)).square().mean().backward()
            optim.step()
            schedule.step()
        for actual, expected in zip(resumed.parameters(), self.model.parameters()):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(signal.getsignal(signal.SIGINT), self.previous_handler)
        self.assertFalse(Path('training_state.pth.tmp').exists())

    def test_interrupt_inside_optimizer_defers_until_scheduler_and_epoch_advance(self):
        original_step = self.optimizer.step

        def interrupt_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            signal.raise_signal(signal.SIGINT)
            return result

        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            with self.checkpoint() as checkpoint:
                self.backward()
                with patch.object(self.optimizer, 'step', side_effect=interrupt_step):
                    checkpoint.step()
        state = torch.load('training_state.pth', weights_only=True)
        self.assertEqual(state['completed_epochs'], 5)
        self.assertEqual(state['scheduler']['last_epoch'], 1)
        self.assertTrue(state['optimizer']['state'])
        self.assertEqual(signal.getsignal(signal.SIGINT), self.previous_handler)

    def test_second_interrupt_during_save_is_ignored(self):
        original_save = torch.save

        def interrupt_save(*args, **kwargs):
            signal.raise_signal(signal.SIGINT)
            return original_save(*args, **kwargs)

        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            with patch.object(torch, 'save', side_effect=interrupt_save), self.checkpoint():
                signal.raise_signal(signal.SIGINT)
        self.assertEqual(torch.load('training_state.pth', weights_only=True)['completed_epochs'], 4)
        self.assertEqual(signal.getsignal(signal.SIGINT), self.previous_handler)

    def test_failed_save_preserves_previous_checkpoint_and_restores_handler(self):
        torch.save({'previous': True}, 'training_state.pth')

        def fail_save(_state, path):
            Path(path).write_bytes(b'incomplete checkpoint')
            raise OSError('disk full')

        with self.assertRaisesRegex(OSError, 'disk full'), redirect_stdout(io.StringIO()):
            with patch.object(torch, 'save', side_effect=fail_save), self.checkpoint():
                signal.raise_signal(signal.SIGINT)
        self.assertEqual(torch.load('training_state.pth', weights_only=True), {'previous': True})
        self.assertFalse(Path('training_state.pth.tmp').exists())
        self.assertEqual(signal.getsignal(signal.SIGINT), self.previous_handler)

    def test_disabled_feature_propagates_interrupt_without_saving(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.checkpoint(enabled=False):
                raise KeyboardInterrupt
        self.assertFalse(Path('training_state.pth').exists())
        self.assertEqual(signal.getsignal(signal.SIGINT), self.previous_handler)


if __name__ == '__main__':
    unittest.main()
