import sys
import hashlib
import json
import math
import signal
from operator import attrgetter
from pathlib import Path

import dill
from omegaconf import DictConfig, OmegaConf
import hydra
import torch
from torchvision import transforms
import os
import h5py
import numpy as np
import pyarrow as pa
from dreamerV3 import DreamerV3
from simple_world_model import SimpleWorldModel
from planning import CEMPlanner, PolicyPlanner, RandomPlanner
from utils.policy_embedding_cache import cache_policy_image_embeddings
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv, DenseRewardEnv
import random
from sim_eval import collect_libero_pose_rollouts, eval_libero
from collections import deque
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import ConcatDataset, DataLoader, random_split


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def record_metrics(sums, counts, metrics, weights):
    for name, value in metrics.items():
        value = float(value.detach()) if torch.is_tensor(value) else float(value)
        if name.endswith('_min'):
            sums[name] = min(sums.get(name, float('inf')), value)
            counts[name] = 1
        elif name.endswith('_max'):
            sums[name] = max(sums.get(name, float('-inf')), value)
            counts[name] = 1
        else:
            weight = weights[name] if isinstance(weights, dict) else weights
            sums[name] = sums.get(name, 0.0) + value * weight
            counts[name] = counts.get(name, 0) + weight


def log_metrics(metrics, wandb):
    with open('training_logs.jsonl', 'a') as handle:
        handle.write(json.dumps(metrics) + '\n')
    if wandb is not None:
        wandb.log(metrics)


class TrainingCheckpoint:
    """Save completed model updates atomically, including when Ctrl-C is enabled."""

    def __init__(self, model, optimizer, scheduler, completed_epochs, enabled=False):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.completed_epochs = completed_epochs
        self.enabled = enabled
        self.updating = False
        self.stop_requested = False

    def __enter__(self):
        if self.enabled:
            self.previous_handler = signal.signal(signal.SIGINT, self._interrupt)
        return self

    def _interrupt(self, _signum, _frame):
        self.stop_requested = True
        if not self.updating:
            raise KeyboardInterrupt

    def step(self):
        # Keep model, optimizer, scheduler, and epoch count consistent on interruption.
        self.updating = True
        try:
            self.optimizer.step()
            self.scheduler.step()
            self.completed_epochs += 1
        finally:
            self.updating = False
        if self.stop_requested:
            raise KeyboardInterrupt

    def save(self):
        temporary_path = Path('training_state.pth.tmp')
        try:
            torch.save({
                'model': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(),
                'completed_epochs': self.completed_epochs,
            }, temporary_path)
            os.replace(temporary_path, 'training_state.pth')
        finally:
            temporary_path.unlink(missing_ok=True)

    def __exit__(self, exc_type, _exc_value, _traceback):
        try:
            if self.enabled and exc_type is KeyboardInterrupt:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                print('[info] Ctrl-C received. Saving training state...', flush=True)
                self.save()
                print(f'[info] Saved {Path("training_state.pth").resolve()} '
                      f'after {self.completed_epochs} completed epochs.', flush=True)
                raise SystemExit(130)
        finally:
            if self.enabled:
                signal.signal(signal.SIGINT, self.previous_handler)


def checkpoint_id(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': os.path.abspath(path), 'sha256': digest.hexdigest()}


# Factory function to instantiate the correct model
def create_model(model_type, img_shape, action_dim, device, cfg):
    """
    Factory function to create a world model based on the specified type.
    
    Args:
        model_type: 'dreamer' or 'simple' 
        img_shape: Image shape [C, H, W]
        action_dim: Dimensionality of actions
        device: torch device
        cfg: Configuration object
        
    Returns:
        model: Instantiated model
    """
    if model_type.lower() == 'dreamer':
        model = DreamerV3(obs_shape=img_shape, action_dim=action_dim, cfg=cfg).to(device)
    elif model_type.lower() == 'simple':
        model = SimpleWorldModel(action_dim=action_dim, pose_dim=7, hidden_dim=256, cfg=cfg).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Choose 'dreamer' or 'simple'.")
    
    return model


class ModelTrainingWrapper:
    """
    Wrapper to provide unified interface for training different world models.
    Handles differences in forward passes and loss computation between models.
    """
    def __init__(self, model, model_type, device):
        self.model = model
        self.model_type = model_type.lower()
        self.device = device
        self.model.to(device)
        
    def preprocess_dataset_images(self, images):
        """Apply the offline demonstration image convention used for training."""
        return self.model.preprocess_image_batch(images).flip((-1,))

    def save_reconstructions(self, images, reconstructions, mask, epoch):
        from PIL import Image

        lengths = mask.sum(dim=1)
        rows = torch.nonzero(lengths, as_tuple=True)[0][:2]
        if rows.numel() == 0:
            return False
        steps = (lengths[rows] - 1) // 2
        pairs = torch.cat((images[rows, steps], reconstructions[rows, steps]), dim=-1)
        if self.model.legacy_image_range:
            pairs = (pairs + 1.0) / 2.0
        grid = torch.cat(list(pairs), dim=-2).permute(1, 2, 0)
        pixels = grid.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
        directory = Path('reconstructions')
        directory.mkdir(exist_ok=True)
        Image.fromarray(pixels).save(directory / f'epoch_{epoch:04d}.png')
        return True

    def forward_pass(self, images, poses, actions, mask, text_goals=None):
        """
        Unified forward pass that works with both model types.
        
        Args:
            images: Image tensor (B, T, H, W, C) or None for simple model
            poses: Pose tensor (B, T, 7)
            actions: Action tensor (B, T, 7)
            
        Returns:
            output: Model output (format depends on model type)
        """
        if self.model_type == 'dreamer':
            return self.model.observe_trajectory(images, actions, mask, text_goals)
        elif self.model_type == 'simple':
            # SimpleWorldModel expects normalized inputs
            return self.model(poses, actions)
    
    def compute_loss(self, output, images, rewards, dones, poses, actions, mask ):
        """
        Compute loss in a way that works for both model types.
        
        Args:
            output: Output from forward_pass
            images: Image tensor
            rewards: Reward tensor
            dones: Done tensor
            poses: Pose tensor (used for SimpleWorldModel)
            actions: Action tensor (used for SimpleWorldModel)
            pred_coeff, dyn_coeff, rep_coeff: Loss coefficients (used for DreamerV3)
            
        Returns:
            losses: Dictionary with loss information
        """
        if self.model_type == 'dreamer':
            # Use DreamerV3 loss computation
            return self.model.compute_loss(
                output, images, rewards, dones, self.device, mask=mask
            )
        
        elif self.model_type == 'simple':
            # TODO: Part 1.2 - Implement SimpleWorldModel training loss
            ## Compute MSE loss between predicted and target poses/rewards
            pred_pose, pred_reward = output
            ## Shift the poses and rewards by 1 and use as targets
            
            # This mask gives true if the current and next transitions are true/valid
            # shape is (B, Padded_len - 1) 
            valid_mask  = mask[:, :-1] & mask[:, 1:] 

            target_poses = poses[:, 1:, :][valid_mask]
            target_rewards  = rewards[mask][:,None]

            pred_pose = pred_pose[:,:-1,:][valid_mask]
            pred_reward = pred_reward[mask]

            self.loss_counts = {
                'pose_loss': int(valid_mask.sum()),
                'reward_loss': int(mask.sum()),
                'total_loss': int(valid_mask.sum()),
            }
            return self.model.compute_loss(pred_pose, target_poses, pred_reward, target_rewards)


def text_goal_from_source_file(source_file):
    if not source_file:
        return None
    task_name = Path(source_file).stem.removesuffix('_demo')
    for tasks in benchmark.task_maps.values():
        if task_name in tasks:
            return tasks[task_name].language
    return None


class LIBERODataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, transform=None, *, include_images=True):
        self.data_dir = data_dir
        self.transform = transform
        self.include_images = include_images

        # crawl the data_dir and build the index map for h5py files
        self.index_map = []
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.endswith('.hdf5') or file.endswith('.h5'):
                    file_path = os.path.join(root, file)
                    with h5py.File(file_path, 'r') as f:
                        for demo_key in f['data'].keys():
                            self.index_map.append((file_path, demo_key))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        # Load your data here
        # data_path = os.path.join(self.data_dir, self.data_files[idx])
        file_path, demo_key = self.index_map[idx]
        # data_list = []
        with h5py.File(file_path, 'r') as f:
            # for demo in f['data'].keys():
            demo = f['data'][demo_key]
            image = None
            if self.include_images:
                image = torch.from_numpy(demo['obs']['agentview_rgb'][()])
            action = torch.from_numpy(f['data'][demo_key]['actions'][()])
            dones = torch.from_numpy(f['data'][demo_key]['dones'][()])
            rewards = torch.from_numpy(f['data'][demo_key]['rewards'][()])
            # poses = torch.from_numpy(f['data'][demo_key]['robot_states'][()])
            poses = torch.from_numpy(np.concatenate( (f['data'][demo_key]['obs']["ee_pos"], 
                                        f['data'][demo_key]['obs']["ee_ori"][:,:3],
                                        (f['data'][demo_key]['obs']["gripper_states"][:,:1])), axis=-1))
            # Note: Images are returned in channel-last format (T, H, W, C)
            # Conversion to channel-first (T, C, H, W) happens in the training loop
        return image, action, rewards, dones, poses, text_goal_from_source_file(file_path)


class CircularBufferDataset(torch.utils.data.Dataset):
    """Circular buffer dataset that holds up to max_trajectories.
    When full, oldest trajectories are overwritten.
    """
    def __init__(self, cfg=None, data_dir=None, *, include_images=True):
        self.trajectories = []
        self.write_idx = 0
        self._cfg=cfg
        self.include_images = include_images

        if data_dir is None:
            data_dir = getattr(cfg, 'data_dir', None)
            if data_dir is None and cfg is not None:
                data_dir = getattr(getattr(cfg, 'dataset', None), 'data_dir', None)
            if data_dir is None:
                data_dir = '/network/projects/real-g-grp/libero/targets_clean/'

        if cfg.dataset.load_dataset:
            dataset = LIBERODatasetLeRobot(
                repo_id=cfg.dataset.to_name,
                transform=transforms.ToTensor(),
                cfg=cfg,
                include_images=include_images,
            )
        else:
            dataset = LIBERODataset(data_dir, transform=transforms.ToTensor(), include_images=include_images)
        num_to_load = min(len(dataset), self._cfg.dataset.buffer_size)
        self.dataset_fingerprint = getattr(dataset, 'dataset_fingerprint', None)
        if num_to_load == 0:
            return

        indices = np.random.choice(len(dataset), size=num_to_load, replace=False)
        for idx in range(num_to_load):
            sample = dataset[idx]
            images, actions, rewards, dones, poses = sample[:5]

            # dones = np.zeros_like(rewards)
            # dones[-1] = 1

            self.add_trajectory(
                np.asarray(images) if include_images else None,
                np.array(actions),
                np.array(rewards),
                np.array(dones),
                np.array(poses),
                text_goal=sample[5] if len(sample) > 5 else None,
            )
        
    def add_trajectory(self, images, actions, rewards, dones, poses, *, text_goal=None):
        """Add a trajectory to the buffer. Overwrites oldest if full."""
        trajectory = {
            'images': torch.from_numpy(images) if self.include_images else None,
            'actions': torch.from_numpy(actions),
            'rewards': torch.from_numpy(rewards).float(),
            'dones': torch.from_numpy(dones),
            'poses': torch.from_numpy(poses),
            'text_goal': text_goal,
        }
        
        if len(self.trajectories) < self._cfg.dataset.buffer_size:
            self.trajectories.append(trajectory)
        else:
            # Overwrite oldest trajectory
            self.trajectories[self.write_idx] = trajectory
            self.write_idx = (self.write_idx + 1) % self._cfg.dataset.buffer_size
    
    def __len__(self):
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        return traj['images'], traj['actions'], traj['rewards'], traj['dones'], traj['poses'], traj.get('text_goal')

from datasets import load_dataset
import datasets
class LIBERODatasetLeRobot(torch.utils.data.Dataset):

    """A dataset class for loading LIBERO data from the LeRobot repository."""

    def __init__(self, repo_id, transform=None, cfg=None, *, include_images=True):
        self.repo_id = repo_id
        self.transform = transform
        data_source = repo_id
        if repo_id == 'gberseth/libero_spatial_sequence':
            module_file = globals().get('__file__')
            search_dir = Path(module_file).resolve().parent if module_file else Path.cwd()
            for directory in (search_dir, *search_dir.parents):
                local_data = directory / 'data' / 'hw2' / 'libero_spatial_sequence'
                if (local_data / 'train.parquet').is_file():
                    data_source = str(local_data)
                    break
        self._dataset = datasets.load_dataset(
            data_source, split=f'train[:{cfg.dataset.buffer_size}]', keep_in_memory=False,
        )
        self.dataset_fingerprint = self._dataset._fingerprint
        self._image_cache = None
        if include_images:
            # Use Arrow rows in dataset order so the RGB and metadata stay aligned.
            image_rows = self._dataset.select_columns('img').with_format('arrow')[:]['img']
            self._image_cache = [self._read_rgb_episode(episode) for episode in image_rows]
        # Row formatting would turn the entire RGB column value into nested lists.
        if 'img' in self._dataset.column_names:
            self._dataset = self._dataset.remove_columns('img')
        self.splits = self._dataset.train_test_split

    @staticmethod
    def _read_rgb_episode(episode):
        """Read raw channel-last frames, preserving float pixels in older datasets."""
        frames = episode.values
        if isinstance(frames, pa.ExtensionArray):
            pixels = frames.to_numpy(zero_copy_only=False)
            dtype = np.uint8 if pixels.dtype == np.uint8 else np.float32
        else:
            pixel_type = frames.type
            while (pa.types.is_list(pixel_type) or pa.types.is_large_list(pixel_type)
                   or pa.types.is_fixed_size_list(pixel_type)):
                pixel_type = pixel_type.value_type
            dtype = np.uint8 if pa.types.is_uint8(pixel_type) else np.float32
            pixels = episode.as_py()
        return torch.from_numpy(np.array(pixels, dtype=dtype, order='C', copy=True))

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        sample = self._dataset[idx]
        images = self._image_cache[idx] if self._image_cache is not None else None
        actions = torch.from_numpy(np.array(sample['action'])).float()
        rewards = torch.from_numpy(np.array(sample['rewards'])).float() if 'rewards' in sample else torch.zeros(len(actions))
        dones = torch.from_numpy(np.array(sample['terminated'])).float() if 'terminated' in sample else torch.zeros(len(actions))
        poses = torch.from_numpy(np.array(sample['poses'])).float() if 'poses' in sample else torch.zeros(len(actions), 7)
        
        # Note: Images are returned in channel-last format (T, H, W, C)
        # Conversion to channel-first (T, C, H, W) happens in the training loop
        
        for key in ('text_goal', 'goal_text_full', 'goal'):
            goal = sample.get(key)
            if isinstance(goal, str) and goal.strip():
                text_goal = goal.strip()
                if key != 'text_goal':
                    text_goal = text_goal_from_source_file(text_goal) or text_goal
                break
        else:
            text_goal = text_goal_from_source_file(sample.get('source_file'))
        return images, actions, rewards, dones, poses, text_goal

def collate_fn(batch):
    """Pad trajectories and append one text goal per episode when provided."""
    images, actions, rewards, dones, poses = zip(*(sample[:5] for sample in batch))

    # lengths is tensor([len(episode1), len(episode2), len(episode3), etc.])
    lengths = torch.tensor([len(a) for a in actions], dtype=torch.long)

    
    images_padded = None
    if any(image is not None for image in images):
        # Preserve fractional pixels when older float demos mix with byte rollouts.
        image_dtype = images[0].dtype
        for image in images[1:]:
            image_dtype = torch.promote_types(image_dtype, image.dtype)
        images_padded = pad_sequence([image.to(dtype=image_dtype) for image in images], batch_first=True)
    actions_padded = pad_sequence(actions, batch_first=True, padding_value=0.0) # (B, T_max, action_dim)
    rewards_padded = pad_sequence(rewards, batch_first=True, padding_value=0.0)  # (B, T_max)
    dones_padded = pad_sequence(dones, batch_first=True, padding_value=1.0)  # (B, T_max) - pad with 1.0 (done)
    poses_padded = pad_sequence(poses, batch_first=True, padding_value=0.0)  # (B, T_max, 7)

    max_len = actions_padded.shape[1]
    # torch.arange(max_len)[None, :] will be shape (1, max_len) and lengths[:, None] is shape (B, 1)
    # Both are broadcast to shape (B, max_len) and for each episode (batch element) the values smaller than that speciic
    # episode length are set to true and everything bigger set to false
    mask = torch.arange(max_len)[None, :] < lengths[:, None]  

    padded_batch = images_padded, actions_padded, rewards_padded, dones_padded, poses_padded, mask
    if any(len(sample) > 5 for sample in batch):
        text_goals = [sample[5] if len(sample) > 5 else None for sample in batch]
        return (*padded_batch, text_goals)
    return padded_batch


@hydra.main(config_path="./conf", config_name="64pix-pose")
def my_main(cfg: DictConfig):
    random.seed(cfg.r_seed)
    np.random.seed(cfg.r_seed)
    torch.manual_seed(cfg.r_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg.device = str(device)
    wandb = None
    if not cfg.testing:
        import wandb
        # start a new wandb run to track this script
        wandb.init(
            project=cfg.experiment.project,
            # track hyperparameters and run metadata
            config= OmegaConf.to_container(cfg),
            name=cfg.experiment.name,
        )
        wandb.run.log_code(".")

    # Get model type from config or default to 'dreamer'
    model_type = getattr(getattr(cfg, 'world_model', None),'type', 'dreamer')
    print(f"[info] Using model type: {model_type}")
    if (model_type.lower() == 'dreamer' and cfg.world_model.use_text_goal
            and not cfg.dataset.encode_with_t5):
        raise ValueError("Dreamer text conditioning requires dataset.encode_with_t5=true.")

    if cfg.use_policy.enable and model_type.lower() == 'dreamer':
        checkpoint = cfg.world_model.checkpoints
        if not checkpoint.enable or not checkpoint.path:
            raise ValueError(
                "The Dreamer policy requires a trained world model. Enable "
                "world_model.checkpoints.enable and set world_model.checkpoints.path."
            )
        if not Path(checkpoint.path).is_file():
            raise FileNotFoundError(f"Dreamer world-model checkpoint not found: {checkpoint.path}")

    # Initialize the model using factory
    img_shape = [3, 64, 64]
    model = create_model(model_type, img_shape, action_dim=7, device=device, cfg=cfg)
    resume_cfg = getattr(cfg, 'resume_training', None)
    resume_path = getattr(resume_cfg, 'path', '')
    training_state = None
    if resume_path:
        if not cfg.world_model.train_model or cfg.world_model.num_epochs <= 0:
            raise ValueError("resume_training.path requires world-model training with a positive epoch count.")
        if cfg.world_model.checkpoints.enable:
            raise ValueError("Set only one of resume_training.path and world_model.checkpoints.enable.")
        training_state = torch.load(resume_path, map_location='cpu', weights_only=True)
        model.load_state_dict(training_state.pop('model'))
    if cfg.world_model.checkpoints.enable:
        model.load_state_dict(torch.load(
            cfg.world_model.checkpoints.path, map_location=device,
            pickle_module=dill, weights_only=False,
        ))
    
    # Wrap model for unified training interface
    model_wrapper = ModelTrainingWrapper(model, model_type, device)
    
    # Initialize planner (works with both model types through the model interface)
    if cfg.use_policy.enable:
        print("[info] Using policy-based planner (CEMPlanner with policy)")
        import torch.nn as nn
        if model_type.lower() == 'dreamer':
            goal_dim = getattr(model, 'goal_dim', 0)
            # If WM is Dreamer, the policy will use the Dreamer latent state as input and decode it into a Gaussian distribution to warm start CEM
            policy_input_dim = model.deter_dim + model.stoch_dim * model.discrete_dim + goal_dim
        else:
            # Regular pose-based policy
            policy_input_dim = 7

        binary_gripper = model_type.lower() == 'dreamer' and getattr(cfg.use_policy, 'binary_gripper', False)
        # Fixed-variance arm means and a gripper logit, or the original Gaussian outputs.
        policy_output_dim = cfg.action_dim if binary_gripper else 14
        policy = nn.Sequential(
            nn.Linear(policy_input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, policy_output_dim)
        )
        if cfg.use_policy.checkpoints.enable:
            # If a policy was already trained load it
            policy.load_state_dict(torch.load(
                cfg.use_policy.checkpoints.path, map_location=device, weights_only=True,
            ))
            policy.train()

        policy.to(device)
        planner = PolicyPlanner(
            model, 
            policy_model=policy,
            action_dim=7,
            cfg=cfg
        )
    else:
        planner = CEMPlanner(
            model, 
            action_dim=7,
            cfg=cfg
        )

    include_images = model_wrapper.model_type == 'dreamer'
    freeze_rollout_mix = getattr(cfg.sim, 'freeze_rollout_mix', False)
    if freeze_rollout_mix and (model_wrapper.model_type != 'simple' or cfg.use_policy.enable
                               or not cfg.world_model.train_model or cfg.world_model.num_epochs <= 0):
        raise ValueError("sim.freeze_rollout_mix requires SimpleWorldModel training with plain CEM")
    online_collection = cfg.use_random_data and not freeze_rollout_mix
    # Initialize circular buffer dataset
    if online_collection:
        print("[info] Using CircularBufferDataset with random data collection")
        dataset = CircularBufferDataset(cfg=cfg, include_images=include_images)
        print(f"[info] Initialized buffer with {len(dataset)} trajectories")
    else:
        # Use Hugging Face dataset by default for portability; fall back to local HDF5 if requested.
        if cfg.dataset.load_dataset:
            dataset = LIBERODatasetLeRobot(
                repo_id=cfg.dataset.to_name,
                transform=transforms.ToTensor(),
                cfg=cfg,
                include_images=include_images,
            )
        else:
            data_dir = getattr(cfg.dataset, 'data_dir', '/network/projects/real-g-grp/libero/targets_clean/')
            dataset = LIBERODataset(
                data_dir, transform=transforms.ToTensor(), include_images=include_images,
            )
    
    # Making splits for a small held-out validation set
    n_val = max(1, int(cfg.dataset.val_split* len(dataset)))
    n_train = len(dataset)- n_val
    
    batch_size = cfg.batch_size
    
    dataset, val_dataset = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.dataset.split_seed),
        )

    loaded_checkpoints = {}
    if resume_path:
        loaded_checkpoints['training_state'] = checkpoint_id(resume_path)
    if cfg.world_model.checkpoints.enable:
        loaded_checkpoints['world_model'] = checkpoint_id(cfg.world_model.checkpoints.path)
    if cfg.use_policy.enable and cfg.use_policy.checkpoints.enable:
        loaded_checkpoints['policy'] = checkpoint_id(cfg.use_policy.checkpoints.path)
    run_metadata = {
        'seed': cfg.r_seed, 'split_seed': cfg.dataset.split_seed,
        'train_episode_indices': list(dataset.indices),
        'validation_episode_indices': list(val_dataset.indices),
        'dataset': {
            'repo_id': cfg.dataset.to_name if cfg.dataset.load_dataset else getattr(
                cfg.dataset, 'data_dir', '/network/projects/real-g-grp/libero/targets_clean/'),
            'episodes': n_train + n_val,
            'fingerprint': getattr(dataset.dataset, 'dataset_fingerprint',
                                   getattr(getattr(dataset.dataset, '_dataset', None), '_fingerprint', None)),
        },
        'loaded_checkpoints': loaded_checkpoints,
        'checkpoints': dict(loaded_checkpoints),
        'config': OmegaConf.to_container(cfg, resolve=True),
    }

    rollout_validation = None
    if freeze_rollout_mix:
        demo_steps = sum(len(sample[1]) for sample in dataset)
        model.eval()
        rollout_train, rollout_validation, rollout_summary = collect_libero_pose_rollouts(planner, cfg, demo_steps)
        rollout_steps = sum(len(sample[1]) for sample in rollout_train)
        run_metadata['frozen_rollout_mix'] = {
            **rollout_summary,
            'demo_train_steps': demo_steps,
            'rollout_train_steps': rollout_steps,
            'rollout_validation_steps': sum(len(sample[1]) for sample in rollout_validation),
        }
        dataset = ConcatDataset([dataset, rollout_train])
        print(f"[info] Frozen training mix: {demo_steps} demonstration steps and {rollout_steps} rollout steps")

    with open('run_metadata.json', 'w') as handle:
        json.dump(run_metadata, handle, indent=2)
    open('training_logs.jsonl', 'w').close()

    if online_collection:
        # Snapshot validation before the circular buffer starts overwriting slots.
        buffer = dataset.dataset
        val_dataset = [buffer[i] for i in val_dataset.indices]
        buffer.trajectories = [buffer.trajectories[i] for i in dataset.indices]
        buffer.write_idx = 0
        dataset = buffer

    OmegaConf.save(cfg, 'training_config.yaml')

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=True,
        generator=torch.Generator().manual_seed(cfg.r_seed),
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=True,
        generator=torch.Generator().manual_seed(cfg.r_seed + 1),
        worker_init_fn=seed_worker,
    )
    validation_loaders = {'val': val_loader}
    if rollout_validation is not None:
        validation_loaders['val_rollout'] = DataLoader(
            rollout_validation, batch_size=batch_size, collate_fn=collate_fn,
            generator=torch.Generator().manual_seed(cfg.r_seed + 2),
        )

    cfg.policy.sequence_length = 16
    # Define optimizer and loss function
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    
    # Add linear learning rate scheduler that decays to 0 over training
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, 
        start_factor=1.0,  # Start at full learning rate
        end_factor=0.01,    # End at 0 learning rate
        total_iters=max(1, cfg.world_model.num_epochs)
    )
    completed_epochs = 0
    if training_state is not None:
        optimizer.load_state_dict(training_state['optimizer'])
        completed_epochs = training_state['completed_epochs']
        if resume_cfg.continue_learning_schedule:
            scheduler.load_state_dict(training_state['scheduler'])
        else:
            for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
                group['lr'] = lr
                group['initial_lr'] = lr
        del training_state

    # We will train in multiple phases. First train the policy with behavior cloning 
    # then freeze the policy once fully trained. Using a fixed/trained policy to initialize CEM 
    # at each evaluation makes changes across epochs easier to attribute to the world model.
    
    # Phase 1: behavior cloning
    best_policy_epoch = None
    best_policy_val_loss = math.inf
    if cfg.use_policy.enable and cfg.use_policy.train_policy:
        cache_images = getattr(cfg.use_policy, 'cache_image_embeddings', False)
        if cache_images and model_type.lower() != 'dreamer':
            raise ValueError('use_policy.cache_image_embeddings requires a Dreamer world model')
        
        @torch.no_grad()
        def policy_embeddings(images, text_goals):
            images = images.to(device, non_blocking=True)
            img_embed = images if cache_images else model.encode_images(
                model_wrapper.preprocess_dataset_images(images))
            goal_embed = None
            if cfg.world_model.use_text_goal:
                goal_embed = model.encode_text_goal(text_goals, tokenizer=model.tokenizer, text_model=model.text_model)
            return dict(img_embed=img_embed, goal_embed=goal_embed)

        model.eval()
        policy_train_loader, policy_val_loader = train_loader, val_loader
        if cache_images:
            policy_train_loader = cache_policy_image_embeddings(train_loader, model_wrapper, device)
            policy_val_loader = cache_policy_image_embeddings(val_loader, model_wrapper, device)
        for epoch in range(cfg.use_policy.num_epochs):
            planner.policy.train()
            train_loss_sum = 0.0
            train_transitions = 0
            policy_sums, policy_counts = {}, {}

            for batch_num,batch in enumerate(policy_train_loader):
                images, actions, rewards, dones, poses, mask = batch[:6]
                embeddings = policy_embeddings(images, batch[6]) if model_type.lower() == 'dreamer' else {}

                actions = actions.to(device, non_blocking=True)
                poses = poses.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)

                poses = model.encode_pose(poses)
                actions = model.encode_action(actions)

                train_loss = planner.update(
                    poses, actions, mask, **embeddings,
                    step_optimizer=(batch_num == len(policy_train_loader) - 1),
                )
                num_transitions = int(mask.sum().item())
                train_loss_sum += train_loss.item() * num_transitions
                train_transitions += num_transitions
                record_metrics(
                    policy_sums, policy_counts, planner.last_metrics,
                    {name: planner.last_metric_weights.get(name, num_transitions)
                     for name in planner.last_metrics},
                )

            metrics = {
                'seed': cfg.r_seed,
                'policy_epoch': epoch + 1,
                'train_loss': train_loss_sum / train_transitions,
                'policy/train_transitions': train_transitions,
                'policy_learning_rate': planner.scheduler.get_last_lr()[0],
            }
            metrics.update({f'policy/train_{name}': value / policy_counts[name]
                            for name, value in policy_sums.items()})

            if epoch % cfg.eval_interval == 0:
                planner.policy.eval()
                val_loss_sum = 0.0
                val_transitions = 0
                val_sums, val_counts = {}, {}

                for batch_num,batch in enumerate(policy_val_loader):
                    images, actions, rewards, dones, poses, mask = batch[:6]
                    actions = actions.to(device, non_blocking=True)
                    poses = poses.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)

                    poses = model.encode_pose(poses)
                    actions = model.encode_action(actions)

                    num_transitions = int(mask.sum().item())
                    if num_transitions == 0:
                        continue
                    if model_type.lower() == 'dreamer':
                        embeddings = policy_embeddings(images, batch[6])
                        val_loss = planner.evaluate_policy(poses, actions, mask, **embeddings)
                    else:
                        val_loss = planner.evaluate_policy(poses[mask], actions[mask])
                    val_loss_sum += val_loss.item() * num_transitions
                    val_transitions += num_transitions
                    record_metrics(
                        val_sums, val_counts, planner.last_metrics,
                        {name: planner.last_metric_weights.get(name, num_transitions)
                         for name in planner.last_metrics},
                    )

                epoch_val_loss = val_loss_sum / val_transitions
                metrics['val_loss'] = epoch_val_loss
                metrics['policy/val_transitions'] = val_transitions
                metrics.update({f'policy/val_{name}': value / val_counts[name]
                                for name, value in val_sums.items()})
                if math.isfinite(epoch_val_loss) and epoch_val_loss < best_policy_val_loss:
                    torch.save(planner.policy.state_dict(), 'policy.pth.tmp')
                    os.replace('policy.pth.tmp', 'policy.pth')
                    best_policy_epoch = epoch + 1
                    best_policy_val_loss = epoch_val_loss

            log_metrics(metrics, wandb)

        if cfg.use_policy.num_epochs > 0 and best_policy_epoch is None:
            raise RuntimeError('Policy training produced no finite validation loss')
        del policy_train_loader, policy_val_loader

    # We stop maintaining compute graph for policy since trained already
    if cfg.use_policy.enable:
        planner.policy.eval()
        planner.policy.requires_grad_(False)
        if best_policy_epoch is None:
            torch.save(planner.policy.state_dict(), 'policy.pth')
        else:
            planner.policy.load_state_dict(torch.load('policy.pth', map_location=device, weights_only=True))
            run_metadata['policy_selection'] = {'epoch': best_policy_epoch, 'val_loss': best_policy_val_loss}
        run_metadata['checkpoints']['policy'] = checkpoint_id('policy.pth')
        with open('run_metadata.json', 'w') as handle:
            json.dump(run_metadata, handle, indent=2)

    # Phase 2: World model training loop
    tokenizer = getattr(model, 'tokenizer', None)
    text_model = getattr(model, 'text_model', None)
    if not cfg.world_model.train_model or cfg.world_model.num_epochs == 0:
        model.eval()
        eval_libero(planner, device, cfg, log_dir='./', wandb=wandb,
                    tokenizer=tokenizer, text_model=text_model,
                    checkpoint_ids=run_metadata['checkpoints'], collect_observations=False)
        return

    video_interval = getattr(cfg.sim, 'video_interval', None)
    video_milestones = ()
    if video_interval == 'milestones':
        video_milestones = (0, (cfg.world_model.num_epochs - 1) // 2)
        video_interval = 0
    reconstruction_interval = getattr(cfg.world_model, 'reconstruction_interval', 0)
    is_simple_model = model_type.lower() == 'simple'
    with TrainingCheckpoint(
        model, optimizer, scheduler, completed_epochs,
        enabled=getattr(cfg, 'save_on_interrupt', False),
    ) as checkpoint:
        for run_epoch in range(cfg.world_model.num_epochs):
            epoch = completed_epochs + run_epoch
            model.train()
            if text_model is not None:
                text_model.eval()
            optimizer.zero_grad(set_to_none=True)
            loss_sums = {}
            loss_counts = {}
            dreamer_loss_sums = None
            loss_weight = 0
            batch_counter = 0

            for batch in train_loader:
                images, actions, rewards, dones, poses, mask = batch[:6]

                # Count valid targets while the mask is on the CPU.
                valid_targets = (mask[:, :-1] & mask[:, 1:]) if is_simple_model else mask
                batch_weight = int(valid_targets.sum())
                if batch_weight == 0:
                    continue

                if images is not None:
                    images = images.to(device, non_blocking=True)
                actions = actions.to(device, non_blocking=True)
                rewards = rewards.to(device, non_blocking=True)
                dones = dones.to(device, non_blocking=True)
                poses = poses.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)

                poses = model.encode_pose(poses)
                actions = model.encode_action(actions)
                if images is not None:
                    images = model_wrapper.preprocess_dataset_images(images)

                output = model_wrapper.forward_pass(images, poses, actions, mask, batch[6] if len(batch) > 6 else None)
                losses = model_wrapper.compute_loss(output, images, rewards, dones, poses, actions, mask)
                if not isinstance(losses, dict):
                    losses = {'total_loss': losses}
                batch_loss = losses['total_loss']
                (batch_loss * batch_weight).backward()
                loss_weight += batch_weight
                batch_counter += 1

                progress = f'Epoch [{epoch+1}/{completed_epochs + cfg.world_model.num_epochs}], Batch [{batch_counter}/{len(train_loader)}]'
                if is_simple_model:
                    record_metrics(loss_sums, loss_counts, losses, model_wrapper.loss_counts)
                    progress += f', Loss: {batch_loss.item():.4f}'
                else:
                    if dreamer_loss_sums is None:
                        dreamer_loss_names = tuple(losses)
                        dreamer_loss_sums = batch_loss.new_zeros(len(dreamer_loss_names), dtype=torch.float64)
                    values = torch.stack([losses[name].detach() for name in dreamer_loss_names])
                    dreamer_loss_sums.add_(values, alpha=batch_weight)
                print(progress)

            if loss_weight == 0:
                raise ValueError("World-model training epoch has no valid targets")
            if not is_simple_model:
                averages = (dreamer_loss_sums / loss_weight).cpu().tolist()
                if not all(math.isfinite(value) for value in averages):
                    raise FloatingPointError(f"Non-finite Dreamer training loss at epoch {epoch + 1}")
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(loss_weight)
            checkpoint.step()
            optimizer.zero_grad(set_to_none=True)

            if is_simple_model:
                metrics = {f'world_model/{name}': value / loss_counts[name] for name, value in loss_sums.items()}
                metrics['world_model/pose_count'] = loss_counts['pose_loss']
                metrics['world_model/reward_count'] = loss_counts['reward_loss']
            else:
                metrics = {f'world_model/{name}': value for name, value in zip(dreamer_loss_names, averages)}
            metrics['seed'] = cfg.r_seed
            metrics['world_model/epoch'] = epoch + 1
            metrics['world_model/learning_rate'] = scheduler.get_last_lr()[0]
            final_epoch = run_epoch == cfg.world_model.num_epochs - 1
            validate = run_epoch % cfg.eval_interval == 0 or (freeze_rollout_mix and final_epoch)
            save_preview = (model_type.lower() == 'dreamer' and reconstruction_interval > 0
                            and (run_epoch % reconstruction_interval == 0 or final_epoch))
            if validate or save_preview:
                model.eval()
                with torch.no_grad():
                    for prefix, loader in validation_loaders.items():
                        if not validate and (prefix != 'val' or not save_preview):
                            continue
                        val_sums, val_counts = {}, {}
                        for batch in loader:
                            images, actions, rewards, dones, poses, mask = batch[:6]
                            if images is not None:
                                images = model_wrapper.preprocess_dataset_images(images.to(device, non_blocking=True))
                            actions, rewards, dones, poses, mask = (
                                tensor.to(device, non_blocking=True)
                                for tensor in (actions, rewards, dones, poses, mask)
                            )
                            poses, actions = model.encode_pose(poses), model.encode_action(actions)
                            output = model_wrapper.forward_pass(images, poses, actions, mask, batch[6] if len(batch) > 6 else None)
                            if prefix == 'val' and save_preview:
                                if model_wrapper.save_reconstructions(images, output['reconstructions'], mask, epoch + 1):
                                    save_preview = False
                            if not validate:
                                if not save_preview:
                                    break
                                continue
                            losses = model_wrapper.compute_loss(output, images, rewards, dones, poses, actions, mask)
                            if not isinstance(losses, dict):
                                losses = {'total_loss': losses}
                            weights = model_wrapper.loss_counts if model_type.lower() == 'simple' else int(mask.sum().item())
                            record_metrics(val_sums, val_counts, losses, weights)
                        if not validate:
                            continue
                        if not is_simple_model and not all(math.isfinite(value) for value in val_sums.values()):
                            raise FloatingPointError(f"Non-finite Dreamer {prefix} loss at epoch {epoch + 1}")
                        metrics.update({f'world_model/{prefix}_{name}': value / val_counts[name]
                                        for name, value in val_sums.items()})
                        if model_type.lower() == 'simple':
                            metrics[f'world_model/{prefix}_pose_count'] = val_counts['pose_loss']
                            metrics[f'world_model/{prefix}_reward_count'] = val_counts['reward_loss']
            log_metrics(metrics, wandb)
            print(f'Learning rate after epoch {epoch+1}: {scheduler.get_last_lr()[0]:.6f}')

            if final_epoch:
                checkpoint.save()

            scheduled_eval = run_epoch % cfg.eval_vid_iters == 0 or final_epoch
            video_milestone = run_epoch in video_milestones
            if scheduled_eval or video_milestone:
                save_videos = (
                    video_milestone or final_epoch or video_interval is None
                    or (video_interval > 0 and run_epoch % video_interval == 0)
                )
                model.eval()
                torch.save(model.state_dict(), f'model_epoch_{epoch+1}_batch_{batch_counter}.pth', pickle_module=dill)
                torch.save(model.state_dict(), 'miniGRP.pth', pickle_module=dill)
                run_metadata['checkpoints']['world_model'] = checkpoint_id(
                    f'model_epoch_{epoch+1}_batch_{batch_counter}.pth')
                with open('run_metadata.json', 'w') as handle:
                    json.dump(run_metadata, handle, indent=2)
                print("[info] Starting evaluation on LIBERO tasks...")
                collect_rollouts = online_collection and scheduled_eval
                data = eval_libero(planner, device, cfg, iter_=epoch, log_dir="./",
                                   tokenizer=tokenizer, text_model=text_model,
                                   wandb=wandb, checkpoint_ids=run_metadata['checkpoints'],
                                   collect_observations=include_images and collect_rollouts,
                                   collect_infos=False, save_videos=save_videos)
                if collect_rollouts:
                    # Add simulator evaluation rollouts to the training buffer.
                    task_suite = benchmark.get_benchmark_dict()[cfg.sim.task_set]()
                    for traj in data['traj']:
                        dones = np.zeros_like(traj['rewards'])
                        if traj['success'] and dones.size:
                            dones[-1] = 1

                        observations = None
                        if include_images:
                            # Store in the demo orientation so shared preprocessing restores the simulator view.
                            observations = np.flip(np.asarray(traj.pop('observations')), axis=-2).copy()

                        dataset.add_trajectory(observations, np.array(traj['actions']),
                                               np.array(traj['rewards']), dones, np.array(traj['poses']),
                                               text_goal=task_suite.get_task(traj['task_id']).language)
                    print(f"[info] Added evaluation rollouts to buffer. Current buffer size: {len(dataset)}")
                del data

if __name__ == '__main__':
    my_main()
