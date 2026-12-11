
import dill
import h5py
import numpy as np
import torch
import random
from contextlib import closing, contextmanager
from pathlib import Path
from time import perf_counter
from robosuite.utils.transform_utils import quat2axisangle


@contextmanager
def preserve_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=None if torch.cuda.is_available() else []):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def pose_from_observation(info):
    return np.concatenate((
        info["robot0_eef_pos"],
        quat2axisangle(info["robot0_eef_quat"].copy()),
        [info["robot0_gripper_qpos"][0]],
    )).astype(np.float32)


@preserve_rng()
@torch.no_grad()
def collect_libero_pose_rollouts(planner, cfg, train_steps):
    """Collect once from the initial planner, with separate benchmark resets for validation."""
    from libero.libero import benchmark
    from libero.libero.envs import DenseRewardEnv
    from libero.libero.utils import get_libero_path

    if len(cfg.sim.eval_tasks) != 1:
        raise ValueError("Frozen rollout collection requires a single sim.eval_tasks entry")
    if cfg.sim.libero_init_state_hf_repo or cfg.sim.libero_init_state_file:
        raise ValueError("Frozen rollout collection uses the bundled LIBERO initial states")
    warmup_steps = getattr(cfg.sim, 'warmup_steps', 0)
    if train_steps <= 0 or cfg.sim.episode_length < 2 or warmup_steps < 0:
        raise ValueError("Frozen rollout collection needs demonstration steps, episode_length >= 2, and nonnegative warmup_steps")

    task_id = cfg.sim.eval_tasks[0]
    suite = benchmark.get_benchmark_dict()[cfg.sim.task_set]()
    task = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    validation_count = cfg.sim.eval_episodes
    if not 0 < validation_count < len(init_states):
        raise ValueError("sim.eval_episodes must leave at least one bundled reset for both validation and training")
    task_file = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file

    def collect_episode(env, init_id, limit, repeat=0):
        seed = cfg.sim.seed + 10000 * task_id + init_id + 1000000 * repeat
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env.seed(seed)
        env.reset()
        observation = env.set_init_state(init_states[init_id])
        for _ in range(warmup_steps):
            observation, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        planner.reset()

        actions, rewards, dones, poses = [], [], [], []
        for _ in range(limit):
            pose = pose_from_observation(observation)
            pose_tensor = torch.as_tensor(pose, device=cfg.device).unsqueeze(0)
            sequence, _ = planner.plan({'pose': planner.encode_pose(pose_tensor)})
            action = planner.decode_action(sequence[0]).cpu().numpy()
            observation, reward, done, _ = env.step(action.tolist())
            finished = bool(done or env.check_success())
            actions.append(action)
            rewards.append(reward)
            dones.append(finished)
            poses.append(pose)
            if finished:
                break
        return (None, *(torch.as_tensor(np.asarray(values), dtype=torch.float32)
                        for values in (actions, rewards, dones, poses)))

    training, training_ids = [], []
    validation_ids = list(range(validation_count))
    remaining = train_steps
    print(f"[info] Collecting {validation_count} fixed validation rollouts and {train_steps} training steps for Task {task_id}",
          flush=True)
    with closing(DenseRewardEnv(bddl_file_name=str(task_file), use_camera_obs=False)) as env:
        validation = [collect_episode(env, init_id, cfg.sim.episode_length) for init_id in validation_ids]
        train_reset_count = len(init_states) - validation_count
        while remaining:
            repeat, offset = divmod(len(training), train_reset_count)
            init_id = validation_count + offset
            episode = collect_episode(env, init_id, min(remaining, cfg.sim.episode_length), repeat)
            training.append(episode)
            training_ids.append(init_id)
            remaining -= len(episode[1])
            print(f"[info] Frozen Task {task_id} rollouts: {train_steps - remaining}/{train_steps} steps", flush=True)

    return training, validation, {
        'task_id': task_id,
        'train_init_state_ids': training_ids,
        'validation_init_state_ids': validation_ids,
    }


def get_text_tokens(cfg, tokenizer, text_model, goal, model=None):
    """
    Get the text tokens/embeddings for the goal.
    If a `model` with `encode_text_goal` is provided, use it so callers don't need a buffer.
    """
    if model is not None:
        return model.encode_text_goal(goal, tokenizer=tokenizer, text_model=text_model)
    # fallback to legacy behaviour
    if cfg.dataset.encode_with_t5:
        goal_ = np.zeros((cfg.max_block_size, cfg.n_embd), dtype=np.float32)
        input_ids = tokenizer(goal, return_tensors="pt").input_ids
        goal_t = text_model.encoder(input_ids).last_hidden_state.detach().cpu().numpy() ## Get the goal embedding
        goal_[:len(goal_t[0]), :] = goal_t[0][:cfg.max_block_size] ## Overwrite just the zeros up to the size of this vector, smaller vectors will have < max_block_size
    else:
        goal_ = " " * cfg.max_block_size
        goal_ = goal[:cfg.max_block_size] + goal_[len(goal):cfg.max_block_size]
        # legacy buffer-based encoding is not available here
        raise RuntimeError("Text encoding without model requires a buffer; pass model into get_text_tokens")
    return np.expand_dims(goal_, axis=0)

def get_blocked_mask(cfg, targets=None, T=0):
    ## Compute blocked masks
    c=192 ## Number of patches/channels in the image
    mask = torch.ones((1 + (c * cfg.policy.obs_stacking) + T + c, ), device=cfg.device) ## (1, T)
    if targets is None:
        pass
    elif (torch.rand(1)[0] > 0.66):  
        mask[1 + (c * cfg.policy.obs_stacking): 1 + (c * cfg.policy.obs_stacking) + T] = torch.zeros((1,T), device=cfg.device) ## Mask goal string
    elif (torch.rand(1)[0] > 0.33):
        mask[1 + (c * cfg.policy.obs_stacking) + T: 1 + (c * cfg.policy.obs_stacking) + T + c] = torch.zeros((1,c), device=cfg.device) ## Mask goal image

def eval_model_in_sim(cfg, model, device, log_dir, env, env_unwrapped,
                      wandb, iter_, tokenizer=None, text_model=None):
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    print("Evaluating model in sim environment")
    from collections import deque
    from einops import rearrange

    rewards = []
    for j in range(cfg.sim.eval_episodes): ## Better to eval over a few different goal configurations
        obs, reset_info = env.reset()
        obs_ = get_image_from_maniskill2_obs_dict(env_unwrapped, obs)[:,:,:3]
        obs_hist = deque(maxlen=cfg.policy.obs_stacking)
        last_action = np.zeros(cfg.action_dim)  # Track last action taken
        for _ in range(cfg.policy.obs_stacking):
            obs_hist.append(obs_)
        instruction = env_unwrapped.get_language_instruction()
        # print("Reset info", reset_info)
        print("Instruction", instruction)
        frames = []
        obs_list = []
        poses_list = []
        actions_list = []
        done, truncated, timeLimit, t = False, False, 100, 0
        txt_goal = get_text_tokens(cfg, tokenizer, text_model, instruction, model=model)
        # obs_hist.append(image) ## Add the new observation to the history buffer
        while not (done or truncated or (t > timeLimit)):
            # action[:3]: delta xyz; action[3:6]: delta rotation in axis-angle representation;
            # action[6:7]: gripper (the meaning of open / close depends on robot URDF)
            # obs = [obs_["image"] for obs_ in obs] # obs is a list of dicts
            image = np.stack(obs_hist, axis=-1)  # stack along the last dimension
            image = rearrange(image, 'h w c t -> h w (c t)')  # add batch dimension

            obs_state = torch.tensor(model.preprocess_state(image), dtype=torch.float32)
            goal_state = torch.tensor(model.preprocess_goal_image(image[:,:,:3]), dtype=torch.float32)
            
            # Prepare last_action tensor if available
            last_action_tensor = None
            if last_action is not None:
                last_action_tensor = torch.tensor(last_action[:cfg.action_dim], dtype=torch.float32).unsqueeze(0).to(device)
            
            action, loss = model.forward(torch.tensor(obs_state.unsqueeze(0), dtype=torch.float32).to(device)
                                ,torch.tensor(txt_goal).to(device)
                                ,torch.tensor(goal_state.unsqueeze(0), dtype=torch.float32).to(device),
                                mask_=True, ## Masks goal image
                                pose=torch.tensor([[obs["extra"]["tcp_pose"]]], dtype=torch.float32).to(device),
                                last_action=last_action_tensor,
                                )

            action = model.decode_action(action[0]).cpu().detach().numpy() ## Add in the gripper close action
            last_action = action.copy()  # Store for next iteration
            ## If the actions are stacked into a longer vector execute the sequence of actions
            for step_ in range(cfg.policy.action_stacking):
                act_ = action[cfg.action_dim*step_:(cfg.action_dim*(step_+1))]
                obs, reward, done, truncated, info = env.step(act_)
                image = get_image_from_maniskill2_obs_dict(env_unwrapped, obs)
                image = image[:,:,:3] ## Remove last dimension of image color
                # Store the original image for video before stacking/processing
                frames.append(image)
                obs_list.append(obs)
                poses_list.append(obs["extra"]["tcp_pose"])
                actions_list.append(act_)
                reward = -(np.linalg.norm(info["eof_to_obj1_diff"]) + np.linalg.norm(info["eof_to_obj1_diff"])) ## Use a shaped reward as distance between gripper and objects
                rewards.append(reward)
                t=t+1   
                if done or truncated:
                    break
        
    
    episode_stats = info.get('episode_stats', {})
    episode_stats['rewards'] = np.mean(rewards)
    episode_stats['observations'] = obs_list
    episode_stats['poses'] = poses_list
    episode_stats['actions'] = actions_list
    # print("Episode stats", episode_stats)
    print(f"avg reward {np.mean(episode_stats['rewards']):.8f}")
    if not cfg.testing:
        wandb.log({"avg reward": np.mean(rewards)})
    
    import os
    path_ = os.path.join(log_dir, f"simple-env-{iter_}.mp4")
    import imageio
    imageio.mimsave(path_, frames, fps=20)
    episode_stats['video_url'] = path_

    if not cfg.testing:
        try:
            wandb.log({"example": wandb.Video(path_)})
        except Exception as e:
            print(f"Warning: failed to log video to wandb: {e}")

    return episode_stats

import gymnasium as gym
# --- History Stacking Wrapper ---
class DictWrapper(gym.ObservationWrapper):
    # from gymnasium.spaces import Box
    """
    A wrapper that grabs the observation from a specific key in the dictionary.
    """
    def __init__(self, env, obs_key=""):
        # gym.Wrapper.__init__(self, env)
        self.env = env
        self.observation_space = gym.spaces.Box( 
            low=0,
            high=255,
            shape=(256,256,3),  # Assuming the observation is an image of size 256x256 with 3 color channels
            dtype=np.uint8)
        self._obs_key = obs_key

    def observation(self, observation):
        """
        This method is called by the gym.ObservationWrapper after the environment's
        step or reset methods return an observation.
        """
        # Add the new observation to the history buffer
        return observation[self._obs_key]
    
    def step(self, action):
        """
        Step the environment and return the observation from the specified key.
        """
        obs, reward, done, info = self.env.step(action) ## LIBERO does not return truncated
        return obs[self._obs_key][::-1, :, :], reward, done, False, obs ## Not sure why the image was upside down.

    def reset(self, **kwargs):
        """
        Reset the environment and return the observation from the specified key.
        """
        obs = self.env.reset()
        if kwargs.get('options') and 'init_state' in kwargs['options']:
            obs = self.env.set_init_state(kwargs['options']['init_state'])
        return obs[self._obs_key][::-1, :, :], obs

@preserve_rng()
def eval_libero(model, device, cfg, iter_=0, log_dir="./",
                tokenizer=None, text_model=None, wandb=None, checkpoint_ids=None, *,
                collect_observations=True, collect_infos=True, save_videos=True,
                init_state_indices=None):
        # cfg, model, device, log_dir, env, env_unwrapped, buffer,
        #               wandb, iter_, tokenizer=None, text_model=None):
    
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv, DenseRewardEnv
    import os
    from libero.libero.utils import get_libero_path
    try:
        from gymnasium.wrappers import FrameStackObservation
    except ImportError:
        from gymnasium.wrappers import FrameStack as FrameStackObservation
    from einops import rearrange
    import cv2

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite_name = cfg.sim.task_set # can also choose libero_spatial, libero_object, etc.
    task_suite = benchmark_dict[task_suite_name]()
    
    # Load initial states and goal images from Hugging Face dataset if provided
    init_states_dataset = None
    if hasattr(cfg.sim, 'libero_init_state_hf_repo') and cfg.sim.libero_init_state_hf_repo:
        print(f"Loading initial states from Hugging Face: {cfg.sim.libero_init_state_hf_repo}")
        from datasets import load_dataset
        init_states_dataset = load_dataset(cfg.sim.libero_init_state_hf_repo, split='train')
        print(f"Loaded dataset with {len(init_states_dataset)} entries")
    elif hasattr(cfg.sim, 'libero_init_state_file') and cfg.sim.libero_init_state_file:
        print(f"Loading initial states from HDF5: {cfg.sim.libero_init_state_file}")
        init_states_dataset = h5py.File(hydra.utils.get_original_cwd()+cfg.sim.libero_init_state_file, 'r')

    trajectory_data = []
    # retrieve a specific task
    tasks = cfg.sim.eval_tasks
    warmup_steps = getattr(cfg.sim, 'warmup_steps', 0)
    if warmup_steps < 0:
        raise ValueError('sim.warmup_steps must be nonnegative')
    for task_run, task_id in enumerate(tasks):
        task = task_suite.get_task(task_id)
        task_name = task.name
        instruction = task.language
        task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        print(f"[info] retrieving task {task_id} from suite {task_suite_name}, the " + \
            f"language instruction is {instruction}, and the bddl file is {task_bddl_file}")

        # step over the environment
        env_args = {
            "bddl_file_name": task_bddl_file,
            "camera_heights": 256,
            "camera_widths": 256
        }
        env = DenseRewardEnv(**env_args) # env = OffScreenRenderEnv(**env_args)
        
        # Load initial states from dataset if available, otherwise use default
        task_description = instruction.replace(" ", "_")
        task_demos = None
        if init_states_dataset is not None:
            task_demos = [item for item in init_states_dataset if item.get('task_description') == task_description]
            num_init_states = len(task_demos)
            if num_init_states > 0:
                print(f"Loaded {num_init_states} initial states from HF dataset for task: {task_description}")
            else:
                init_states = task_suite.get_task_init_states(task_id)
                num_init_states = len(init_states)
                print(f"Using default initial states for task: {task_description}")
        else:
            init_states = task_suite.get_task_init_states(task_id) # for benchmarking purpose, we fix the a set of initial states
            num_init_states = len(init_states)
            print(f"Using default initial states for task: {task_description}")
        
        state_indices = (range(min(cfg.sim.eval_episodes, num_init_states))
                         if init_state_indices is None else init_state_indices)
        for init_state_id in state_indices:
            if not 0 <= init_state_id < num_init_states:
                raise ValueError(f'Initial state {init_state_id} is unavailable for task {task_id}')
            episode_seed = cfg.sim.seed + 10000 * task_id + init_state_id
            random.seed(episode_seed)
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)
            env.seed(episode_seed)
            # Load init_state and goal_img from dataset or use default
            if init_states_dataset is not None:
                # Hugging Face dataset format
                if task_demos and init_state_id < len(task_demos):
                    demo = task_demos[init_state_id]
                    init_state = np.array(demo['init_state'])
                    goal_img = np.array(demo['goal_img']) if 'goal_img' in demo and demo['goal_img'] is not None else None
                    print(f"Loaded init_state and goal_img from HF dataset for demo {init_state_id}")
                else:
                    init_state = init_states[init_state_id]
                    goal_img = None
            else:
                init_state = init_states[init_state_id]
                goal_img = None
            
            env_ = FrameStackObservation(DictWrapper(env, obs_key="agentview_image"), cfg.policy.obs_stacking) ## Stacking the observations
            obs, info = env_.reset(options={'init_state': init_state})
            for _ in range(warmup_steps):
                obs, _, _, _, info = env_.step([0, 0, 0, 0, 0, 0, -1])
            obs = np.asarray(obs)
            model.reset()

            mask = get_blocked_mask(cfg, targets=None, T=0) ## Get the blocked mask
            
            txt_goal = get_text_tokens(cfg, tokenizer, text_model, instruction, model=model)
            
            # Use goal image from HDF5 if available, otherwise use first observation
            if goal_img is not None:
                image_goal = goal_img
                print(f"Using goal image from HDF5, shape: {image_goal.shape}")
            else:
                image_goal = obs.reshape((256, 256, 3*cfg.policy.obs_stacking))[:,:,:3]
                print("Using first observation as goal image")
            frames = [obs[-1].copy()] if save_videos else None
            rewards = []
            infos = [] if collect_observations and collect_infos else None
            obs_list = [] if collect_observations else None
            poses_list = []
            actions_list = []
            planning_times_ms = []
            planning_metrics = []
            success = False
            last_action = np.zeros(cfg.action_dim)  # Track last action taken
            done, truncated, timeLimit, t = False, False, cfg.sim.episode_length, 0

            while not (done or truncated or success or t >= timeLimit):
                # obs = obs.reshape((128, 128, 3*cfg.policy.obs_stacking)) ## Assuming the observation is an image of size 128x128 with 3 color channels  
                obs = rearrange(np.asarray(obs), 't h w c -> h w (t c)', c=3, t=cfg.policy.obs_stacking) ## Rearranging the image to have the stacked history in the last channel dimension
                # image = obs[:,:,:3] ## Remove the last dimension of the image color
                obs_state = model.preprocess_state(obs)
                goal_state = model.preprocess_goal_image(image_goal)
                pose_ = model.encode_pose(torch.as_tensor(
                    pose_from_observation(info), dtype=torch.float32, device=device,
                ).unsqueeze(0))
 
                # Prepare last_action tensor if available  
                last_action_tensor = None
                if last_action is not None:
                    last_action_tensor = model.encode_action(torch.tensor([[last_action[:cfg.action_dim]]], dtype=torch.float32)).to(device)
                
                if torch.device(device).type == 'cuda':
                    torch.cuda.synchronize(device)
                planning_start = perf_counter()
                with torch.no_grad():
                    out = model.forward(
                        observations=torch.tensor(np.array([[obs_state]])).to(device),
                        text_goal=torch.tensor(txt_goal).to(device),
                        goal_image=torch.tensor(np.array([goal_state])).to(device),
                        mask_=True,
                        pose=pose_,
                        prev_actions=last_action_tensor,
                    )
                if torch.device(device).type == 'cuda':
                    torch.cuda.synchronize(device)
                planning_times_ms.append((perf_counter() - planning_start) * 1000)
                if out.get('planning_metrics'):
                    planning_metrics.append({'step': t, **out['planning_metrics'][0]})

                action = model.decode_action(out['actions'][0]).cpu().detach().numpy()
                last_action = action.copy()  # Store for next iteration 
                ## If the actions are stacked into a longer vector execute the sequence of actions
                for step_ in range(cfg.policy.action_stacking):
                    act_ = action[cfg.action_dim*step_:(cfg.action_dim*(step_+1))]
                    pose_data = pose_from_observation(info)
                    if obs_list is not None:
                        obs_list.append(cv2.resize(obs, (64, 64)))

                    obs, reward, done, truncated, info = env_.step(act_)
                    success = success or bool(env.check_success())
                    # Include each action's outcome, including the terminal frame.
                    if frames is not None:
                        frames.append(np.asarray(obs)[-1].copy())
                    poses_list.append(pose_data)
                    actions_list.append(act_)
                    # reward = -(np.linalg.norm(info["eof_to_obj1_diff"]) + np.linalg.norm(info["eof_to_obj1_diff"])) ## Use a shaped reward as distance between gripper and objects
                    rewards.append(reward)
                    if infos is not None:
                        infos.append(info)
                    t=t+1   
                    # print(f"Step {t}, reward: {reward:.4f}, done: {done}, truncated: {truncated}")
                    if done or truncated or success or t >= timeLimit:
                        print(f"Episode finished after {t} timesteps; success={success}")
                        break
                if done:
                    break
            
            path_ = None
            if frames:
                import imageio
                path_ = os.path.join(log_dir, f"libero-{iter_}-task-id-{task_id}-run-{task_run}-init-id-{init_state_id}.mp4")
                imageio.mimsave(path_, frames, fps=20)
            trajectory_data.append({
                'task_id': task_id,
                'task_run': task_run,
                'task_name': task_name,
                'instruction': instruction,
                'init_state_id': init_state_id,
                'seed': episode_seed,
                'video_url': path_,
                'rewards': rewards,
                'infos': infos,
                'observations': obs_list,
                'poses': poses_list,
                'actions': actions_list,
                'success': success,
                'planning_times_ms': planning_times_ms,
                'planning_metrics': planning_metrics,
            })
        env.close()
    if not trajectory_data:
        raise ValueError('Evaluation requires at least one episode and initial state')
    episode_stats = info.get('episode_stats', {})
    episode_stats['rewards'] = np.mean([np.mean(traj['rewards']) for traj in trajectory_data])
    episode_stats['video_url'] = path_
    episode_stats['traj'] = trajectory_data
    episode_stats['success_rate'] = float(np.mean([traj['success'] for traj in trajectory_data]))
    episode_stats['planning_time_ms'] = float(np.mean([
        duration for traj in trajectory_data for duration in traj['planning_times_ms']
    ]))
    plan_records = [record for traj in trajectory_data for record in traj['planning_metrics']]
    episode_stats['planning_metrics'] = {
        name: float(np.mean([record[name] for record in plan_records]))
        for name in plan_records[0] if name != 'step'
    } if plan_records else {}
    import json
    with open(os.path.join(log_dir, f'evaluation_results_{iter_}.json'), 'w') as handle:
        json.dump({
            'experiment': cfg.experiment.name, 'training_seed': cfg.r_seed,
            'evaluation_seed': cfg.sim.seed, 'checkpoint_ids': checkpoint_ids or {},
            'warmup_steps': warmup_steps,
            'success_rate': episode_stats['success_rate'],
            'planning_time_ms': episode_stats['planning_time_ms'],
            'episodes': [{
                'task_id': int(traj['task_id']), 'init_state_id': traj['init_state_id'],
                'task_run': traj['task_run'], 'task_name': traj['task_name'],
                'instruction': traj['instruction'],
                'success': traj['success'], 'return': float(np.sum(traj['rewards'])),
                'length': len(traj['actions']), 'planning_times_ms': traj['planning_times_ms'],
                'seed': traj['seed'], 'video_url': traj['video_url'],
                'planning_metrics': traj['planning_metrics'],
            } for traj in trajectory_data],
        }, handle, indent=2)
    print(f"avg reward {np.mean([np.mean(traj['rewards']) for traj in trajectory_data]):.8f}")
    if wandb is not None and not cfg.testing:
        metrics = {
            'eval/mean_reward': episode_stats['rewards'],
            'eval/success_rate': episode_stats['success_rate'],
            'eval/planning_time_ms': episode_stats['planning_time_ms'],
            **{f'eval/{name}': value for name, value in episode_stats['planning_metrics'].items()},
        }
        for traj in trajectory_data:
            key = (f'eval/task_{traj["task_id"]}/run_{traj["task_run"]}'
                   f'/init_{traj["init_state_id"]}')
            metrics.update({
                f'{key}/success': traj['success'],
                f'{key}/return': float(np.sum(traj['rewards'])),
                f'{key}/length': len(traj['actions']),
            })
            if traj['video_url'] is not None:
                caption = (f'Task {traj["task_id"]}, initial state {traj["init_state_id"]}: '
                           f'{traj["instruction"]}; success={traj["success"]}; '
                           f'{len(traj["actions"])} steps')
                metrics[f'{key}/video'] = wandb.Video(
                    traj['video_url'], format='mp4', caption=caption)
        wandb.log(metrics)
    
    # Close HDF5 file if it was opened
    if init_states_dataset is not None and isinstance(init_states_dataset, h5py.File):
        init_states_dataset.close()
        print("Closed HDF5 file")
    
    return episode_stats

import hydra
from omegaconf import DictConfig

@hydra.main(config_path="./conf", config_name="64pix-pose")
def my_main(cfg: DictConfig):
    import torch
    # ------------
    # Train and test splits
    # Loading data
    # create RLDS dataset builder
    log_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    cfg.dataset.load_dataset = "skip"
    # model = GRP(cfg)
    # model_ = torch.load("/home/gberseth/playground/mini_grp/miniGRP.pth")
    model_dir = hydra.utils.get_original_cwd()+"/mini-grp/miniGRP.pth"
    print ("Loading model from:", model_dir)
    if "dataset" == cfg.model.type:
        ## load the dataset
        from mini_shuffel_buffer import CircularBuffer
        from mock_grp_model import ReplayModel
        cfg.dataset.load_dataset = True
        model_ = ReplayModel(cfg)
        dataset_buffer = CircularBuffer(cfg.dataset.buffer_size, cfg, model=model_)
        model_.set_dataset(dataset_buffer)
    else:
        from grp_model import GRP
        model_ = torch.load(model_dir, pickle_module=dill)
    # model_._cgf = cfg

    tokenizer = None
    text_model = None
    if cfg.dataset.encode_with_t5: ## Load T5 model
        from transformers import T5Tokenizer, T5ForConditionalGeneration
        tokenizer = T5Tokenizer.from_pretrained(cfg.dataset.t5_version)
        text_model = T5ForConditionalGeneration.from_pretrained(cfg.dataset.t5_version)
    
    if "libero" in cfg.simEval:
        results = eval_libero(model_.to(cfg.device), device=cfg.device, cfg=cfg,
                          iter_=0, tokenizer=tokenizer, text_model=text_model, wandb=None,
                          log_dir=log_dir)
    if "simple_env" in cfg.simEval:
        import simpler_env
        task_name = "widowx_carrot_on_plate"  # @param ["google_robot_pick_coke_can", "google_robot_move_near", "google_robot_open_drawer", "google_robot_close_drawer", "widowx_spoon_on_towel", "widowx_carrot_on_plate", "widowx_stack_cube", "widowx_put_eggplant_in_basket"]
        if 'env' in locals():
            print("Closing existing env")
            env.close()
            del env
        env = simpler_env.make(task_name)
        env_unwrapped = env.env.env.env ## Updated gymnasium wrapper adds lots of wrappers.
        results = eval_model_in_sim(cfg, model_.to(cfg.device), device=cfg.device, log_dir=log_dir,
                                env=env, env_unwrapped=env_unwrapped,
                                wandb=None, iter_=0, tokenizer=tokenizer, text_model=text_model)
        print("results:", results)

    # cbuffer.save(cfg.dataset.to_name)


if __name__ == "__main__":
    results = my_main()
    print("results:", results)
