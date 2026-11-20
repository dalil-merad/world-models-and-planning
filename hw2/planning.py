from math import isfinite

from dreamerV3 import GRPBase, DreamerV3
from simple_world_model import SimpleWorldModel
import torch
import torch.nn as nn


class Planner(GRPBase):
    """
    Base class for planners. Defines the interface for planning algorithms.
    """
    def __init__(self, cfg=None):
        super(Planner, self).__init__(cfg)

    def update(self, states, actions):
        """
        Update the planner's internal model or policy based on collected states and actions.
        This method can be overridden by planners that learn from data (e.g., PolicyPlanner).
        
        Args:
            states: Tensor of shape (B, state_dim) containing collected states
            actions: Tensor of shape (B, action_dim) containing collected actions
        """
        pass  # Default implementation does nothing
    
    def plan(self, initial_state, return_best_sequence=True):
        """
        Plan action sequences given an initial state.
        
        Args:
            initial_state: Dictionary containing initial state information
            return_best_sequence: If True, returns the best action sequence; else returns action mean
            
        Returns:
            actions: Tensor of shape (horizon, action_dim) with the planned action sequence
            predicted_reward: Float value of the expected cumulative reward for the planned sequence
        """
        raise NotImplementedError("Plan method must be implemented by subclasses")

class CEMPlanner(Planner):
    """
    Cross-Entropy Method (CEM) planner for model-based planning.
    Samples action sequences and uses a world model to find high-reward plans.
    """
    def __init__(self, 
                 world_model,
                 action_dim,
                 cfg):
        """
        Initialize CEM planner.
        
        Args:
            world_model: World model (DreamerV3 or SimpleWorldModel) used for imagining future trajectories
            action_dim: Dimensionality of the action space
            cfg: Configuration object
        """
        # TODO: Part 1.3 - Initialize CEM planner
        ## Set up world model reference and determine if using DreamerV3 or SimpleWorldModel
        super().__init__(cfg)
        self.wm: DreamerV3|SimpleWorldModel = world_model
        self.cfg = cfg
        self.horizon = cfg.planner.horizon
        self.num_iter = cfg.planner.num_iterations
        self.num_samples = cfg.planner.num_samples
        self.num_elites = cfg.planner.num_elites
        self.action_dim = action_dim
        self.device = cfg.device
        self.model_type = str(cfg.world_model.type).lower()
        self.distrib_dim = self.horizon * self.action_dim
        self.use_prev_init = cfg.planner.initialize_prev
        self.initial_temperature = float(getattr(cfg.planner, "initial_temperature", 1.0))
        if not isfinite(self.initial_temperature) or self.initial_temperature <= 0:
            raise ValueError("planner.initial_temperature must be positive and finite")
        
        self.prev_mean = torch.zeros(size=(self.distrib_dim,), dtype=torch.float32, device=self.device)
        self.rssm_state = None
        if self.model_type not in {'dreamer','simple'}:
            raise ValueError(f"Unknown model_type: {self.model_type}. Choose 'dreamer' or 'simple'.")
    
    @torch.no_grad()
    def plan(self, initial_state, return_best_sequence=True, text_goal=None):
        """
        Plan action sequences using CEM to maximize predicted rewards.
        
        Args:
            initial_state: Dictionary containing initial state 
                          - For DreamerV3: {'h', 'z', 'z_probs'}
                          - For SimpleWorldModel: {'pose'}
            return_best_sequence: If True, returns best action sequence; else returns action mean
            
        Returns:
            best_actions: Tensor of shape (horizon, action_dim) with the best action sequence
            best_reward: Float value of the sum of predicted rewards for the best sequence
        """
        # TODO: Part 1.3 - Implement CEM planning algorithm
        ## Sample action sequences, evaluate with world model, select elites, update distribution
        
        # CEM fits an independent Gaussian to each action dimension.
        mean = self.prev_mean
        variance = torch.full_like(mean, self.initial_temperature)
        best_actions = mean.reshape(self.horizon, self.action_dim)
        initial_return = self._evaluate_sequences(
            initial_state, mean.reshape(1, self.horizon, self.action_dim), text_goal,
        )[0]
        best_reward = initial_return.new_full((), -torch.inf)
        clipped_count = 0

        for iter in range(self.num_iter):

            dist = torch.distributions.Normal(loc=mean, scale=variance.sqrt())

            # Sample Horizon_length actions for each dimension of the action space
            action_sequences = dist.sample((self.num_samples,)).unflatten(dim=-1,sizes=(self.horizon, self.action_dim))
            
            # We clip the actions to their [-1,1] bound in the original action space, then reencode them to standardized coordinates
            raw_actions = self.wm.decode_action(action_sequences)
            clipped_count += ((raw_actions < -1.0) | (raw_actions > 1.0)).sum()
            raw_actions = torch.clamp(raw_actions, min=-1.0, max=1.0)
            action_sequences = self.wm.encode_action(raw_actions) 

            # Evaluate all those trajectories with our world model using the initial pose as start
            rewards = self._evaluate_sequences(initial_state, action_sequences, text_goal)

            topk_values, topk_indices = rewards.topk(k=self.num_elites) # return shape (k,)

            # Fitting a gaussian by MLE gives closed loop formula as
            # sample mean and covariance (biased). We will use these to sample from new distrib. 
            topk_act_seq = action_sequences[topk_indices].flatten(start_dim=1)
            mean = topk_act_seq.mean(dim=0)
            variance = topk_act_seq.var(dim=0, correction=0).clamp_min(1e-4)
            candidate_reward = topk_values[0]
            candidate_actions = topk_act_seq[0].reshape_as(best_actions)
            better = candidate_reward > best_reward
            best_actions = torch.where(better, candidate_actions, best_actions)
            best_reward = torch.where(better, candidate_reward, best_reward)

        # If true we store the selected plan and shift it to use as initialization on the next planning call
        if self.use_prev_init:
            self.prev_mean = torch.cat((best_actions[1:,:],best_actions[-1:,:]),dim=0).flatten()
        
        initial_value, final_value, num_clipped = torch.stack(
            (initial_return.double(), best_reward.double(), clipped_count.double())
        ).cpu().tolist()
        self.last_plan_metrics = {
            'num_samples': self.num_samples, 'num_iterations': self.num_iter,
            'candidates_evaluated': self.num_samples * self.num_iter + 1,
            'initial_predicted_return': initial_value,
            'final_predicted_return': final_value,
            'clipping_fraction': num_clipped / (self.num_samples * self.num_iter * self.distrib_dim),
        }
        return best_actions,best_reward
    
    def _evaluate_sequences(self, initial_state, action_sequences, text_goal=None):
        """
        Evaluate a batch of action sequences by rolling them out in the world model.
        
        Args:
            initial_state: Dictionary with initial state (RSSM state for DreamerV3 or pose for SimpleWorldModel)
            action_sequences: Tensor of shape (num_samples, horizon, action_dim)
            
        Returns:
            rewards: Tensor of shape (num_samples,) with sum of predicted rewards
        """
        # TODO: Part 1.3 - Route to appropriate evaluation method
        ## Determine if using DreamerV3 or SimpleWorldModel and call appropriate method
        if self.model_type == 'dreamer':
            return self._evaluate_sequences_dreamer(initial_state, action_sequences, text_goal)
        elif self.model_type.lower() == 'simple':
            return self._evaluate_sequences_simple(initial_state, action_sequences)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}. Choose 'dreamer' or 'simple'.")
        
    def _evaluate_sequences_dreamer(self, initial_state, action_sequences:torch.Tensor, text_goal=None, *, return_trace=False):
        raise NotImplementedError('Dreamer CEM rollout is not available yet')
    
    def _evaluate_sequences_simple(self, initial_state, action_sequences):
        """
        Evaluate sequences using SimpleWorldModel pose-based rollout.
        """
        # TODO: Part 1.3 - Implement CEM planning with SimpleWorldModel
        ## Roll out action sequences using SimpleWorldModel and compute total rewards
        
        num_samples, horizon, _ = action_sequences.shape
        pose = initial_state['pose'].expand(num_samples, -1) # Shape (num_samples, pose_dim)
        rewards = torch.zeros((num_samples,),dtype=action_sequences.dtype, device=self.cfg.device)
        
        for t in range(horizon):
            action_t = action_sequences[:, t, :]
            next_pose, reward = self.wm(pose, action_t)
            pose = next_pose
            rewards += reward.squeeze(-1)
        
        return rewards
    
    def normalize_state(self, image):
        if self.model_type == 'dreamer':
            return self.wm.normalize_state(image)
        return super().normalize_state(image)

    @torch.no_grad()
    def _observe_dreamer(self, observations, prev_actions, text_goal):
        raise NotImplementedError('Dreamer CEM rollout is not available yet')

    def forward(self, observations=None, prev_actions=None, prev_state=None,
                mask_=True, pose=None, last_action=None,
                text_goal=None, goal_image=None, return_full_sequence=False):
        """
        Unified interface for planning that works with both DreamerV3 and SimpleWorldModel.
        This wrapper obtains the current state and plans actions.
        
        Args:
            observations: Tensor of shape (B, T, C, H, W) - input observations (for DreamerV3)
            prev_actions: Previous actions (optional, for state initialization)
            prev_state: Previous state (optional)
            mask_: Mask parameter (kept for API compatibility)
            pose: Pose information (B, pose_dim) - for SimpleWorldModel
            last_action: Last action taken (kept for API compatibility)
            text_goal: Text goal (kept for API compatibility)
            goal_image: Goal image (kept for API compatibility)
            return_full_sequence: If True, returns full planned sequence; else just first action
            
        Returns:
            Dictionary containing:
                - 'actions': Planned action(s) (B, action_dim) or (B, horizon, action_dim)
                - 'predicted_reward': Expected cumulative reward (B,)
                - 'final_state': Final state after processing inputs
        """
        # TODO: Part 1.3 - Route forward pass to appropriate model
        ## Determine if using DreamerV3 or SimpleWorldModel and call appropriate method
        out = {}
        planning_metrics = []
        if self.model_type == 'dreamer':
            init_state, text_goal = self._observe_dreamer(observations, prev_actions, text_goal)
            batch = observations.shape[0]

        elif self.model_type.lower() == 'simple':
            batch = pose.shape[0]
            init_state = {"pose": pose}
            text_goal = None
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}. Choose 'dreamer' or 'simple'.")
        
        actions = torch.zeros((batch, self.horizon, self.action_dim),device=self.device)
        predicted_rewards = torch.zeros((batch,), device=self.device)
        ## loop over batch and imagine trajectories -> return optimal action seq
        # We have to loop over the batch since the pipeline downstream is not made to plan for 
        # multiple initial positions in parallel. In the world model .forward(), the batches are used for
        # the different samples of a single plan. Planning could be refactored to plan in parallel later.
        for b in range(batch):
            env_state = {key: value[b:b+1] for key, value in init_state.items()}
            env_goal = text_goal[b:b+1] if text_goal is not None else None
            actions[b], predicted_rewards[b] = self.plan(initial_state=env_state, text_goal=env_goal)
            planning_metrics.append(dict(self.last_plan_metrics))

        if not return_full_sequence:
            actions = actions[:,0,:] #If we need to return only the first actions or if horizon is only 1
        
        out['actions'] = actions
        out['predicted_reward'] = predicted_rewards
        out['final_state'] = None
        out['planning_metrics'] = planning_metrics
        
        return out
    
    def _forward_dreamer(self, observations, prev_actions, prev_state, return_full_sequence):
        raise NotImplementedError('Dreamer CEM rollout is not available yet')

 
    # # [Imagine method remains mostly the same, ensuring valid input shapes for heads]
    # def preprocess_state(self, image):
    #     """Preprocess observation image"""
    #     # TODO: Preprocess image for input
    #     ## Resize, normalize, and convert to channel-first format
    #     pass 
    
    def reset(self):
        self.prev_mean = torch.zeros(size=(self.distrib_dim,), dtype=torch.float32, device=self.device)
        self.rssm_state = None
    
class PolicyPlanner(GRPBase):
    """
    Policy-based planner that uses a trained policy model to generate action sequences.
    Rolls out the policy over a horizon by predicting actions and states at each timestep.
    """
    def __init__(self, 
                 world_model,
                 policy_model,
                 action_dim,
                 cfg=None,
                 horizon=None):
        """
        Initialize Policy planner.
        
        Args:
            world_model: World model (DreamerV3 or SimpleWorldModel) used for predicting future states
            policy_model: Trained policy model that predicts actions given states
            action_dim: Dimensionality of the action space
            cfg: Configuration object
            horizon: Planning horizon (number of timesteps to plan ahead)
        """
        # TODO: Part 2.2 - Initialize Policy planner
        ## Set up world model, policy model, optimizer, and scheduler
        pass

    def update(self, states, actions):
        """
        Docstring for update
        Update the policy model using collected states and actions.
        
        :param self: Description
        :param states: Description
        :param actions: Description
        """
        # TODO: Part 2.2 - Implement policy training
        ## Train the policy using behavior cloning on collected state-action pairs
        pass

    
    def plan(self, initial_state, return_best_sequence=True):
        """
        Plan action sequences by rolling out the policy model over the horizon.
        
        Args:
            initial_state: Dictionary containing initial state 
                          - For DreamerV3: {'h', 'z', 'z_probs'}
                          - For SimpleWorldModel: {'pose'}
            return_best_sequence: If True, returns the planned sequence (unused here for consistency)
            
        Returns:
            actions: Tensor of shape (horizon, action_dim) with the planned action sequence
            total_reward: Float value of the sum of predicted rewards
        """
        # TODO: Part 2.2 - Implement policy rollout planning
        ## Roll out the policy over the horizon, predicting actions and accumulating rewards
        pass
    
    def forward(self, observations=None, prev_actions=None, prev_state=None,
                mask_=True, pose=None, last_action=None,
                text_goal=None, goal_image=None, return_full_sequence=False):
        """
        Unified interface for planning that works with both DreamerV3 and SimpleWorldModel.
        This wrapper obtains the current state and plans actions using the policy.
        
        Args:
            observations: Tensor of shape (B, T, C, H, W) - input observations (for DreamerV3)
            prev_actions: Previous actions (optional, for state initialization)
            prev_state: Previous state (optional)
            mask_: Mask parameter (kept for API compatibility)
            pose: Pose information (B, pose_dim) - for SimpleWorldModel
            last_action: Last action taken (kept for API compatibility)
            text_goal: Text goal (kept for API compatibility)
            goal_image: Goal image (kept for API compatibility)
            return_full_sequence: If True, returns full planned sequence; else just first action
            
        Returns:
            Dictionary containing:
                - 'actions': Planned action(s) (B, action_dim) or (B, horizon, action_dim)
                - 'predicted_reward': Expected cumulative reward
                - 'final_state': Final state after processing inputs
        """
        # TODO: Part 2.2 - Route forward pass to appropriate model
        ## Determine if using DreamerV3 or SimpleWorldModel and call appropriate method
        pass
    
    def _forward_dreamer(self, observations, prev_actions, prev_state, return_full_sequence):
        """Forward pass for DreamerV3 model."""
        # TODO: Part 4.2 - Implement DreamerV3 forward pass for policy
        ## Encode observations, roll through RSSM, and plan with policy from current state
        pass
    
    def _forward_simple(self, pose, return_full_sequence):
        """Forward pass for SimpleWorldModel."""
        # TODO: Part 2.2 - Implement SimpleWorldModel forward pass for policy
        ## Plan from current pose using policy with SimpleWorldModel
        pass


class RandomPlanner(GRPBase):
    """
    Random action planner that generates random actions uniformly distributed between -1 and 1.
    Useful as a baseline for comparing planning algorithms.
    """
    def reset(self):
        pass

    def __init__(self, 
                 action_dim,
                 cfg):
        """
        Initialize Random planner.
        
        Args:
            world_model: World model (optional, not used but kept for API compatibility)
            action_dim: Dimensionality of the action space (default: 7)
            cfg: Configuration object (optional)
            horizon: Planning horizon (number of timesteps to plan ahead)
        """
        super(RandomPlanner, self).__init__(cfg)
        
        self.action_dim = action_dim
            
    def forward(self, observations=None, prev_actions=None, prev_state=None,
                mask_=True, pose=None, last_action=None,
                text_goal=None, goal_image=None, return_full_sequence=False):
        """
        Unified interface for planning that generates random actions.
        
        Args:
            observations: Tensor of shape (B, T, C, H, W) - input observations (optional)
            prev_actions: Previous actions (optional)
            prev_state: Previous state (optional)
            mask_: Mask parameter (kept for API compatibility)
            pose: Pose information (B, pose_dim) - for SimpleWorldModel
            last_action: Last action taken (kept for API compatibility)
            text_goal: Text goal (kept for API compatibility)
            goal_image: Goal image (kept for API compatibility)
            return_full_sequence: If True, returns full planned sequence; else just first action
            
        Returns:
            Dictionary containing:
                - 'actions': Random action(s) (B, action_dim) or (B, horizon, action_dim)
                - 'predicted_reward': 0.0 (no prediction for random actions)
                - 'final_state': None or dummy state
        """
        ## compute random actions
        actions = torch.rand((1, self.action_dim), device=pose.device) * 2 - 1  # (1, action_dim) in range [-1, 1]
        
        return {
            'actions': actions,
            'predicted_reward': 0.0,
            'final_state': prev_state if prev_state is not None else None
        }
