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
        """
        Evaluate sequences using DreamerV3 RSSM-based rollout.
        """
        # TODO: Part 3.3 - Implement CEM planning with DreamerV3
        ## Roll out action sequences in the DreamerV3 world model and compute total rewards
        
        num_samples, horizon, _ = action_sequences.shape
        state = {
            'h': initial_state['h'].expand(num_samples, -1),  # (1, deter_dim) -> (N, deter_dim)
            'z': initial_state['z'].expand(num_samples, -1),  # (1, z_dim)    -> (N, z_dim)
        }
        goal = text_goal.expand(num_samples, -1) if text_goal is not None else None

        rewards = action_sequences.new_zeros(num_samples)
        weight = action_sequences.new_ones(num_samples)
        gamma = 1.0
        trace = []

        for t in range(horizon):
            state = self.wm.rssm_step(state, action_sequences[:, t], embed=None)
            features = torch.cat((state['h'], state['z']), dim=-1)
            goal_features = features if goal is None else torch.cat((features, goal), dim=-1)

            reward = self.wm.decode_reward(self.wm.reward_head(goal_features))  # (N,)
            cont = self.wm.continue_head(features).squeeze(-1).sigmoid()       # (N,)

            rewards += weight * reward
            weight = weight * gamma * cont
            if return_trace:
                trace.append(torch.stack((reward, cont, rewards), dim=-1))
        
        if return_trace:
            return torch.stack(trace, dim=1)  # (candidate, step, [reward, continue, cumulative score])
        return rewards
    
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
        frame = observations[:, 0].movedim(-1, 1)  # (B, C, H, W)
        img_embed:torch.Tensor  = self.wm.encode_images(frame)
        # If we are beginning a new (batch) episode(s) get initial state else continue on what we had
        if self.rssm_state is None:
            state = self.wm.get_initial_state(frame.shape[0], frame.device)
            prev_action = img_embed.new_zeros(frame.shape[0], self.action_dim)
        else:
            state = self.rssm_state
            prev_action = prev_actions[:, 0]  # (B, 1, A) -> (B, A), already encoded
        # update the RSSM state with current observation and prev action
        self.rssm_state = self.wm.rssm_step(state, prev_action, img_embed)
        init_state = {key: self.rssm_state[key] for key in ('h', 'z')}
        if text_goal is not None and self.cfg.world_model.use_text_goal:
            with torch.no_grad():
                if not torch.is_tensor(text_goal):
                    text_goal = self.wm.encode_text_goal(text_goal, self.wm.tokenizer, self.wm.text_model)
                text_goal = self.wm.goal_proj(text_goal)
        else:
            text_goal = None
        return init_state, text_goal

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
        """Forward pass for DreamerV3 model."""
        # TODO: Part 4.2 - Implement DreamerV3 forward pass for policy
        ## Encode observations, roll through RSSM, and plan with policy from current state
        pass

 
    # # [Imagine method remains mostly the same, ensuring valid input shapes for heads]
    # def preprocess_state(self, image):
    #     """Preprocess observation image"""
    #     # TODO: Preprocess image for input
    #     ## Resize, normalize, and convert to channel-first format
    #     pass 
    
    def reset(self):
        self.prev_mean = torch.zeros(size=(self.distrib_dim,), dtype=torch.float32, device=self.device)
        self.rssm_state = None
    
class PolicyPlanner(CEMPlanner):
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
        
        super().__init__(world_model, action_dim, cfg)
        self.policy = policy_model
        self.binary_gripper = self.model_type == 'dreamer' and getattr(cfg.use_policy, 'binary_gripper', False)
        self.arm_std = float(getattr(cfg.use_policy, 'arm_std', 1.0))
        self.release_weight = float(getattr(cfg.use_policy, 'release_weight', 4.0))
        if self.binary_gripper and not all(isfinite(x) and x > 0 for x in (self.arm_std, self.release_weight)):
            raise ValueError('arm_std and release_weight must be positive and finite.')
        self.last_metric_weights = {}

        # Training utils for the policy
        self.optimizer = torch.optim.Adam(policy_model.parameters(), lr=cfg.use_policy.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
                            self.optimizer, 
                            start_factor=1.0,  # Start at full learning rate
                            end_factor=0.01,    # End at 0 learning rate
                            total_iters=max(1, cfg.use_policy.num_epochs)
                        )
        self.loss = nn.GaussianNLLLoss()
        self.iter = 0
        self._accumulated_transitions = 0

    def update(self, poses, actions, mask, img_embed=None,goal_embed= None, step_optimizer=True):
        """
        Update the policy model using collected states and actions.
        
        Args:
            poses: Pose tensor of shape (B,Padded_seq_len, pose_dim)
            actions: Action tensor of shape (B,Padded_seq_len, action_dim)
            mask: Mask that represents the valid transitions in every episode of the batch B (B,Padded_seq_len)
            img_embed: 
            goal_embed: goal embeddings of shape (B,t5_embed_dim)
            step_optimizer: Accumulate gradients on every call; apply the average
                gradient and advance the scheduler only when True. Set True on
                the last batch for one optimizer step per epoch.
        """
        # TODO: Part 2.2 - Implement policy training
        ## Train the policy using behavior cloning on collected state-action pairs
        num_transitions = int(mask.sum().item())
        if num_transitions == 0:
            raise ValueError("Policy update requires at least one valid transition")

        loss = self._policy_loss(poses, actions, mask, img_embed, goal_embed)

        # Accumulate sums so unequal batch/episode lengths get equal weight per
        # transition. Normalize once, immediately before the optimizer step.
        (loss * num_transitions).backward()
        self._accumulated_transitions += num_transitions

        if step_optimizer:
            for parameter in self.policy.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(self._accumulated_transitions)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()
            self._accumulated_transitions = 0
            self.iter += 1

        return loss.detach()

    def _action_loss(self, mean, log_std, actions):
        var = (2.0 * log_std).exp() + 0.02**2
        std = var.sqrt()
        self.last_metrics = {
            'action_mse': (mean - actions).square().mean().detach(),
            'std_mean': std.mean().detach(),
            'std_min': std.min().detach(),
            'std_max': std.max().detach(),
        }
        return self.loss(mean, actions, var=var)

    def _binary_action_loss(self, predictions, actions, mask):
        if mask is None:
            mask = torch.ones_like(actions[..., 0], dtype=torch.bool)
        arm_mean = predictions[..., :-1]
        close_logit = predictions[..., -1]
        raw_actions = self.wm.decode_action(actions)
        close = (raw_actions[..., -1] > 0) & mask
        closed_before = close.cumsum(dim=1) - close.long() > 0
        approach = mask & ~closed_before & ~close
        release = mask & closed_before & ~close

        arm_loss = self.loss(arm_mean[mask], actions[..., :-1][mask],
                             var=torch.full_like(arm_mean[mask], self.arm_std**2))
        gripper_loss = nn.functional.binary_cross_entropy_with_logits(
            close_logit[mask], close[mask].to(close_logit.dtype), reduction='none')
        weights = torch.where(release[mask], self.release_weight, 1.0)
        gripper_loss = (weights * gripper_loss).mean()

        with torch.no_grad():
            predicted_close = close_logit >= 0
            self.last_metrics = {
                'arm_nll': arm_loss.detach(),
                'gripper_bce': gripper_loss.detach(),
                'gripper_accuracy': (predicted_close[mask] == close[mask]).float().mean(),
            }
            self.last_metric_weights = {}
            if approach.any():
                arm_and_placeholder = torch.cat((arm_mean, actions[..., -1:]), dim=-1)
                raw_xyz = self.wm.decode_action(arm_and_placeholder)[..., :3]
                self.last_metrics['pregrasp_xyz_mse'] = (raw_xyz[approach] - raw_actions[..., :3][approach]).square().mean()
                self.last_metric_weights['pregrasp_xyz_mse'] = int(approach.sum().item())
            if release.any():
                self.last_metrics['release_recall'] = (~predicted_close[release]).float().mean()
                self.last_metric_weights['release_recall'] = int(release.sum().item())
        return arm_loss + gripper_loss

    def _bound_actions(self, actions):
        raw_actions = self.wm.decode_action(actions).clamp(-1.0, 1.0)
        if self.binary_gripper:
            raw_actions[..., -1] = torch.where(raw_actions[..., -1] >= 0, 1.0, -1.0)
        return self.wm.encode_action(raw_actions)

    def _policy_action_distribution(self, features):
        outputs = self.policy(features)
        if not self.binary_gripper:
            mean, log_std = outputs.chunk(2, dim=-1)
            return mean, (2.0 * log_std).exp() + 0.02**2

        arm_mean, close_logit = outputs[..., :-1], outputs[..., -1:]
        close_prob = close_logit.sigmoid()
        raw_open = torch.zeros_like(outputs)
        raw_open[..., -1] = -1
        raw_close = raw_open.clone()
        raw_close[..., -1] = 1
        opened = self.wm.encode_action(raw_open)[..., -1:]
        closed = self.wm.encode_action(raw_close)[..., -1:]
        grip_mean = torch.lerp(opened, closed, close_prob)
        grip_var = (closed - opened).square() * close_prob * (1 - close_prob)
        return (torch.cat((arm_mean, grip_mean), dim=-1),
                torch.cat((torch.full_like(arm_mean, self.arm_std**2), grip_var), dim=-1))

    def _policy_loss(self, poses, actions, mask, img_embed, goal_embed):
        if self.model_type == 'dreamer':
            batch, steps = actions.shape[:2]
            prev_actions = torch.cat((torch.zeros_like(actions[:, :1]), actions[:, :-1]), dim=1)
            with torch.no_grad():
                state = self.wm.get_initial_state(batch, actions.device)
                goal = self.wm.goal_proj(goal_embed) if self.cfg.world_model.use_text_goal else None
                features = []
                for t in range(steps):
                    state = self.wm.rssm_step(state, prev_actions[:, t], img_embed[:, t])
                    features.append(self._extract_features(state, goal))
                inputs = torch.stack(features, dim=1)
        else:
            inputs = poses

        if self.binary_gripper:
            return self._binary_action_loss(self.policy(inputs), actions, mask)

        if mask is not None:
            inputs = inputs[mask]
            actions = actions[mask]
        mean, log_std = self.policy(inputs).chunk(2, dim=-1)
        return self._action_loss(mean, log_std, actions)

    @torch.no_grad()
    def evaluate_policy(self, states, actions, mask=None, img_embed=None, goal_embed=None):
        return self._policy_loss(states.to(self.device), actions.to(self.device), mask, img_embed, goal_embed)

    def _extract_features(self, initial_state, text_goal=None):
        """
        Helper method to build the features from the initial_state dict for both Dreamer and SimpleWorldModel 
        
        Args:
            initial_state: Dictionary containing initial state 
                                      - For DreamerV3: {'h', 'z', 'z_probs'}
                                      - For SimpleWorldModel: {'pose'} 
        
        Returns:
            features: torch tensor containing the apporpriate features for each WM
        """
        if self.model_type == 'simple':
            return initial_state['pose']
        else:
            features = torch.cat((initial_state['h'], initial_state['z'].flatten(start_dim=1)), dim=-1)
            return features if text_goal is None else torch.cat((features, text_goal), dim=-1)

    def _imagine_step(self, state, action):
        if self.model_type == "simple":
            next_pose, _ = self.wm(state["pose"], action)
            return {"pose": next_pose}
        else:
            # rssm_step returns the next state dictionary.
            return self.wm.rssm_step(state, action, embed=None)
        
    @torch.no_grad()
    def _initialize_distribution(self, initial_state, text_goal=None):
        """
        Helper method to initialize the distribution when planning.
        
        Args:
            initial_state: Dictionary containing initial state 
                          - For DreamerV3: {'h', 'z', 'z_probs'}
                          - For SimpleWorldModel: {'pose'}            
        Returns:
            mean: Flattened action means of shape (horizon * action_dim,)
            variance: Per-action variances of shape (horizon * action_dim,)
        """
        mean = torch.zeros(size=(self.distrib_dim,), dtype=torch.float32, device=self.device)
        variance = torch.ones_like(mean)
        state = initial_state

        for h in range(self.horizon):
            features = self._extract_features(state, text_goal)
            action_mean, action_variance = self._policy_action_distribution(features)
            bounded_mean = self._bound_actions(action_mean)

            start = h * self.action_dim
            end = start + self.action_dim
            variance[start:end] = action_variance.flatten().clamp_min(1e-4)
            mean[start:end] = bounded_mean
            if self.binary_gripper:
                mean[end - 1] = action_mean[..., -1].flatten()[0]

            if h < self.horizon - 1:
                state = self._imagine_step(state, bounded_mean)
        return mean, variance

    
    @torch.no_grad()
    def plan(self, initial_state, return_best_sequence=True, text_goal=None):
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
        
        # Initialize the action means and variances using the policy.
        # To do this we rollout the policy actions into the world model and use these as our initial guess
        
        mean, variance = self._initialize_distribution(initial_state, text_goal)
        
        best_reward = -torch.inf
        best_action_sequence = None
        initial_actions = mean.reshape(1, self.horizon, self.action_dim)
        if self.binary_gripper:
            initial_actions = self._bound_actions(initial_actions)
        initial_return = self._evaluate_sequences(initial_state, initial_actions, text_goal)[0]
        clipped_count = 0

        for iter in range(self.num_iter):

            dist = torch.distributions.Normal(loc=mean, scale=variance.sqrt())

            # Sample Horizon_length actions for each dimension of the action space
            action_sequences = dist.sample((self.num_samples,)).unflatten(dim=-1,sizes=(self.horizon, self.action_dim))
            
            # We clip the actions to their [-1,1] bound in the original action space, then reencode them to standardized coordinates
            raw_actions = self.wm.decode_action(action_sequences)
            clipped_count += ((raw_actions < -1.0) | (raw_actions > 1.0)).sum()
            raw_actions = raw_actions.clamp(-1.0, 1.0)
            if self.binary_gripper:
                raw_actions[..., -1] = torch.where(raw_actions[..., -1] >= 0, 1.0, -1.0)
            action_sequences = self.wm.encode_action(raw_actions)

            # Evaluate all those trajectories with our world model using the initial pose as start
            rewards = self._evaluate_sequences(initial_state, action_sequences, text_goal)

            topk_values, topk_indices = rewards.topk(k=self.num_elites) # return shape (k,)

            # Fitting a gaussian by MLE gives closed loop formula as
            # sample mean and covariance (biased). We will use these to sample from new distrib. 
            topk_act_seq = action_sequences[topk_indices].flatten(start_dim=1)
            mean = topk_act_seq.mean(dim=0)
            variance = topk_act_seq.var(dim=0, correction=0).clamp_min(1e-4)
            # Keeps track of the best reward and action sequence through all iteration
            if topk_values[0] > best_reward:
                best_reward = topk_values[0]
                best_actions = action_sequences[topk_indices[0]]
        
        self.last_plan_metrics = {
            'num_samples': self.num_samples, 'num_iterations': self.num_iter,
            'candidates_evaluated': self.num_samples * self.num_iter + 1,
            'initial_predicted_return': float(initial_return),
            'final_predicted_return': float(best_reward),
            'clipping_fraction': float(clipped_count) / (self.num_samples * self.num_iter * self.distrib_dim),
        }
        return best_actions,best_reward
    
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
        if self.model_type == 'dreamer' and not self.cfg.use_policy.policy_only:
            return super().forward(observations=observations, prev_actions=prev_actions,
                                   text_goal=text_goal, return_full_sequence=return_full_sequence)
        if self.cfg.use_policy.policy_only:
            with torch.no_grad():
                if self.model_type == 'dreamer':
                    state, goal = self._observe_dreamer(observations, prev_actions, text_goal)
                    features = self._extract_features(state, goal)
                else:
                    features = pose.reshape(pose.shape[0], -1)
                mean, _ = self._policy_action_distribution(features)
                actions = self._bound_actions(mean)
            return {
                'actions': actions.unsqueeze(1) if return_full_sequence else actions,
                'predicted_reward': None,
                'final_state': None,
                'planning_metrics': [],
            }
        out = {}
        planning_metrics = []
        if self.model_type.lower() == 'simple':
            batch = pose.shape[0]
            actions = torch.zeros((batch, self.horizon, self.action_dim),device=self.device)
            predicted_rewards = torch.zeros((batch,), device=self.device)
            # We have to loop over the batch since the pipeline downstream is not made to plan for 
            # multiple initial positions in parallel. In the world model .forward(), the batches are used for
            # the different samples of a single plan. Planning could be refactored to plan in parallel later.
            for B in range(pose.shape[0]):
                 actions[B], predicted_rewards[B] = self._forward_simple(pose[B],return_full_sequence) # Returns: (horizon, action_dim) , float 
                 planning_metrics.append(dict(self.last_plan_metrics))
            if not return_full_sequence:
                actions = actions[:,0,:] #If we need to return only the first actions or if horizon is only 1
            out['actions'] = actions
            out['predicted_reward'] = predicted_rewards
            out['final_state'] = None
            out['planning_metrics'] = planning_metrics
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}. Choose 'dreamer' or 'simple'.")

        return out
    
    def _forward_simple(self, pose, return_full_sequence):
        """Forward pass for SimpleWorldModel."""
        # TODO: Part 2.2 - Implement SimpleWorldModel forward pass for policy
        ## Plan from current pose using policy with SimpleWorldModel
        actions, predicted_reward = self.plan(initial_state={"pose": pose.reshape(1, -1)})

        return actions, predicted_reward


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
