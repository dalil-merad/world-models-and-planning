import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical, Independent, Categorical, kl_divergence
import numpy as np

def symlog(x):
    """
    Symmetric log transformation.
    Squashes large values while preserving sign and small values.
    y = sign(x) * ln(|x| + 1)
    """
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)

class GRPBase(nn.Module):
    """Base class for GRP models"""
    def __init__(self, cfg):
        super(GRPBase, self).__init__()
        self._cfg = cfg

    def encode_text_goal(self, goal, tokenizer=None, text_model=None, reduction=None):
        import numpy as _np
        import torch as _torch
        if self._cfg.dataset.encode_with_t5:
            if tokenizer is None or text_model is None:
                raise ValueError("tokenizer and text_model must be provided when using T5 encoding")
            # TODO:    
            ## Provide the logic converting text goal to T5 embedding tensor
            tokens = tokenizer(goal, padding=True, return_tensors="pt")
            input_ids = tokens['input_ids'].to(self._cfg.device)
            goal_mask = tokens['attention_mask'].to(self._cfg.device)
            with torch.no_grad():
                goal_embeddings = text_model.encoder(input_ids, attention_mask=goal_mask).last_hidden_state.detach()
                mask = goal_mask.unsqueeze(-1).to(goal_embeddings.dtype)
                return (goal_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)  # Shape: (B, t5_n_embd)
        else:
            ##### THIS BRANCH IS NOT REFACTORED TO WORK WITH A BATCH. IT EXPECTS A SINGLE GOAL STRING DO NOT USE
            pad = " " * self._cfg.max_block_size
            goal_ = goal[:self._cfg.max_block_size] + pad[len(goal):self._cfg.max_block_size]
            try:
                stoi = {c: i for i, c in enumerate(self._cfg.dataset.chars_list)}
                ids = [stoi.get(c, 0) for c in goal_]
            except Exception:
                ids = [0] * self._cfg.max_block_size
            return _torch.tensor(_np.expand_dims(_np.array(ids, dtype=_np.int64), axis=0), dtype=_torch.long, device=self._cfg.device)

    def process_text_embedding_for_buffer(self, goal, tokenizer=None, text_model=None):
        """
        Process text goal embedding for storing in the circular buffer.
        Returns a numpy array of shape (max_block_size, n_embd) without batch dimension.
        """
        import numpy as _np
        if tokenizer is None or text_model is None:
            raise ValueError("tokenizer and text_model must be provided when using T5 encoding")
        
        goal_ = _np.zeros((self._cfg.max_block_size, self._cfg.n_embd), dtype=_np.float32)
        input_ids = tokenizer(goal, return_tensors="pt").input_ids
        goal_t = text_model.encoder(input_ids).last_hidden_state.detach().cpu().numpy()
        goal_[:len(goal_t[0]), :] = goal_t[0][:self._cfg.max_block_size]
        return goal_


    def resize_image(self, image):
        """Resize image to match model input size"""
        import cv2
        import numpy as _np
        img = _np.array(image, dtype=_np.float32)
        img = cv2.resize(img, (self._cfg.image_shape[0], self._cfg.image_shape[1]))
        return img

    def normalize_state(self, image):
        """Normalize image to [-1, 1] range"""
        enc = ((image / 255.0) * 2.0) - 1.0
        return enc
    
    def preprocess_state(self, image):
        """Preprocess observation image"""
        img = self.resize_image(image)
        img = self.normalize_state(img)
        return img

    def preprocess_goal_image(self, image):
        """Preprocess goal image"""
        return self.preprocess_state(image)

    def decode_action(self, action_tensor):
        """Decode normalized actions to original action space"""
        import torch as _torch
        repeats = 1 if action_tensor.shape[-1] == len(self._cfg.dataset.action_mean) else self._cfg.policy.action_stacking
        action_mean = _torch.tensor(np.repeat([self._cfg.dataset.action_mean], repeats, axis=0).flatten(), 
                                   dtype=action_tensor.dtype, device=action_tensor.device)
        action_std = _torch.tensor(np.repeat([self._cfg.dataset.action_std], repeats, axis=0).flatten(), 
                                  dtype=action_tensor.dtype, device=action_tensor.device)
        return (action_tensor * (action_std)) + action_mean

    def encode_action(self, action_float):
        """Encode actions to normalized space [-1, 1]"""
        import torch as _torch
        ## If the action_float has length greater than action_dim then use stacking otherwise just use normal standardiaztion vectors
        if action_float.shape[-1] == len(self._cfg.dataset.action_mean):
            action_mean = _torch.tensor(self._cfg.dataset.action_mean, dtype=action_float.dtype, device=action_float.device)
            action_std = _torch.tensor(self._cfg.dataset.action_std, dtype=action_float.dtype, device=action_float.device)
            return (action_float - action_mean) / (action_std)  

        action_mean = _torch.tensor(np.repeat([self._cfg.dataset.action_mean], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                   dtype=action_float.dtype, device=action_float.device)
        action_std = _torch.tensor(np.repeat([self._cfg.dataset.action_std], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                  dtype=action_float.dtype, device=action_float.device)
        return (action_float - action_mean) / (action_std)
    
    def decode_pose(self, pose_tensor):
        """
        Docstring for decode_pose
        
        :param self: Description
        :param pose_tensor: Description
        self._decode_state = lambda sinN: (sinN * state_std) + state_mean  # Undo mapping to [-1, 1]
        """
        import torch as _torch
        pose_mean = _torch.tensor(self._cfg.dataset.pose_mean, dtype=pose_tensor.dtype, device=pose_tensor.device)
        pose_std = _torch.tensor(self._cfg.dataset.pose_std, dtype=pose_tensor.dtype, device=pose_tensor.device)
        return (pose_tensor * (pose_std)) + pose_mean
    
    def encode_pose(self, pose_float):
        """
        Docstring for encode_pose
        
        :param self: Description
        :param pose_float: Description
        self._encode_pose = lambda pf:   (pf - pose_mean)/(pose_std) # encoder: take a float, output an integer
        """
        import torch as _torch
        pose_mean = _torch.tensor(self._cfg.dataset.pose_mean, dtype=pose_float.dtype, device=pose_float.device)
        pose_std = _torch.tensor(self._cfg.dataset.pose_std, dtype=pose_float.dtype, device=pose_float.device)
        return (pose_float - pose_mean) / (pose_std)

class DreamerV3(GRPBase):
    def __init__(self, 
                 obs_shape=(3, 128, 128),  # Updated default to match your error
                 action_dim=6, 
                 stoch_dim=32, 
                 discrete_dim=32, 
                 deter_dim=512, 
                 hidden_dim=512, cfg=None, obs_embedding_dim=256):
        # TODO: Part 3.1 - Initialize DreamerV3 architecture
        ## Define encoder, RSSM components (GRU, prior/posterior nets), and decoder heads
        super().__init__(cfg)

        self.cfg = cfg
        self.action_dim = action_dim
        self.stoch_dim = stoch_dim
        self.discrete_dim = discrete_dim
        self.deter_dim = deter_dim
        self.hidden_dim = hidden_dim
        self.obs_embedding_dim = obs_embedding_dim
        self.obs_shape = tuple(obs_shape)
        self.legacy_image_range = getattr(cfg.world_model, 'legacy_image_range', False)

        latent_dim = stoch_dim * discrete_dim
        state_dim = deter_dim + latent_dim
        reward_input_dim = state_dim

        if cfg.world_model.use_text_goal:
            from transformers import T5Tokenizer, T5EncoderModel
            self.tokenizer = T5Tokenizer.from_pretrained('t5-small')
            self.text_model = T5EncoderModel.from_pretrained('t5-small').to(cfg.device)
            self._text_goal_cache = {}
            self._text_goal_cache_placement = None
            self.text_model.register_load_state_dict_post_hook(self._clear_text_goal_cache)
            self.goal_dim = 32 
            self.goal_proj = nn.Sequential(
                nn.Linear(self.text_model.config.d_model, self.goal_dim),
                nn.LayerNorm(self.goal_dim),
                nn.SiLU()
                ) # Will project text to smaller input dims for reward head
            reward_input_dim += self.goal_dim

        # Input components
        channels, height, width = obs_shape
        image_channels = (channels, 32, 64, 128, 256)
        image_sizes = [(height, width)]
        encoder_layers = []
        for in_channels, out_channels in zip(image_channels, image_channels[1:]):
            encoder_layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, out_channels),
                nn.SiLU(),
            ])
            height, width = (height + 1) // 2, (width + 1) // 2
            image_sizes.append((height, width))
        seed_shape = (image_channels[-1], height, width)
        seed_dim = image_channels[-1] * height * width
        self.img_encoder = nn.Sequential(
            *encoder_layers,
            nn.Flatten(start_dim=1),
            nn.Linear(seed_dim, obs_embedding_dim),
        )

        # RSSM components
        self.gru = torch.nn.GRUCell(
            input_size= latent_dim + action_dim, # z is one-hot encoded flattened 
            hidden_size=deter_dim,
            device=cfg.device
        )
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.RMSNorm(hidden_dim, eps=1e-4),
            nn.SiLU(),            
            nn.Linear(hidden_dim, latent_dim)
        )
        self.posterior_net = nn.Sequential(
            nn.Linear(deter_dim + obs_embedding_dim, hidden_dim),
            nn.RMSNorm(hidden_dim, eps=1e-4),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

        # Output heads
        decoder_input_dim = deter_dim + stoch_dim * discrete_dim
        decoder_layers = [nn.Linear(decoder_input_dim, seed_dim), nn.Unflatten(-1, seed_shape), nn.SiLU()]
        for stage in range(len(image_channels) - 1, 0, -1):
            out_channels = image_channels[stage - 1]
            # Stride 2 needs one extra output pixel along each even-sized axis.
            output_padding = tuple(1 - size % 2 for size in image_sizes[stage - 1])
            decoder_layers.append(nn.ConvTranspose2d(
                image_channels[stage], out_channels, kernel_size=3, stride=2,
                padding=1, output_padding=output_padding,
            ))
            if stage > 1:
                decoder_layers.extend([nn.GroupNorm(8, out_channels), nn.SiLU()])
        output_activation = nn.Tanh() if self.legacy_image_range else nn.Sigmoid()
        self.img_decoder = nn.Sequential(*decoder_layers, output_activation)
        
        # Declare symexp bins for reward prediction and register as a buffer so they get transfered to GPU
        # The reward head doesnt predict a scalar reward, but rather a probability distribution over num_bins.
        # the target rewards are 2-hot encoded into num_bins and we use cross_entropy to make the distrivutions match
        # in this case cross-entropy gives the same gradients as kl-div but easier to compute. 
        # The bins are equally spaced in symlog space but not in real rewards space. Lets the model see similar 
        # scale gradients no matter the scale of the reward it predicts
        num_bins = 255
        reward_bins = self.symexp(torch.linspace(-2, 2, num_bins)) 
        self.register_buffer("reward_bins", reward_bins)
        self.reward_head =  nn.Sequential(
                            nn.Linear(reward_input_dim, hidden_dim),
                            nn.RMSNorm(hidden_dim, eps=1e-4),
                            nn.SiLU(),
                            nn.Linear(hidden_dim, num_bins) # 255 bins for the two-hot reward
                            )
        self.continue_head = nn.Sequential(
                            nn.Linear(state_dim, hidden_dim),
                            nn.RMSNorm(hidden_dim, eps=1e-4),
                            nn.SiLU(),
                            nn.Linear(hidden_dim, 1) 
                            )
        
        self.reward_loss = nn.CrossEntropyLoss()
        self.continue_loss = nn.BCEWithLogitsLoss()

        self.pred_coeff, self.dyn_coeff, self.rep_coeff = cfg.loss_coeffs.values()

    def _clear_text_goal_cache(self, _module, _incompatible_keys):
        self._text_goal_cache.clear()

    def encode_text_goal(self, goal, tokenizer=None, text_model=None, reduction=None):
        """Reuse pooled T5 embeddings before applying the trainable goal projection."""
        goals = [goal] if isinstance(goal, str) else goal
        if (
            not self.cfg.world_model.use_text_goal
            or not self.cfg.dataset.encode_with_t5
            or tokenizer is not self.tokenizer
            or text_model is not self.text_model
            or text_model.training
            or torch.is_autocast_enabled(text_model.device.type)
            or not isinstance(goals, (list, tuple))
            or not goals
            or not all(isinstance(text, str) for text in goals)
        ):
            return super().encode_text_goal(goal, tokenizer, text_model, reduction)

        placement = (text_model.device, text_model.dtype)
        cache = self._text_goal_cache
        if placement != self._text_goal_cache_placement:
            cache.clear()
            self._text_goal_cache_placement = placement

        missing = [text for text in dict.fromkeys(goals) if text not in cache]
        if missing:
            embeddings = super().encode_text_goal(missing, tokenizer, text_model, reduction)
            cache.update(zip(missing, embeddings.unbind()))
        return torch.stack([cache[text] for text in goals])

    # ... [Helper methods same as before] ...
    def normalize_state(self, image):
        if self.legacy_image_range:
            return super().normalize_state(image)
        return image / 255.0

    def preprocess_image_batch(self, images):
        """Convert raw (..., H, W, C) pixels to normalized (..., C, H, W) images."""
        batch_shape = images.shape[:-3]
        images = images.movedim(-1, -3).float()
        if images.shape[-3] != self.obs_shape[0]:
            raise ValueError(f"Expected {self.obs_shape[0]} image channels, got {images.shape[-3]}")
        if images.shape[-2:] != self.obs_shape[-2:]:
            frames = images.reshape(-1, *images.shape[-3:])
            frames = F.interpolate(frames, size=self.obs_shape[-2:], mode='bilinear', align_corners=False)
            images = frames.reshape(*batch_shape, *self.obs_shape)
        return self.normalize_state(images)
    
    def encode_images(self, images):
        """Encode normalized (..., C, H, W) frames into (..., obs_embedding_dim)."""
        if images.shape[-3:] != self.obs_shape:
            raise ValueError(f"Expected trailing image shape {self.obs_shape}, got {tuple(images.shape[-3:])}")
        frames = images.reshape(-1, *self.obs_shape)
        embeddings = self.img_encoder(frames)
        return embeddings.reshape(*images.shape[:-3], self.obs_embedding_dim)

    def decode_images(self, features):
        """Decode concatenated (..., h_dim + z_dim) features into (..., C, H, W)."""
        frames = self.img_decoder(features.reshape(-1, features.shape[-1]))
        return frames.reshape(*features.shape[:-1], *self.obs_shape)

    def symlog(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.log1p(torch.abs(x))

    def symexp(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.expm1(torch.abs(x))

    def two_hot(self, rewards: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
        """" 
        Returns a two hot encoded tensor 
        Args:
            rewards: shape (B,1)
            bins: shape (num_bins,)
        Returns:
            two_hot: a tensor conataining the weights of the 2 bins that represent each rewards. Shape (B,1,num_bins)
        """
        # Assumes the rewards are in symexp space, same as the bins.
        rewards = rewards.clamp(min=self.reward_bins[0], max=self.reward_bins[-1])
        
        # Find the surrounding bins
        upper = torch.searchsorted(bins, rewards.contiguous())
        upper = upper.clamp(1, len(bins) - 1)
        lower = upper - 1

        lower_value = bins[lower]
        upper_value = bins[upper]

        # Linear interpolation
        upper_weight = (rewards - lower_value) / (upper_value - lower_value)
        lower_weight = 1.0 - upper_weight

        two_hot = ( F.one_hot(lower, len(bins)) * lower_weight.unsqueeze(-1)
        + F.one_hot(upper, len(bins)) * upper_weight.unsqueeze(-1)
        )

        return two_hot

    def decode_reward(self, logits: torch.Tensor) -> torch.Tensor:
        # Convert reward logits to probabilities and take expected value over the symexp bins
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.reward_bins, dim=-1) # Shape (B,)
    
    def get_initial_state(self, batch_size, device):
        return {
            'h': torch.zeros(batch_size, self.deter_dim, device=device),
            'z': torch.zeros(batch_size, self.stoch_dim * self.discrete_dim, device=device),
            'z_probs': torch.zeros(batch_size, self.stoch_dim, self.discrete_dim, device=device)
        }

    def sample_stochastic(self, logits, training=True):
        # TODO: Part 3.1 - Implement stochastic sampling
        ## Sample from discrete categorical distribution using logits
        
        probs = F.softmax(logits,dim=-1)
        # Unimix: Mixing a uniform ditribution to the probs 
        num_classes = self.discrete_dim
        uniform = torch.ones_like(probs) / num_classes
        unimix=0.01 # As per Dreamer Paper
        probs = (1.0 - unimix) * probs + unimix * uniform

        # Probabilities come from softmax and unimix. Check losses at epoch boundaries.
        dist = torch.distributions.Categorical(probs=probs, validate_args=False)

        indices = dist.sample()

        z = F.one_hot(indices, num_classes=num_classes).float()

        if training:
            # Straight-through gradient estimator is a trick to allow to pass gradients through the non-differentiable
            # categorical sampling 
            z = z + (probs - probs.detach())

        return z.flatten(start_dim=-2) # Leave batch intact and flatten rest

    def rssm_step(self, prev_state, action, embed=None): # embed is image embedding use posterior when we have it
        """
        Step the RSSM
        
        Args:
            prev_state: Dictionnary 
            action: Action tensor of shape (B,Padded_seq_len, action_dim)
            embed: image embeddings if present we sample from posterior
        """
        # TODO: Part 3.1 - Implement RSSM step
        ## Update deterministic state (h) with GRU, compute prior and posterior distributions

        # Concat previous latent sample and previous action  

        z_t_1 = prev_state['z']
        h_t_1 = prev_state['h']      
        gru_input = torch.cat((z_t_1, action),dim=-1)
        h_t = self.gru(gru_input, h_t_1)

        prior_logits = self.prior_net(h_t).reshape(-1, self.stoch_dim, self.discrete_dim)

        posterior_logits = None
        if embed is not None:
                posterior_input = torch.cat((h_t, embed), dim=-1)
                posterior_logits = self.posterior_net(posterior_input).reshape(-1, self.stoch_dim, self.discrete_dim)

        z_logits = prior_logits if embed is None else posterior_logits

        z = self.sample_stochastic(z_logits)

        return {'h':h_t, 'z':z, 'z_probs':F.softmax(z_logits,dim=-1), 'prior_logits':prior_logits, 'posterior_logits': posterior_logits}

    def forward(self, observations, prev_actions=None, prev_state=None,
                mask_=True, pose=None, last_action=None,
                text_goal=None, goal_image=None):
        # TODO: Part 3.2 - Implement DreamerV3 forward pass
        ## Encode images, unroll RSSM, and compute reconstructions and heads

        obs_embeddings = self.encode_images(observations)

        state = self.rssm_step(prev_state, prev_actions, embed=obs_embeddings)

        features = torch.cat((state['h'], state['z']),dim=-1)

        reconstructions = self.decode_images(features)
        if self.cfg.world_model.use_text_goal and text_goal is not None:
            goal_cond_state = torch.cat((features,text_goal),dim=-1)
            rewards = self.reward_head(goal_cond_state)
        else:
            rewards = self.reward_head(features)
        continues = self.continue_head(features)

        return {'reconstructions':reconstructions, 
                'rewards': rewards,
                'continues': continues,
                'priors_logits': state['prior_logits'], 
                'posts_logits': state['posterior_logits'],
                'state': state,
                }

    def observe_trajectory(self, images, actions, mask, text_goals=None):
        """Observe pre-action frames and predict the outcomes of their recorded actions."""
        embeddings = self.encode_images(images)
        batch, steps = actions.shape[:2]
        state = self.get_initial_state(batch, actions.device)
        previous_action = torch.zeros_like(actions[:, 0])
        states = []
        for t in range(steps):
            state = self.rssm_step(state, previous_action, embeddings[:, t])
            states.append(state)
            previous_action = actions[:, t]

        h = torch.stack([s['h'] for s in states], dim=1)
        z = torch.stack([s['z'] for s in states], dim=1)
        features = torch.cat((h, z), dim=-1)

        # Reward[t] and done[t] describe the arrival after action[t].
        # Each episode's final action has no recorded arrival image.
        last = mask & ~F.pad(mask[:, 1:], (0, 1), value=False)
        final_state = self.rssm_step({'h': h[last], 'z': z[last]}, actions[last])
        arrivals = F.pad(features[:, 1:], (0, 0, 0, 1))
        arrivals[last] = torch.cat((final_state['h'], final_state['z']), dim=-1)

        reward_features = arrivals
        if self.cfg.world_model.use_text_goal:
            goal = self.encode_text_goal(text_goals, self.tokenizer, self.text_model)
            goal = self.goal_proj(goal)[:, None, :].expand(-1, steps, -1)
            reward_features = torch.cat((arrivals, goal), dim=-1)

        return {
            'reconstructions': self.decode_images(features),
            'rewards': self.reward_head(reward_features),
            'continues': self.continue_head(arrivals),
            'priors_logits': torch.stack([s['prior_logits'] for s in states], dim=1),
            'posts_logits': torch.stack([s['posterior_logits'] for s in states], dim=1),
        }

    # [Imagine method remains mostly the same, ensuring valid input shapes for heads]
    def preprocess_state(self, image):
        """Preprocess one observation image for the simulator."""
        image = torch.from_numpy(np.array(image, dtype=np.float32))
        return self.preprocess_image_batch(image).numpy()
    
    def compute_loss(self, output, images, rewards, dones, device, mask=None):
        """
        Compute the total loss for DreamerV3 model training.
        
        Args:
            output: Dictionary containing model outputs (reconstructions, rewards, continues, priors_logits, posts_logits)
            images: Ground truth images tensor
            rewards: Ground truth rewards tensor
            dones: Ground truth done flags tensor
            device: Device to perform computations on
            pred_coeff: Coefficient for prediction losses (reconstruction + reward + continue)
            dyn_coeff: Coefficient for dynamics loss
            rep_coeff: Coefficient for representation loss
        
        Returns:
            Dictionary containing:
                - total_loss: Combined weighted loss
                - recon_loss: Reconstruction loss
                - reward_loss: Reward prediction loss
                - continue_loss: Continue prediction loss
                - dyn_loss: Dynamics loss (KL divergence)
                - rep_loss: Representation loss (KL divergence)
        """
        # TODO: Part 3.2 - Implement DreamerV3 loss computation
        ## Compute reconstruction, reward, KL divergence losses and combine them

        if mask is None:
            mask = torch.ones_like(output['rewards'][..., 0], dtype=torch.bool)
        reconstructions = output['reconstructions'][mask]
        predicted_rewards = output['rewards'][mask]
        continues = output['continues'][mask].reshape(-1)
        prior_logits = output['priors_logits'][mask]
        posterior_logits = output['posts_logits'][mask]

        #################################
        ## KL-LOSSES
        #################################

        probs_prior = F.softmax(prior_logits,dim=-1)
        probs_posterior = F.softmax(posterior_logits,dim=-1)

        # Unimix for the logits before KL since we sample from unimixed distributions during training/planning
        num_classes = self.discrete_dim
        uniform = torch.ones_like(probs_prior) / num_classes
        unimix=0.01 # As per Dreamer Paper
        
        probs_prior = (1.0 - unimix) * probs_prior + unimix * uniform
        probs_posterior = (1.0 - unimix) * probs_posterior + unimix * uniform

        prior_dist = Categorical(probs=probs_prior, validate_args=False)
        posterior_dist = Categorical(probs=probs_posterior, validate_args=False)

        # detached to stop gradients
        prior_dist_detached = Categorical(probs=probs_prior.detach(), validate_args=False)
        posterior_dist_detached = Categorical(probs=probs_posterior.detach(), validate_args=False)

        # Dynamics loss: train the prior to resemble the posterior
        dyn_loss = kl_divergence(posterior_dist_detached,prior_dist) # Shape (B, stoch_dim)

        # Representation loss: train the posterior to make better/easier representations for the prior
        rep_loss = kl_divergence(posterior_dist, prior_dist_detached) # Shape (B, stoch_dim)

        # Sum across all the latent variable
        dyn_loss = dyn_loss.sum(dim=-1) # Shape (B,)
        rep_loss = rep_loss.sum(dim=-1) # Shape (B,)

        # Apply free bits
        free_nats = 1.0
        dyn_loss = dyn_loss.clamp_min(free_nats).mean()
        rep_loss = rep_loss.clamp_min(free_nats).mean()

        ##################################
        ## RECONSTRUCTION LOSS
        ##################################

        # Squared error, then sum over channels -> Height -> Width (..., C, H, W)
        per_frame = (reconstructions - images[mask]).square().sum(dim=(-3, -2, -1))
        recon_loss = per_frame.mean()

        ##################################
        ## REWARD LOSS
        ##################################

        target_rewards_dist = self.two_hot(rewards[mask].reshape(-1), self.reward_bins)

        # Reward head gives logits
        reward_loss = self.reward_loss(predicted_rewards, target_rewards_dist)

        ##################################
        ## CONTINUE LOSS
        ##################################

        target_continues = 1.0 - dones[mask].float().reshape(-1)
        continue_loss = self.continue_loss(continues, target_continues)

        #################################
        total_loss = (self.pred_coeff * recon_loss) + (self.pred_coeff * reward_loss) + (self.pred_coeff * continue_loss) + (self.dyn_coeff * dyn_loss) + (self.rep_coeff * rep_loss)

        return {
            'total_loss': total_loss,
            'recon_loss': recon_loss,
            'reward_loss': reward_loss,
            'continue_loss': continue_loss,
            'dyn_loss': dyn_loss,
            'rep_loss': rep_loss,
        }
