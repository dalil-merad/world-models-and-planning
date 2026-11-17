import torch
import torch.nn as nn
import numpy as np
from dreamerV3 import GRPBase


class SimpleWorldModel(GRPBase):
    """
    Simple world model that predicts the next pose and reward given current pose and action.
    
    Architecture:
    - Takes current pose (7-d) + normalized action
    - Simple MLP to predict next pose (7-d) and reward (scalar)
    """
    
    def __init__(self, 
                 action_dim=7,
                 pose_dim=7,
                 hidden_dim=256,
                 cfg=None):
        # TODO: Part 1.1 - Initialize SimpleWorldModel architecture
        ## Define the feature network and output heads (pose and reward)
        super().__init__(cfg)
        self.pose_dim = pose_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.wm = nn.Sequential(
                    nn.Linear(pose_dim + action_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, pose_dim + 1)  # Output: next_pose (pose_dim) + reward (1)
                )
        self.loss = nn.MSELoss()
        self.device = cfg.device

    def forward(self, pose, action):
        """
        Forward pass to predict next pose and reward.
        
        Args:
            pose: Pose tensor of shape (B, pose_dim) or (B, T, pose_dim), normalized
            action: Action tensor of shape (B, action_dim) or (B, T, action_dim), normalized
        
        Returns:
            next_pose_pred: Predicted normalized pose (B, pose_dim) or (B, T, pose_dim)
            reward_pred: Predicted reward (B, 1) or (B, T, 1)
        """
        # TODO: Part 1.1 - Implement forward pass
        ## Concatenate pose and action, pass through feature network and output heads
        input = torch.cat((pose, action), dim=-1)  # Shape: (B, pose_dim + action_dim) or (B, T, pose_dim + action_dim)
        output = self.wm(input)
        next_pose_pred = output[...,:-1]
        reward_pred = output[...,-1:]

        return next_pose_pred, reward_pred

    def predict_next_pose(self, pose, action):
        """
        Convenience method to predict next pose and reward, decoding pose to original space.
        
        Args:
            pose: Normalized pose (7-d vector or batch)
            action: Action in original space (will be encoded)
        
        Returns:
            next_pose: Pose in original space
            reward: Predicted reward
        """
        # TODO: Part 1.1 - Implement prediction method
        ## Encode action, call forward, and decode pose to original space
        
        encoded_action = self.encode_action(action)

        # Forward pass (with torch.no_grad??????)
        next_pose_encoded, reward = self.forward(pose, encoded_action)

        next_pose = self.decode_pose(next_pose_encoded)

        return next_pose,reward
        
    def compute_loss(self, pred_pose, target_pose, pred_reward=None, target_reward=None):
        """
        Compute MSE loss between predicted and target pose and reward.
        
        Args:
            pose: Current pose tensor (B, pose_dim) or (B, T, pose_dim), normalized
            action: Action tensor (B, action_dim) or (B, T, action_dim), normalized
            target_pose: Target pose tensor (B, pose_dim) or (B, T, pose_dim), normalized
            target_reward: Target reward tensor (B, 1) or (B, T, 1), optional
        
        Returns:
            Dictionary with pose_loss, optional reward_loss, and total_loss.
        """
        # TODO: Part 1.2 - Implement SimpleWorldModel loss computation
        ## Compute MSE loss for pose and reward predictions
        
        pose_loss = self.loss(pred_pose, target_pose)
        losses = {'pose_loss': pose_loss}
        loss = pose_loss
        if target_reward is not None:
            reward_loss = self.loss(pred_reward, target_reward)
            losses['reward_loss'] = reward_loss
            loss = loss + reward_loss
        losses['total_loss'] = loss
        return losses
