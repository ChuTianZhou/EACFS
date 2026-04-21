"""
CTDE框架网络组件 - 集中式训练分散式执行
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple, List
import numpy as np


class GlobalCritic(nn.Module):
    """全局评论家网络 - 集中式训练"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.n_agents = config.get('n_agents', 5)
        self.obs_dim = config.get('state_dim', 56)  # 观察维度（56维观察向量）
        self.action_dim = 3  # 动作维度
        
        # 全局状态编码器
        global_input_dim = self.n_agents * (self.obs_dim + self.action_dim)
        self.global_state_encoder = nn.Sequential(
            nn.Linear(global_input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128)
        )
        
        # 移除评论家注意力，直接使用编码后的全局表示
        
        # 全局价值网络
        self.value_network = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)  # 输出全局价值
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, global_observations: torch.Tensor, 
                global_actions: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            global_observations: 全局观察 (batch_size, n_agents, obs_dim)
            global_actions: 全局动作 (batch_size, n_agents, action_dim)
            
        Returns:
            global_values: 全局价值 (batch_size, 1)
        """
        batch_size, n_agents, _ = global_observations.shape
        
        # 拼接所有智能体的观察和动作
        agent_states = torch.cat([
            global_observations, 
            global_actions
        ], dim=-1)  # (batch_size, n_agents, obs_dim + action_dim)
        
        # 展平为全局状态
        global_state = agent_states.view(batch_size, -1)  # (batch_size, n_agents * (obs_dim + action_dim))
        
        # 全局状态编码
        encoded_state = self.global_state_encoder(global_state)  # (batch_size, 128)
        
        # 直接使用编码后的全局表示
        attended_state = encoded_state  # (batch_size, 128)
        
        # 计算全局价值
        global_value = self.value_network(attended_state)  # (batch_size, 1)
        
        return global_value



class ActorNetwork(nn.Module):
    """智能体演员网络 - 分散式执行"""
    
    def __init__(self, config: Dict[str, Any], agent_id: int):
        super().__init__()
        self.config = config
        self.agent_id = agent_id
        self.obs_dim = config.get('state_dim', 56)  # 观察维度
        self.action_dim = 3  # 动作维度
        
        # 观察编码器
        self.obs_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64)
        )
        
        # 策略网络
        self.policy_network = nn.Sequential(
            nn.Linear(64, 128),  # 仅观察
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.action_dim),
            nn.Softmax(dim=-1)  # 输出动作概率
        )

        # 令注意力token也可直接进入策略头（独立于观测编码器的分支）
        self.token_policy_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.action_dim),
            nn.Softmax(dim=-1)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            observation: 智能体观察 (batch_size, obs_dim)
            
        Returns:
            action_probs: 动作概率 (batch_size, action_dim)
        """
        # 编码观察
        obs_encoded = self.obs_encoder(observation)  # (batch_size, 64)
        
        # 计算动作概率
        action_probs = self.policy_network(obs_encoded)  # (batch_size, action_dim)
        
        return action_probs

    def forward_from_token(self, token: torch.Tensor) -> torch.Tensor:
        """
        直接从注意力后的每智能体token得到动作概率。
        Args:
            token: (batch_size, 128)
        Returns:
            action_probs: (batch_size, action_dim)
        """
        x = self.token_policy_head(token)
        return x
    
    def get_action(self, observation: torch.Tensor, 
                   epsilon: float = 0.1) -> int:
        """
        获取动作（用于执行）
        
        Args:
            observation: 智能体观察 (1, obs_dim)
            epsilon: 探索率
            
        Returns:
            action: 选择的动作
        """
        with torch.no_grad():
            action_probs = self.forward(observation)
            
            if np.random.random() < epsilon:
                # 随机动作
                action = np.random.randint(0, self.action_dim)
            else:
                # 贪婪动作
                action = action_probs.argmax(dim=-1).item()
            
            return action


class CTDELoss(nn.Module):
    """CTDE损失函数"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.gamma = config.get('gamma', 0.99)
        self.lambda_coordination = config.get('lambda_coordination', 0.05)
        self.entropy_coef = config.get('entropy_coef', 0.01)
    
    def compute_critic_loss(self, global_values: torch.Tensor, 
                           rewards: torch.Tensor, 
                           next_global_values: torch.Tensor, 
                           dones: torch.Tensor) -> torch.Tensor:
        """计算评论家损失"""
        targets = rewards + self.gamma * next_global_values * (1 - dones)
        return F.mse_loss(global_values, targets.detach())
    
    def compute_actor_loss(self, action_probs: torch.Tensor, 
                          advantages: torch.Tensor, 
                          entropy: torch.Tensor) -> torch.Tensor:
        """计算演员损失"""
        policy_loss = -(action_probs * advantages.detach()).mean()
        entropy_loss = -entropy.mean()
        return policy_loss + self.entropy_coef * entropy_loss
    
    
