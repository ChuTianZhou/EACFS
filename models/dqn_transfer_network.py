"""
DQN特征转移网络 - 用于智能体间特征转移的强化学习策略
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from collections import deque
import random


class DQNTransferNetwork(nn.Module):
    """DQN特征转移网络 - 动作选择目标智能体"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.n_features = config.get('n_features', 100)
        self.n_agents = config.get('n_agents', 5)
        self.hidden_dim = config.get('dqn_hidden_dim', 256)
        self.device = torch.device('cpu')
        
        # 状态编码器：将特征掩码编码为状态表示
        self.state_encoder = nn.Sequential(
            nn.Linear(self.n_features, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Q网络：输出每个可能目标智能体的Q值
        self.q_network = nn.Sequential(
            nn.Linear(self.hidden_dim // 2, self.hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 4, self.n_agents)  # 输出每个智能体的Q值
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
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        encoded_state = self.state_encoder(state)
        q_values = self.q_network(encoded_state)
        
        return q_values
    
    def get_action(self, state: torch.Tensor, epsilon: float = 0.1, 
                   available_agents: Optional[List[int]] = None) -> int:
        with torch.no_grad():
            q_values = self.forward(state)
            
            if available_agents is not None:
                # 只考虑可用的智能体
                mask = torch.zeros_like(q_values)
                mask[0, available_agents] = 1.0
                q_values = q_values * mask
                # 将不可用的智能体Q值设为负无穷
                q_values[0, [i for i in range(self.n_agents) if i not in available_agents]] = float('-inf')
            
            if np.random.random() < epsilon:
                # 随机选择可用的智能体
                if available_agents is not None:
                    action = random.choice(available_agents)
                else:
                    action = random.randint(0, self.n_agents - 1)
            else:
                # 贪婪选择
                action = q_values.argmax(dim=-1).item()
            
            return action


class DQNTransferReplayBuffer:
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, 
                                               torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        
        return (torch.FloatTensor(state),
                torch.LongTensor(action),
                torch.FloatTensor(reward),
                torch.FloatTensor(next_state),
                torch.BoolTensor(done))
    
    def __len__(self):
        return len(self.buffer)


class DQNTransferTrainer:
    """DQN转移策略训练器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.n_features = config.get('n_features', 100)
        self.device = torch.device('cpu')
        
        # 创建DQN网络
        self.q_network = DQNTransferNetwork(config).to(self.device)
        self.target_q_network = DQNTransferNetwork(config).to(self.device)
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(),
            lr=config.get('dqn_lr', 0.001)
        )
        
        # 经验回放缓冲区
        self.replay_buffer = DQNTransferReplayBuffer(
            capacity=config.get('dqn_replay_size', 1000)
        )
        
        # 训练参数
        self.batch_size = config.get('dqn_batch_size', 32)
        self.gamma = config.get('dqn_gamma', 0.99)
        self.epsilon = config.get('dqn_epsilon', 0.1)
        self.epsilon_min = config.get('dqn_epsilon_min', 0.01)
        self.epsilon_decay = config.get('dqn_epsilon_decay', 0.995)
        self.target_update_freq = config.get('dqn_target_update_freq', 100)
        self.update_counter = 0
        
    def get_transfer_action(self, state: np.ndarray, available_agents: List[int]) -> int:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        return self.q_network.get_action(state_tensor, self.epsilon, available_agents)
    
    def store_experience(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train_step(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {'dqn_loss': 0.0}
        
        # 采样经验批次
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # 计算当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # 计算目标Q值
        with torch.no_grad():
            next_q_values = self.target_q_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # 计算损失
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 更新目标网络
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return {'dqn_loss': loss.item()}

