"""
基础智能体类
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from typing import Dict, Any, List, Tuple, Optional


class BaseAgent:
    """基础智能体类 - 无经验回放版本"""
    
    def __init__(self, config: Dict[str, Any], agent_id: int):
        """
        初始化基础智能体
        
        Args:
            config: 配置字典
            agent_id: 智能体ID
        """
        self.config = config
        self.agent_id = agent_id
        
        # 处理设备配置
        device_config = config.get('device', 'cpu')
        if device_config == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device_config)
        
        # 强化学习参数
        self.learning_rate = config.get('learning_rate', 0.001)
        self.gamma = config.get('gamma', 0.99)
        self.epsilon = config.get('epsilon', 0.1)
        self.epsilon_decay = config.get('epsilon_decay', 0.995)
        self.epsilon_min = config.get('epsilon_min', 0.01)
        
        # 时序训练参数
        self.sequence_length = config.get('sequence_length', 10)
        
        # Episode内时序缓冲区（只保留当前Episode的步骤）
        self.current_episode_steps = []
        
        # 注意：不存储历史Episode，只保留当前Episode的时序信息
        
        # 训练统计
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'losses': [],
            'epsilons': []
        }
    
    def add_episode_step(self, state: np.ndarray, action: int, reward: float, 
                         next_state: np.ndarray, done: bool) -> None:
        """
        添加Episode中的一个步骤
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态
            done: 是否结束
        """
        self.current_episode_steps.append((state, action, reward, next_state, done))
    
    def get_episode_training_data(self) -> Optional[Tuple]:
        """
        获取当前Episode的时序训练数据
        
        Returns:
            时序训练数据或None（如果数据不足）
        """
        if len(self.current_episode_steps) < self.sequence_length:
            return None
        
        # 返回最近的sequence_length个步骤
        recent_steps = self.current_episode_steps[-self.sequence_length:]
        
        # 解包数据
        states, actions, rewards, next_states, dones = zip(*recent_steps)
        
        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones))

    def get_full_episode_data(self) -> Optional[Tuple]:
        """
        获取当前Episode的完整时序训练数据（不截断）。
        Returns:
            (states, actions, rewards, next_states, dones) 或 None（若无步骤）
        """
        if len(self.current_episode_steps) == 0:
            return None
        states, actions, rewards, next_states, dones = zip(*self.current_episode_steps)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def clear_episode_steps(self) -> None:
        """清空当前Episode的步骤（Episode结束后调用）"""
        self.current_episode_steps.clear()
    
    def get_episode_length(self) -> int:
        """获取当前Episode的长度"""
        return len(self.current_episode_steps)
    
    def select_action(self, state: torch.Tensor, epsilon: Optional[float] = None) -> int:
        """
        选择动作
        
        Args:
            state: 当前状态
            epsilon: 探索率
            
        Returns:
            选择的动作
        """
        if epsilon is None:
            epsilon = self.epsilon
        
        if random.random() < epsilon:
            return random.randint(0, 2)  # 3个动作
        else:
            with torch.no_grad():
                q_values = self.get_q_values(state)
                return q_values.argmax().item()
    
    def get_q_values(self, state: torch.Tensor) -> torch.Tensor:
        """
        获取Q值（子类实现）
        
        Args:
            state: 当前状态
            
        Returns:
            Q值
        """
        raise NotImplementedError
    
    def train(self) -> float:
        """
        训练智能体（子类实现）
        
        Returns:
            训练损失
        """
        raise NotImplementedError
    
    def update_epsilon(self):
        """更新探索率"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save_model(self, path: str):
        """保存模型（子类实现）"""
        raise NotImplementedError
    
    def load_model(self, path: str):
        """加载模型（子类实现）"""
        raise NotImplementedError
    
    def get_agent_info(self) -> Dict[str, Any]:
        """获取智能体信息"""
        return {
            'agent_id': self.agent_id,
            'epsilon': self.epsilon,
            'device': str(self.device),
            'experience_replay': 'disabled'  # 明确标记经验回放已禁用
        }
    
    def get_training_stats(self) -> Dict[str, Any]:
        """获取训练统计"""
        return self.training_stats.copy()
    
    def reset_training_stats(self):
        """重置训练统计"""
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'losses': [],
            'epsilons': []
        } 