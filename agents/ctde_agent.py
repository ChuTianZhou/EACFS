"""
CTDE智能体 - 集中式训练分散式执行智能体
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from typing import Dict, Any, Optional, Tuple, List
from collections import deque

from .base_agent import BaseAgent
from models.ctde_networks import ActorNetwork, CTDELoss


class CTDEAgent(BaseAgent):
    """CTDE智能体 - 支持集中式训练和分散式执行"""
    
    def __init__(self, config: Dict[str, Any], agent_id: int, 
                 shared_actor: Optional[ActorNetwork] = None):
        """
        初始化CTDE智能体
        
        Args:
            config: 配置字典
            agent_id: 智能体ID
            shared_actor: 共享的演员网络（用于参数共享）
        """
        super(CTDEAgent, self).__init__(config, agent_id)
        
        # 演员网络（共享或独立）
        if shared_actor is not None:
            self.actor = shared_actor
            self.target_actor = ActorNetwork(config, agent_id).to(self.device)
            self.target_actor.load_state_dict(self.actor.state_dict())
        else:
            self.actor = ActorNetwork(config, agent_id).to(self.device)
            self.target_actor = ActorNetwork(config, agent_id).to(self.device)
            self.target_actor.load_state_dict(self.actor.state_dict())
        
        # 优化器（仅主智能体负责优化共享网络）
        if shared_actor is None or agent_id == 0:
            self.actor_optimizer = optim.Adam(
                self.actor.parameters(), 
                lr=self.learning_rate
            )
        else:
            self.actor_optimizer = None
        
        # 损失函数
        self.loss_fn = CTDELoss(config)
        
        # 目标网络更新参数
        self.target_update_freq = config.get('target_update_freq', 100)
        self.update_counter = 0
        
        # 独立的经验回放缓冲区（每个智能体都有自己的经验池）
        self.individual_replay_buffer = deque(maxlen=config.get('individual_replay_size', 5000))
        
        # 已移除通信历史
        
        # 动作数量
        self.n_actions = 3
        
        # 软更新参数
        self.tau = config.get('target_update_tau', 0.01)
    
    def get_action_probs(self, observation: np.ndarray) -> Tuple[np.ndarray]:
        """
        获取动作概率分布
        
        Args:
            observation: 观察向量 (56维)
            
            
        Returns:
            action_probs: 动作概率分布
        """
        # 转换为张量
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_probs = self.actor(obs_tensor)
        
        return action_probs.cpu().numpy().squeeze()
    
    def select_action(self, observation: np.ndarray, 
                     epsilon: Optional[float] = None) -> int:
        """
        选择动作（分散式执行）
        
        Args:
            observation: 观察向量
            epsilon: 探索率
            
        Returns:
            action: 选择的动作
        """
        if epsilon is None:
            epsilon = self.epsilon
        
        action_probs = self.get_action_probs(observation)
        
        if np.random.random() < epsilon:
            # 随机动作
            action = np.random.randint(0, self.n_actions)
        else:
            # 贪婪动作
            action = np.argmax(action_probs)
        
        return action
    
    def select_action_independent(self, states_batch: torch.Tensor) -> torch.Tensor:
        """
        独立选择动作（用于批量处理多个智能体）
        
        Args:
            states_batch: 所有智能体的状态张量 (n_agents, state_dim)
            
            
        Returns:
            actions: 所有智能体的动作张量 (n_agents,)
        """
        self.actor.eval()
        with torch.no_grad():
            # 获取动作概率分布
            action_probs = self.actor(states_batch)
            
            # 使用epsilon-greedy策略选择动作
            if np.random.random() < self.epsilon:
                # 随机动作
                actions = torch.randint(0, self.n_actions, (states_batch.size(0),), device=self.device)
            else:
                # 贪婪动作
                actions = torch.argmax(action_probs, dim=1)
        
        return actions
    
    def store_experience(self, observation: np.ndarray, action: int, reward: float,
                       next_observation: np.ndarray, done: bool,
                       td_error: Optional[float] = None, action_prob: Optional[float] = None):
        """
        存储经验（支持优先级经验回放）
        
        Args:
            observation: 当前观察
            action: 执行的动作
            reward: 获得的奖励
            next_observation: 下一观察
            done: 是否结束
            td_error: TD误差，用于计算优先级
            action_prob: 动作概率，用于计算探索价值
        """
        import time
        experience = {
            'observation': observation,
            'action': action,
            'reward': reward,
            'next_observation': next_observation,
            'done': done,
            'agent_id': self.agent_id,
            'td_error': td_error,
            'action_prob': action_prob,
            'timestamp': time.time(),
            'age': 1  # 初始年龄为1
        }
        
        # 更新所有经验的年龄
        for exp in self.experience_buffer:
            exp['age'] = exp.get('age', 1) + 1
        
        # 同时添加到原有缓冲区（保持兼容性）
        self.experience_buffer.append(experience)
    
    def get_experience_batch(self, batch_size: int) -> Optional[Dict[str, Any]]:
        """
        获取经验批次（使用重要性采样）
        
        Args:
            batch_size: 批次大小
            
        Returns:
            经验批次字典或None
        """
        if len(self.experience_buffer) < batch_size:
            return None
        
        # 计算重要性权重
        importance_weights = self._calculate_importance_weights(self.experience_buffer)
        
        # 基于重要性权重进行采样
        experiences = self._importance_sampling(self.experience_buffer, importance_weights, batch_size)
        
        if not experiences:
            return None
        
        # 转换为张量
        observations = torch.FloatTensor([exp['observation'] for exp in experiences]).to(self.device)
        actions = torch.LongTensor([exp['action'] for exp in experiences]).to(self.device)
        rewards = torch.FloatTensor([exp['reward'] for exp in experiences]).to(self.device)
        next_observations = torch.FloatTensor([exp['next_observation'] for exp in experiences]).to(self.device)
        dones = torch.BoolTensor([exp['done'] for exp in experiences]).to(self.device)
        
        # 计算采样权重（用于重要性采样校正）
        sample_weights = torch.FloatTensor([exp.get('sample_weight', 1.0) for exp in experiences]).to(self.device)
        
        return {
            'observations': observations,
            'actions': actions,
            'rewards': rewards,
            'next_observations': next_observations,
            'dones': dones,
            'sample_weights': sample_weights
        }
    
    def _calculate_importance_weights(self, experiences: List[Dict]) -> List[float]:
        """计算经验的重要性权重"""
        weights = []
        
        for exp in experiences:
            # 基于奖励的重要性
            reward_importance = abs(exp['reward']) + 1e-8
            
            # 基于TD误差的重要性（如果有的话）
            td_error_importance = abs(exp.get('td_error', 0)) + 1e-8
            
            # 基于探索的重要性（动作概率越接近0.5，探索价值越高）
            action_prob = exp.get('action_prob', 0.5)
            exploration_importance = 1.0 - abs(action_prob - 0.5) * 2 + 1e-8
            
            # 基于时间的重要性（新经验更重要）
            age = exp.get('age', 1)
            time_importance = 1.0 / (age + 1)
            
            # 综合权重
            total_importance = (reward_importance * 0.4 + 
                              td_error_importance * 0.3 + 
                              exploration_importance * 0.2 + 
                              time_importance * 0.1)
            
            weights.append(total_importance)
        
        return weights
    
    def _importance_sampling(self, experiences: List[Dict], weights: List[float], batch_size: int) -> List[Dict]:
        """基于重要性权重进行采样"""
        if not experiences or not weights:
            return []
        
        # 归一化权重
        total_weight = sum(weights)
        if total_weight == 0:
            # 如果所有权重都为0，使用均匀采样
            return random.sample(experiences, min(batch_size, len(experiences)))
        
        normalized_weights = [w / total_weight for w in weights]
        
        # 使用numpy进行加权采样
        indices = np.random.choice(len(experiences), size=min(batch_size, len(experiences)), 
                                 replace=False, p=normalized_weights)
        
        # 计算采样权重（用于重要性采样校正）
        sampled_experiences = []
        for idx in indices:
            exp = experiences[idx].copy()
            # 计算采样概率的倒数作为校正权重
            sampling_prob = normalized_weights[idx]
            exp['sample_weight'] = 1.0 / (sampling_prob * len(experiences)) if sampling_prob > 0 else 1.0
            sampled_experiences.append(exp)
        
        return sampled_experiences
    
    def compute_actor_loss(self, batch: Dict[str, torch.Tensor], 
                          advantages: torch.Tensor) -> torch.Tensor:
        """
        计算演员损失
        
        Args:
            batch: 经验批次
            advantages: 优势函数值
            
        Returns:
            演员损失
        """
        observations = batch['observations']
        actions = batch['actions']
        
        # 获取动作概率
        action_probs = self.actor(observations)
        
        # 计算熵
        entropy = -(action_probs * torch.log(action_probs + 1e-8)).sum(dim=-1)
        
        # 计算损失
        selected_action_probs = action_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        actor_loss = self.loss_fn.compute_actor_loss(selected_action_probs, advantages, entropy)
        
        return actor_loss
    
    def update_actor(self, batch: Dict[str, torch.Tensor], 
                    advantages: torch.Tensor) -> float:
        """
        更新演员网络
        
        Args:
            batch: 经验批次
            advantages: 优势函数值
            
        Returns:
            损失值
        """
        if self.actor_optimizer is None:
            return 0.0
        
        self.actor_optimizer.zero_grad()
        
        actor_loss = self.compute_actor_loss(batch, advantages)
        actor_loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        
        self.actor_optimizer.step()
        
        return actor_loss.item()
    
    
    def update_target_network(self):
        """更新目标网络"""
        if self.actor_optimizer is not None:
            # 软更新
            for target_param, param in zip(self.target_actor.parameters(), self.actor.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def train(self) -> Dict[str, float]:
        """
        训练智能体
        
        Returns:
            训练损失字典
        """
        # 这里主要用于兼容性，实际训练在CTDETrainer中进行
        return {
            'actor_loss': 0.0
        }
    
    def save_model(self, path: str):
        """保存模型"""
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'target_actor_state_dict': self.target_actor.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict() if self.actor_optimizer else None,
            'epsilon': self.epsilon,
            'agent_id': self.agent_id,
            'config': self.config
        }
        torch.save(checkpoint, path)
    
    def load_model(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.target_actor.load_state_dict(checkpoint['target_actor_state_dict'])
        
        if self.actor_optimizer and checkpoint['actor_optimizer_state_dict']:
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        
        self.epsilon = checkpoint.get('epsilon', self.epsilon)
    
    def get_agent_info(self) -> Dict[str, Any]:
        """获取智能体信息"""
        info = super().get_agent_info()
        info.update({
            'ctde_implementation': True,
            'has_actor_optimizer': self.actor_optimizer is not None,
            'individual_replay_size': len(self.individual_replay_buffer)
        })
        return info
    
    def clear_experience_buffer(self):
        """清空经验缓冲区"""
        # 清空独立经验池
        self.individual_replay_buffer.clear()
    
    def clear_individual_replay_buffer(self):
        """清空独立经验池"""
        self.individual_replay_buffer.clear()
    
    def get_individual_replay_size(self) -> int:
        """获取独立经验池大小"""
        return len(self.individual_replay_buffer)
    
    def get_individual_replay_info(self) -> Dict[str, Any]:
        """获取独立经验池信息"""
        if len(self.individual_replay_buffer) == 0:
            return {
                'size': 0,
                'avg_reward': 0.0,
                'avg_action_distribution': [0.33, 0.33, 0.34]
            }
        
        # 计算平均奖励
        rewards = [exp['reward'] for exp in self.individual_replay_buffer]
        avg_reward = np.mean(rewards)
        
        # 计算动作分布
        actions = [exp['action'] for exp in self.individual_replay_buffer]
        action_counts = [actions.count(i) for i in range(self.n_actions)]
        total_actions = len(actions)
        action_distribution = [count / total_actions for count in action_counts]
        
        return {
            'size': len(self.individual_replay_buffer),
            'avg_reward': avg_reward,
            'avg_action_distribution': action_distribution
        }
    
    
    
    
    def reset_hidden_states(self):
        """重置隐藏状态"""
        # CTDE智能体不使用隐藏状态，所以这个方法为空
        pass
    
    
    
    
    def add_individual_experience(self, state, action, reward, next_state, done, advantage=None, td_error=None):
        """
        添加单个经验到独立经验池
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态
            done: 是否结束
            advantage: 优势函数值（用于actor学习）
            td_error: TD误差（用于优先级采样）
        """
        experience = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'advantage': advantage  # 存储优势函数值
        }
        
        # 添加到独立经验池
        self.individual_replay_buffer.append(experience)
        
    
    
    def train_from_individual_replay(self) -> Optional[float]:
        """
        从独立经验池进行批量训练
        
        Returns:
            训练损失
        """
        if len(self.individual_replay_buffer) < self.config.get('min_replay_size', 32):
            return None
        
        if self.actor_optimizer is None:
            return None
        
        # 随机采样一批经验
        batch_size = min(self.config.get('batch_size', 32), len(self.individual_replay_buffer))
        batch = random.sample(self.individual_replay_buffer, batch_size)
        
        # 转换为张量
        states = torch.FloatTensor([exp['state'] for exp in batch]).to(self.device)
        actions = torch.LongTensor([exp['action'] for exp in batch]).to(self.device)
        rewards = torch.FloatTensor([exp['reward'] for exp in batch]).to(self.device)
        
        # 使用经验中存储的优势函数
        stored_advantages = [exp.get('advantage', None) for exp in batch]
        if all(adv is not None for adv in stored_advantages):
            advantages = torch.FloatTensor(stored_advantages).to(self.device)
        else:
            # 如果没有存储的优势函数，使用奖励作为后
            advantages = rewards.detach().float()
        
        # 准备批次数据
        batch_data = {
            'observations': states,
            'actions': actions,
        }
        
        # 计算演员损失（使用优势函数）
        loss = self.compute_actor_loss(batch_data, advantages)
        
        # 反向传播和优化
        self.actor_optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        
        self.actor_optimizer.step()
        
        return loss.item()
    
