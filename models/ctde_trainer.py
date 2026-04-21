import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from collections import deque
import random
from .ctde_networks import GlobalCritic, ActorNetwork, CTDELoss


class CTDETrainer:
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.n_agents = config.get('n_agents', 5)
        self.obs_dim = config.get('state_dim', 56)
        self.action_dim = 3
        self.comm_dim = config.get('comm_size', 32)

        self.device = torch.device(config.get('device', 'cpu'))
        print(f"CTDE训练器使用设备: {self.device}")

        self.individual_critics = []
        self.target_individual_critics = []
        for i in range(self.n_agents):
            critic = GlobalCritic(config).to(self.device)
            target_critic = GlobalCritic(config).to(self.device)
            target_critic.load_state_dict(critic.state_dict())
            self.individual_critics.append(critic)
            self.target_individual_critics.append(target_critic)

        self.individual_actors = []
        self.target_individual_actors = []
        for i in range(self.n_agents):
            actor = ActorNetwork(config, agent_id=i).to(self.device)
            target_actor = ActorNetwork(config, agent_id=i).to(self.device)
            target_actor.load_state_dict(actor.state_dict())
            self.individual_actors.append(actor)
            self.target_individual_actors.append(target_actor)

        self.individual_critic_optimizers = []
        for i in range(self.n_agents):
            optimizer = optim.Adam(
                self.individual_critics[i].parameters(),
                lr=config.get('critic_lr', 0.001)
            )
            self.individual_critic_optimizers.append(optimizer)

        self.individual_actor_optimizers = []
        for i in range(self.n_agents):
            optimizer = optim.Adam(
                self.individual_actors[i].parameters(),
                lr=config.get('learning_rate', 0.001)
            )
            self.individual_actor_optimizers.append(optimizer)

        self.loss_fn = CTDELoss(config)
        self.gamma = config.get('gamma', 0.99)
        self.tau = config.get('target_update_tau', 0.01)
        self.batch_size = config.get('batch_size', 32)
        self.update_freq = config.get('update_freq', 4)
        self.actor_loss_scale = config.get('actor_loss_scale', 10.0)  # Actor损失放大因子

        self.training_stats = {
            'actor_losses': [],
            'advantages': [],
            'individual_critic_losses': [],
            'individual_actor_losses': []
        }

        self.individual_replay_buffers = []
        for i in range(self.n_agents):
            self.individual_replay_buffers.append(deque(maxlen=config.get('replay_buffer_size', 5000)))
        
    
    def collect_global_state(self, observations: List[np.ndarray], 
                           actions: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        global_observations = torch.FloatTensor(observations).unsqueeze(0).to(self.device)  # (1, n_agents, obs_dim)
        action_one_hot = torch.zeros(1, self.n_agents, self.action_dim).to(self.device)
        for i, action in enumerate(actions):
            action_one_hot[0, i, action] = 1.0
        global_actions = action_one_hot
        
        return global_observations, global_actions
    
    
    def compute_individual_values(self, observations: List[np.ndarray], 
                                actions: List[int]) -> List[torch.Tensor]:
        global_obs, global_actions = self.collect_global_state(observations, actions)
        
        individual_values = []
        for i in range(len(observations)):
            # 使用个体critic计算价值（基于全局状态）
            with torch.no_grad():
                value = self.individual_critics[i](global_obs, global_actions)
            individual_values.append(value)
        
        return individual_values
    
    def compute_advantages(self, rewards: List[float], 
                         observations: List[np.ndarray],
                         actions: List[int],
                         next_observations: List[np.ndarray],
                         next_actions: List[int],
                         dones: List[bool]) -> torch.Tensor:

        current_values = self.compute_individual_values(observations, actions)
        next_values = self.compute_individual_values(next_observations, next_actions)
        
        advantages = []
        for i, (reward, done, current_val, next_val) in enumerate(zip(rewards, dones, current_values, next_values)):
            target = reward + self.gamma * next_val.squeeze() * (not done)
            advantage = target - current_val.squeeze()
            advantages.append(advantage)
        
        return torch.stack(advantages)
    
    
    def add_experience_to_individual_buffer(self, agent_id: int,
                                          observation: np.ndarray,
                                          action: int,
                                          reward: float,
                                          next_observation: np.ndarray,
                                          done: bool,
                                          advantage: Optional[float] = None,
                                          td_error: Optional[float] = None):

        import time
        experience = {
            'observation': observation,
            'action': action,
            'reward': reward,
            'next_observation': next_observation,
            'done': done,
            'advantage': advantage,
            'td_error': td_error,
            'timestamp': time.time(),
            'age': 1  # 初始年龄为1
        }
        
        # 更新所有经验的年龄
        for exp in self.individual_replay_buffers[agent_id]:
            exp['age'] = exp.get('age', 1) + 1
        
        self.individual_replay_buffers[agent_id].append(experience)
    
    def train_individual_actors_from_replay(self) -> List[Dict[str, float]]:
        individual_stats = []
        
        for i in range(self.n_agents):
            # 获取智能体i的经验池
            replay_buffer = self.individual_replay_buffers[i]
            if len(replay_buffer) < self.batch_size:
                batch = list(replay_buffer)
            else:
                # 使用重要性采样
                batch = self._importance_sampling_from_buffer(replay_buffer, self.batch_size)
            
            observations = []
            actions = []
            advantages = []
            sample_weights = []
            
            for exp in batch:
                observations.append(exp['observation'])
                actions.append(exp['action'])
                if exp['advantage'] is not None:
                    advantages.append(exp['advantage'])
                else:
                    advantages.append(0.0)
                sample_weights.append(exp.get('sample_weight', 1.0))

            obs_tensor = torch.FloatTensor(np.array(observations)).to(self.device)
            action_tensor = torch.LongTensor(actions).to(self.device)
            advantage_tensor = torch.FloatTensor(advantages).to(self.device)
            sample_weight_tensor = torch.FloatTensor(sample_weights).to(self.device)

            self.individual_actor_optimizers[i].zero_grad()
            action_probs = self.individual_actors[i](obs_tensor)

            log_probs = F.log_softmax(action_probs, dim=1)
            selected_log_probs = log_probs.gather(1, action_tensor.unsqueeze(1)).squeeze(1)
            
            # 使用重要性采样权重校正损失
            weighted_advantages = advantage_tensor * sample_weight_tensor
            actor_loss = -(selected_log_probs * weighted_advantages).mean() * self.actor_loss_scale
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.individual_actors[i].parameters(), 1.0)
            self.individual_actor_optimizers[i].step()
            
            individual_stats.append({
                'actor_loss': actor_loss.item(),
                'replay_size': len(replay_buffer),
                'batch_size_used': len(batch),
                'all_experiences_used': len(batch) == len(replay_buffer),
                'avg_sample_weight': np.mean(sample_weights)
            })
        
        return individual_stats
    
    def _importance_sampling_from_buffer(self, replay_buffer: List[Dict], batch_size: int) -> List[Dict]:
        """从经验池中进行重要性采样"""
        if not replay_buffer:
            return []
        
        # 计算重要性权重
        importance_weights = self._calculate_importance_weights_for_buffer(replay_buffer)
        
        # 归一化权重
        total_weight = sum(importance_weights)
        if total_weight == 0:
            return random.sample(replay_buffer, min(batch_size, len(replay_buffer)))
        
        normalized_weights = [w / total_weight for w in importance_weights]
        
        # 使用numpy进行加权采样
        indices = np.random.choice(len(replay_buffer), size=min(batch_size, len(replay_buffer)), 
                                 replace=False, p=normalized_weights)
        
        # 计算采样权重并返回经验
        sampled_experiences = []
        for idx in indices:
            exp = replay_buffer[idx].copy()
            sampling_prob = normalized_weights[idx]
            exp['sample_weight'] = 1.0 / (sampling_prob * len(replay_buffer)) if sampling_prob > 0 else 1.0
            sampled_experiences.append(exp)
        
        return sampled_experiences
    
    def _calculate_importance_weights_for_buffer(self, replay_buffer: List[Dict]) -> List[float]:
        """计算经验池中经验的重要性权重"""
        weights = []
        
        for exp in replay_buffer:
            # 基于奖励的重要性
            reward_importance = abs(exp.get('reward', 0)) + 1e-8
            
            # 基于TD误差的重要性（处理None值）
            td_error = exp.get('td_error', 0)
            td_error_importance = abs(td_error) + 1e-8 if td_error is not None else 1e-8
            
            # 基于优势的重要性（处理None值）
            advantage = exp.get('advantage', 0)
            advantage_importance = abs(advantage) + 1e-8 if advantage is not None else 1e-8
            
            # 基于时间的重要性（新经验更重要）
            age = exp.get('age', 1)
            time_importance = 1.0 / (age + 1)
            
            # 综合权重
            total_importance = (reward_importance * 0.3 + 
                              td_error_importance * 0.3 + 
                              advantage_importance * 0.3 + 
                              time_importance * 0.1)
            
            weights.append(total_importance)
        
        return weights
    
    
    def train_step(self, observations: List[np.ndarray],
                  actions: List[int],
                  rewards: List[float],
                  next_observations: List[np.ndarray],
                  dones: List[bool]) -> Dict[str, float]:

        next_actions = self.get_actions(next_observations, epsilon=0.0)  # 使用贪婪策略

        advantages = self.compute_advantages(rewards, observations, actions, next_observations, next_actions, dones)

        individual_critic_losses = self.update_individual_critics(rewards, observations, actions, next_observations, next_actions, dones)

        advantages_list = advantages.detach().cpu().numpy().tolist()
        for i in range(len(observations)):
            self.add_experience_to_individual_buffer(
                agent_id=i,
                observation=observations[i],
                action=actions[i],
                reward=rewards[i],
                next_observation=next_observations[i],
                done=dones[i],
                advantage=advantages_list[i],
                td_error=None  # 个体critic不计算TD误差
            )
        
        # 从个体经验池训练个体actor网络
        individual_actor_stats = self.train_individual_actors_from_replay()
        
        # 软更新目标网络（每一步都更新）
        self.update_target_networks()
        
        # 记录统计信息
        avg_actor_loss = np.mean([stats['actor_loss'] for stats in individual_actor_stats])
        self.training_stats['actor_losses'].append(avg_actor_loss)
        self.training_stats['advantages'].append(advantages.mean().item())
        
        # 记录个体critic损失
        if 'individual_critic_losses' not in self.training_stats:
            self.training_stats['individual_critic_losses'] = []
        self.training_stats['individual_critic_losses'].append(individual_critic_losses)
        
        # 记录个体actor损失
        if 'individual_actor_losses' not in self.training_stats:
            self.training_stats['individual_actor_losses'] = []
        self.training_stats['individual_actor_losses'].append([stats['actor_loss'] for stats in individual_actor_stats])
        
        return {
            'actor_loss': avg_actor_loss,
            'advantage': advantages.mean().item(),
            'individual_critic_losses': individual_critic_losses,
            'individual_actor_losses': [stats['actor_loss'] for stats in individual_actor_stats],
            'individual_actor_stats': individual_actor_stats,
        }

    def update_individual_critics(self, rewards: List[float],
                                observations: List[np.ndarray],
                                actions: List[int],
                                next_observations: List[np.ndarray],
                                next_actions: List[int],
                                dones: List[bool]) -> List[float]:

        global_obs, global_actions = self.collect_global_state(observations, actions)
        next_global_obs, next_global_actions = self.collect_global_state(next_observations, next_actions)
        
        individual_losses = []
        
        for i in range(len(rewards)):
            # 计算当前和下一价值（基于全局状态）
            current_value = self.individual_critics[i](global_obs, global_actions)
            with torch.no_grad():
                next_value = self.target_individual_critics[i](next_global_obs, next_global_actions)
            
            # 计算TD目标
            target = rewards[i] + self.gamma * next_value.squeeze() * (not dones[i])
            
            # 计算损失
            critic_loss = F.mse_loss(current_value.squeeze(), target)
            
            # 反向传播
            self.individual_critic_optimizers[i].zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.individual_critics[i].parameters(), 1.0)
            self.individual_critic_optimizers[i].step()
            
            individual_losses.append(critic_loss.item())
        
        return individual_losses
    
    def update_target_networks(self):
        """更新目标网络"""
        # 软更新个体评论家
        for i in range(self.n_agents):
            for target_param, param in zip(self.target_individual_critics[i].parameters(), self.individual_critics[i].parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        # 软更新个体演员
        for i in range(self.n_agents):
            for target_param, param in zip(self.target_individual_actors[i].parameters(), self.individual_actors[i].parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    

    
    def get_actions(self, observations: List[np.ndarray],epsilon) -> List[int]:
        actions = []
        epsilon_floor = float(self.config.get('epsilon_min_floor', 0.08))
        eps_eff = max(epsilon, epsilon_floor)

        for i in range(self.n_agents):
            obs_tensor = torch.FloatTensor(observations[i]).unsqueeze(0).to(self.device)
            with torch.no_grad():
                # 使用个体actor网络
                action_probs = self.individual_actors[i](obs_tensor)
                probs = action_probs.squeeze(0)

                # epsilon-greedy 与采样结合
                if np.random.random() < eps_eff:
                    action = int(np.random.randint(0, probs.shape[-1]))
                else:
                    dist = torch.distributions.Categorical(probs=probs)
                    action = int(dist.sample().item())

            actions.append(action)

        return actions
    def load_models(self, checkpoint: Dict[str, Any]):

        for i, state_dict in enumerate(checkpoint['individual_critics_state_dicts']):
            self.individual_critics[i].load_state_dict(state_dict)
            print(f"已加载个体critic {i}")
        
        # 加载target critic模型
        for i, state_dict in enumerate(checkpoint['target_individual_critics_state_dicts']):
            self.target_individual_critics[i].load_state_dict(state_dict)
            print(f"已加载目标critic {i}")
        
        # 加载critic优化器
        for i, state_dict in enumerate(checkpoint['individual_critic_optimizers_state_dicts']):
            self.individual_critic_optimizers[i].load_state_dict(state_dict)
            print(f"已加载critic优化器 {i}")
        
        # 加载actor模型
        for i, state_dict in enumerate(checkpoint['individual_actors_state_dicts']):
            self.individual_actors[i].load_state_dict(state_dict)
            print(f"已加载个体actor {i}")
        
        # 加载target actor模型
        for i, state_dict in enumerate(checkpoint['target_individual_actors_state_dicts']):
            self.target_individual_actors[i].load_state_dict(state_dict)
            print(f"已加载目标actor {i}")
        
        # 加载actor优化器
        for i, state_dict in enumerate(checkpoint['individual_actor_optimizers_state_dicts']):
            self.individual_actor_optimizers[i].load_state_dict(state_dict)
            print(f"已加载actor优化器 {i}")
        
        # 加载训练统计信息
        if 'training_stats' in checkpoint:
            self.training_stats = checkpoint['training_stats']
            print("已加载训练统计信息")
        
        print("CTDE模型加载完成")
        
    def save_models(self, path: str):
        """保存所有模型"""
        checkpoint = {
            'individual_critics_state_dicts': [c.state_dict() for c in self.individual_critics],
            'target_individual_critics_state_dicts': [c.state_dict() for c in self.target_individual_critics],
            'individual_critic_optimizers_state_dicts': [opt.state_dict() for opt in self.individual_critic_optimizers],
            'individual_actors_state_dicts': [a.state_dict() for a in self.individual_actors],
            'target_individual_actors_state_dicts': [a.state_dict() for a in self.target_individual_actors],
            'individual_actor_optimizers_state_dicts': [opt.state_dict() for opt in self.individual_actor_optimizers],
            'training_stats': self.training_stats,
            'config': self.config
        }
        torch.save(checkpoint, path)
