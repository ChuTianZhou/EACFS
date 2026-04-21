import torch
import numpy as np
import time
from tqdm import tqdm
from typing import Dict, Any, List, Optional, Tuple
from config.config import get_config
from data_processing.data_loader import DataLoader, Dataset
from data_processing.feature_grouping import FeatureGrouping
from environment.feature_env import FeatureSelectionEnvironment
from agents.agent_factory import AgentFactory
from utils.helpers import (
    set_seed, create_directory, save_json, get_timestamp,
    plot_training_curves, format_time
)
from utils.evaluation import evaluate_feature_selection, generate_feature_selection_report
from utils.plotting import TrainingPlotter
from utils.reward_designer import RewardDesigner
import os


class FeatureSelectionRL:
    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # 处理设备配置
        device_config = config.get('device', 'cpu')
        if device_config == 'auto':
            device_config = 'cpu'  # 迁移至CPU，默认使用cpu
            
        self.device = torch.device(device_config)
        print(f"使用设备: {self.device}")

        set_seed(config.get('random_state', 42))
        timestamp = get_timestamp()
        self.results_dir = os.path.join(
            config.get('log_dir', 'results'),
            f"feature_selection_rl_{timestamp}"
        )
        create_directory(self.results_dir)

        # 保存配置
        save_json(config, os.path.join(self.results_dir, 'config.json'))

        # 初始化组件
        self.dataset = None
        self.feature_grouping = None
        self.environment = None
        self.agents = {}
        self.agents_list = []
        self.trainer = None

        # 初始化奖励设计器
        self.reward_designer = RewardDesigner(config)

        # 训练历史
        self.training_history = []

        # 特征转移记录
        self.transfer_counts_per_episode = []  # 每个episode的转移次数
        self.transfer_matrix = None  # 智能体间转移矩阵

        # 绘图工具
        self.plotter = TrainingPlotter(self.results_dir)

    def load_data(self, data_path: str):
        # 保存数据路径用于后续记录
        self.data_path = data_path

        data_loader = DataLoader(self.config)
        X_train, X_test, y_train, y_test = data_loader.load_data(data_path)
        self.dataset = Dataset(
            X_train, X_test, y_train, y_test,
            data_loader.feature_names, data_loader.label_name
        )
        self.config['n_features'] = self.dataset.n_features
        print(f"数据加载完成: {self.dataset.n_features} 个特征, {self.dataset.n_samples_train} 个训练样本")

    def group_features(self):
        self.feature_grouping = FeatureGrouping(self.config)
        grouping_result = self.feature_grouping.group_features(self.dataset.n_features)
        groups_now = grouping_result.get('feature_groups', self.feature_grouping.get_all_groups())
        self.initial_groups = [list(g) for g in groups_now]
        save_json(grouping_result, os.path.join(self.results_dir, 'grouping_result.json'))

    def create_environment(self):

        groups = self.feature_grouping.get_all_groups()
        actual_n_agents = len(groups)

        # 更新配置中的智能体数量
        self.config['n_agents'] = actual_n_agents

        print(f"环境将使用 {actual_n_agents} 个智能体")

        self.environment = FeatureSelectionEnvironment(self.config, self.dataset)

    def create_agents(self):
        column_enc_dim = self.config.get('column_ae_encoding_dim', 7)
        base_observation_dim = column_enc_dim * 8

        actual_observation_dim = base_observation_dim

        self.config['n_features'] = actual_observation_dim

        # 同时更新state_dim以匹配实际的观察向量长度
        self.config['state_dim'] = actual_observation_dim

        print(f"观察向量维度: {actual_observation_dim} (列级AE {column_enc_dim}×8 统计聚合)")

        groups = self.feature_grouping.get_all_groups()

        # 智能体数量由分组数量决定
        actual_n_agents = len(groups)
        self.config['n_agents'] = actual_n_agents

        print(f"分组数量: {actual_n_agents}, 智能体数量将设置为: {actual_n_agents}")

        # 直接创建CTDE训练器
        self.trainer = AgentFactory.create_trainer(self.config)

        # 为了兼容性，创建简单的智能体引用
        n_agents = self.config.get('n_agents', 5)
        self.agents = {i: None for i in range(n_agents)}  # 占位符
        self.agents_list = [None] * n_agents  # 占位符

        # epsilon 衰减参数
        self.epsilon_start = 0.1
        self.epsilon_end = 0.05
        self.epsilon_decay_episodes = self.config.get('epsilon_decay_episodes', self.config.get('n_episodes', 100))

    def get_current_epsilon(self, episode: int) -> float:
        """计算当前episode的epsilon值"""
        if episode >= self.epsilon_decay_episodes:
            return self.epsilon_end

        # 线性衰减
        progress = episode / self.epsilon_decay_episodes
        epsilon = self.epsilon_start - (self.epsilon_start - self.epsilon_end) * progress
        return max(epsilon, self.epsilon_end)  # 确保不低于最小值

    def train_episode(self, episode: int) -> Dict[str, Any]:
        groups = [list(g) for g in self.initial_groups]
        agent_features = {}

        for agent_id in range(len(groups)):
            agent_features[agent_id] = list(groups[agent_id])

        # 重置环境，传递当前回合数

        self.environment.set_critic_network(self.trainer.individual_critics)

        env_result = self.environment.reset(agent_features, episode)
        observations = env_result['observations']
        # 重置奖励设计器的episode状态
        self.reward_designer.reset_episode()

        episode_reward = 0.0
        episode_length = 0
        episode_actor_losses = []
        episode_critic_losses = []
        episode_td_errors = []  # 存储TD误差用于更新优先级
        train_stats = None  # 初始化train_stats变量

        while not env_result['done'] and episode_length < self.config['max_steps']:
            # 收集所有智能体的观察（列表形式，便于CTDETrainer使用）
            agent_ids = list(self.agents.keys())
            observations_list = [observations[aid] for aid in agent_ids]

            epsilon = self.get_current_epsilon(episode)  # 动态探索率
            actions_list = self.trainer.get_actions(observations_list, epsilon)
            actions = {aid: int(actions_list[i]) for i, aid in enumerate(agent_ids)}

            prev_agent_had_selection = {}
            for aid, feats in self.environment.agent_features.items():
                # 上一步该智能体是否有被选中的特征
                has_sel = any((f in self.environment.selected_features) for f in feats)
                prev_agent_had_selection[int(aid)] = bool(has_sel)

            env_result = self.environment.step(actions)
            next_observations = env_result['observations']
            done = env_result['done']

            current_accuracy = env_result.get('current_accuracy', 0.0)
            selected_features = list(self.environment.selected_features)

            # 获取特征数据用于冗余计算
            feature_data = self.dataset.X_train

            # 使用新奖励设计计算即时奖励（面向时序目标）
            rewards, reward_breakdown = self.reward_designer.compute_immediate_reward(
                step=episode_length,
                total_steps=self.config['max_steps'],
                current_accuracy=current_accuracy,
                actions=actions,
                selected_features=selected_features,
                feature_data=feature_data,
                agent_features=self.environment.agent_features,
                similarity_matrix=getattr(self.environment, 'feature_similarity', None),
                prev_agent_had_selection=prev_agent_had_selection
            )
            # 将本步奖励记录到环境的步级历史，便于评估阶段逐步打印

            step_rec = self.environment.episode_history[-1]
            # 记录按智能体的奖励与奖励分解
            step_rec['step_rewards'] = {int(aid): float(val) for aid, val in rewards.items()} if isinstance(rewards,
                                                                                                            dict) else float(
                rewards)
            step_rec['reward_breakdown'] = reward_breakdown

            rec = self.environment.episode_history[-1]
            rec['reward_breakdown'] = reward_breakdown

            rewards_list = [float(rewards.get(aid, 0.0)) for aid in agent_ids]
            # 用总和累计Episode奖励，避免平均稀释个体差异
            step_reward_sum = float(np.sum(rewards_list)) if len(rewards_list) > 0 else 0.0

            dones_list = [bool(done) for _ in agent_ids]

            # 训练一步（集中式训练）：由评论家计算优势，更新演员与通信网络
            train_stats = self.trainer.train_step(
                observations=observations_list,
                actions=actions_list,
                rewards=rewards_list,
                next_observations=[next_observations[aid] for aid in agent_ids],
                dones=dones_list
            )
            if train_stats:
                if 'actor_loss' in train_stats:
                    episode_actor_losses.append(float(train_stats['actor_loss']))
                if 'individual_critic_losses' in train_stats:
                    individual_critic_losses = train_stats['individual_critic_losses']
                    if individual_critic_losses:
                        avg_critic_loss = np.mean(individual_critic_losses)
                        episode_critic_losses.append(float(avg_critic_loss))
                if 'td_errors' in train_stats:
                    episode_td_errors.extend(train_stats['td_errors'])

            # 更新状态
            observations = next_observations
            episode_reward += step_reward_sum
            episode_length += 1

            current_accuracy = self.environment.episode_history[-1].get('current_accuracy', 0.0)
            episode_length = len(self.environment.episode_history)

        return {
            'episode_reward': episode_reward,  # 保留累加奖励用于内部计算
            'current_accuracy': current_accuracy,  # 当前准确率用于显示和画图
            'episode_length': episode_length,
            'avg_actor_loss': np.mean(episode_actor_losses) if episode_actor_losses else 0.0,
            'avg_critic_loss': np.mean(episode_critic_losses) if episode_critic_losses else 0.0,
            'final_selected_features': list(self.environment.selected_features),
            'train_stats': train_stats,  # 返回训练统计信息
        }

    def train(self):
        n_episodes = self.config['n_episodes']
        eval_freq = self.config.get('eval_freq', 50)
        self.episode_summary = []

        start_time = time.time()

        for episode in tqdm(range(n_episodes), desc="训练进度"):
            episode_result = self.train_episode(episode)
            freq = int(self.config.get('print_step_breakdown_freq', 5))

            # 记录特征转移次数
            episode_transfer_count = self._count_episode_transfers(episode)
            self.transfer_counts_per_episode.append(episode_transfer_count)

            # 记录简化的Episode信息
            episode_summary = {
                'episode': episode,
                'selected_features': episode_result['final_selected_features'],
                'accuracy': episode_result['current_accuracy'],
                'feature_count': len(episode_result['final_selected_features'])
            }
            self.episode_summary.append(episode_summary)

            self.training_history.append({
                'episode': episode,
                'reward': episode_result['episode_reward'],
                'length': episode_result['episode_length'],
                'actor_loss': episode_result['avg_actor_loss'],
                'critic_loss': episode_result['avg_critic_loss'],
                'epsilon': self.get_current_epsilon(episode),  # 动态探索率
                'current_accuracy': episode_result['current_accuracy'],
                'selected_features': episode_result['final_selected_features'],
                'transfer_count': episode_transfer_count,
                'reward_components': self._aggregate_episode_reward_components()
            })

            # 定期评估
            if (episode + 1) % eval_freq == 0:
                self._evaluate_and_save(episode + 1)
            if (episode + 1) % self.config.get('save_freq', 100) == 0:
                self._save_models(episode + 1)

        # 最终评估
        self._evaluate_and_save(n_episodes, is_final=True)

        self._save_training_results()
        # 保存简化的Episode记录
        self._save_episode_summary()

    def _evaluate_and_save(self, episode: int, is_final: bool = False):

        final_result = self.environment.get_feature_selection_result()
        eval_result = evaluate_feature_selection(
            self.dataset,
            final_result['selected_features']
        )

        if self.training_history:
            recent_true_reward = self.training_history[-1]['reward']  # 此时为Episode总和

        # 画图 - 每eval_freq个episodes画一次
        # if not is_final:  # 不是最终评估时才画图
        #     self.plotter.plot_overview_dashboard(
        #         self.training_history,
        #         f'training_overview_ep{episode}.png'
        #     )
        #     print(f"   训练概览图已更新并保存到: {self.results_dir}")

        # 收集并输出该Episode的动作与转移明细
        step_actions: List[Dict[str, Any]] = []
        for i, rec in enumerate(self.environment.episode_history):
            step_idx = rec.get('step', i + 1)
            step_actions.append({
                'step': int(step_idx),
                'actions': rec.get('actions', {})
            })

            # 控制台输出动作明细（简洁版）
            # print(f"   动作与奖励明细: 共{len(step_actions)}步")
            action_names = {0: "选择全部", 1: "不选择", 2: "转移"}
            # 若有步级奖励记录，则一并输出
            hist = getattr(self.environment, 'episode_history', [])
            hist_by_step = {int(rec.get('step', idx + 1)): rec for idx, rec in enumerate(hist)}
            for sa in step_actions:
                step_idx = int(sa['step'])
                actions = sa['actions']
                actions_str = ", ".join([
                    f"智能体{aid}:{action_names.get(act, f'动作{act}')}" for aid, act in sorted(actions.items())
                ])
                reward_str = ""
                rec = hist_by_step.get(step_idx)
                if isinstance(rec, dict):
                    step_rewards = rec.get('step_rewards')
                    if isinstance(step_rewards, dict):
                        avg_r = sum(step_rewards.values()) / max(1, len(step_rewards))
                        details_list = [f"{int(k)}:{float(v):.3f}" for k, v in list(sorted(step_rewards.items()))[:6]]
                        details_str = ", ".join(details_list)
                        reward_str = f" | 奖励: 平均={avg_r:.4f}, 详情={{ {details_str} }}"
                    elif isinstance(step_rewards, (int, float)):
                        reward_str = f" | 奖励: {float(step_rewards):.4f}"
                # print(f"      Step {step_idx:2d}: {actions_str}{reward_str}")

                rb = rec.get('reward_breakdown', {}) if isinstance(rec, dict) else {}
                step_rewards_dict = rec.get('step_rewards', {}) if isinstance(rec, dict) else {}

                shared_acc = float(rb.get('shared_accuracy_term', 0.0))
                delta_acc = float(rb.get('delta_acc', 0.0))
                size_term = float(rb.get('size_term_immediate', 0.0))
                w_local = float(self.config.get('w_local', 0.5))
                h_loss = float(rb.get('h_loss', 0.0))
                local_unscaled = rb.get('local_penalties', {}) or {}
                for aid, act in sorted(actions.items()):
                    local_scaled = float(local_unscaled.get(aid, 0.0))
                    total = shared_acc - size_term - w_local * local_scaled - h_loss
                    agent_reward = float(step_rewards_dict.get(aid, total))
                    # print(
                        # f"         · 智能体{aid} 奖励构成: 准确率={shared_acc:.3f},准确率增量={delta_acc:.3f}， 规模={size_term:.3f}, 熵={h_loss:.3f}, 本地惩罚={local_scaled:.3f}, 总计={agent_reward:.3f}")
        else:
            print(f"   动作明细: 无记录")

        # 收集并输出该Episode的特征转移记录
        transfers: List[Dict[str, Any]] = []
        target_episode_idx: Optional[int] = None
        if hasattr(self.environment, 'episode_history') and self.environment.episode_history:
            target_episode_idx = self.environment.episode_history[-1].get('episode')
        if target_episode_idx is None:
            target_episode_idx = max(episode - 1, 0)

        if hasattr(self.environment, 'transfer_history') and self.environment.transfer_history:
            transfers = [
                t for t in self.environment.transfer_history
                if int(t.get('episode', -1)) == int(target_episode_idx)
            ]
        else:
            print(f"   转移记录: 无")

        # 保存评估结果（扩展：包含步级奖励构成与分组变化）
        # 尝试收集步级奖励构成与分组变化
        step_breakdowns = []
        step_groupings = []

        hist = getattr(self.environment, 'episode_history', [])
        for i, rec in enumerate(hist):
            step_idx = int(rec.get('step', i + 1))
            rb = rec.get('reward_breakdown')
            if isinstance(rb, dict):
                step_breakdowns.append({
                    'step': step_idx,
                    'reward_breakdown': rb
                })
            ag = rec.get('agent_features')
            if isinstance(ag, dict):
                step_groupings.append({
                    'step': step_idx,
                    'agent_features': ag
                })

        # 合成
        eval_info = {
            'episode': episode,
            'selected_features': final_result['selected_features'],
            'selected_feature_names': final_result['selected_feature_names'],
            'evaluation': eval_result,
            'episode_actions': step_actions,
            'episode_transfers': transfers,
            'step_reward_breakdowns': step_breakdowns,
            'step_groupings': step_groupings
        }

        if is_final:
            save_json(eval_info, os.path.join(self.results_dir, 'final_evaluation.json'))

            # 生成完整报告
            generate_feature_selection_report(
                self.dataset,
                final_result['selected_features'],
                'MARL_Feature_Selection',
                self.results_dir
            )

        else:
            save_json(eval_info, os.path.join(self.results_dir, f'evaluation_episode_{episode}.json'))

    def _save_models(self, episode: int):
        """保存模型"""
        models_dir = os.path.join(self.results_dir, 'models')
        create_directory(models_dir)

        # 保存CTDE训练器模型
        if self.trainer:
            self.trainer.save_models(
                os.path.join(models_dir, f'ctde_model_episode_{episode}.pth')
            )

    def _save_training_results(self):
        save_json(self.training_history, os.path.join(self.results_dir, 'training_history.json'))
        plot_training_curves(
            self.training_history,
            os.path.join(self.results_dir, 'training_curves.png')
        )
        final_result = self.environment.get_feature_selection_result()
        save_json(final_result, os.path.join(self.results_dir, 'final_result.json'))

        print(f"结果已保存到: {self.results_dir}")

    def _save_episode_summary(self):
        pass

    def _count_episode_transfers(self, episode: int) -> int:
        """
        统计指定episode的转移次数

        Args:
            episode: episode编号

        Returns:
            当前episode的转移次数
        """
        if not hasattr(self.environment, 'transfer_history') or not self.environment.transfer_history:
            return 0

        # 统计当前episode的转移次数
        episode_transfers = [t for t in self.environment.transfer_history if t.get('episode', -1) == episode]
        return len(episode_transfers)

    def _aggregate_episode_reward_components(self) -> Dict[str, float]:

        components = {
            'global_gain_sum': 0.0,
            'accuracy_term_sum': 0.0,
            'comm_penalty_sum': 0.0,
            'local_penalty_sum': 0.0,
            'h_loss': 0.0
        }
        hist = getattr(self.environment, 'episode_history', [])
        for rec in hist:
            rb = rec.get('reward_breakdown') or {}
            # comm_penalty 是单值；local_penalties 是按agent的dict，求和
            components['global_gain_sum'] += float(rb.get('global_gain', 0.0))
            # 对准确率项，优先汇总当前步动作对应的加权项；这里用两者之一的总和估计
            components['accuracy_term_sum'] += float(rb.get('global_level', 0.0)) + float(
                rb.get('accuracy_term_for_action2', 0.0))
            components['comm_penalty_sum'] += float(rb.get('comm_penalty', 0.0))
            components['h_loss'] += float(rb.get('h_loss', 0.0))
            local_ps = rb.get('local_penalties', {}) or {}
            if isinstance(local_ps, dict):
                components['local_penalty_sum'] += float(np.sum([float(v) for v in local_ps.values()]))
        return components


def main():
    config = get_config()
    fs_rl = FeatureSelectionRL(config)
    fs_rl.load_data(config['data_path'])
    fs_rl.group_features()
    fs_rl.create_environment()
    fs_rl.create_agents()
    fs_rl.train()


if __name__ == "__main__":
    main() 