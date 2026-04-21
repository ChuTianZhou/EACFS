import torch
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import warnings
import sys
import os

# 添加utils目录到路径以导入GPU随机森林
from utils.gpu_random_forest import create_random_forest
from utils.dqn_transfer_strategy import DQNTransferStrategy
import os

# Removed cuml/raft logging


class FeatureSelectionEnvironment:
    """特征选择强化学习环境"""

    def __init__(self, config: Dict[str, Any], dataset):
        self.config = config
        self.dataset = dataset
        # 智能体数量将在reset时动态设置，不在这里固定
        self.n_agents = None
        self.n_features = dataset.n_features
        self.max_steps = config.get('max_steps', 50)

        # 预计算并缓存全局特征相似度矩阵（皮尔逊相关系数绝对值）
        self.feature_similarity = None
        X = self.dataset.X_train

        # 计算相似度矩阵
        corr = np.corrcoef(X, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        sim = np.abs(corr).astype(np.float32)
        np.fill_diagonal(sim, 1.0)
        self.feature_similarity = sim

        # 随机森林参数
        self.rf_n_estimators = config.get('rf_n_estimators', 100)
        self.rf_max_depth = config.get('rf_max_depth', 10)
        self.rf_random_state = config.get('rf_random_state', 42)
        self.rf_use_gpu = config.get('rf_use_gpu', True)  # 是否使用GPU
        self.current_episode = 0
        self.current_step = 0
        self.selected_features = set()
        self.agent_features = {}
        self.feature_ownership = {}
        self.episode_reward = 0.0
        self.episode_history = []


        self.autoencoder = None  # 自编码器（旧，全量矩阵方案，保留以兼容）
        self.column_ae_manager = None  # 列级自编码器管理器（新方案）
        self._create_dataset_model_dir()
        self._initialize_column_autoencoders()

        # DQN特征转移策略
        self.dqn_transfer_strategy = None
        self.critic_network = None  # 用于计算转移奖励的Critic网络


        self.ACTION_SELECT_ALL = 0      # 选择所有代理的特征
        self.ACTION_SELECT_NONE = 1     # 不选择所有代理的特征
        self.ACTION_TRANSFER = 2        # 转移特征给其他智能体

        self.n_actions = 3

        self.previous_accuracy = 0.0  # 上一步的准确率

    def _create_dataset_model_dir(self):
        """创建数据集相关的模型目录"""
        import os

        # 从数据集路径中提取数据集名称
        data_path = self.config.get('data_path', 'data/sample_data.csv')
        dataset_name = os.path.splitext(os.path.basename(data_path))[0]

        # 创建模型目录
        self.dataset_model_dir = os.path.join('models', dataset_name)
        os.makedirs(self.dataset_model_dir, exist_ok=True)

        # 创建子目录
        self.column_ae_dir = os.path.join(self.dataset_model_dir, 'column_aes')
        os.makedirs(self.column_ae_dir, exist_ok=True)

        print(f"数据集模型目录: {self.dataset_model_dir}")

    def _compute_accuracy_with_rf(self, feature_mask: np.ndarray) -> float:
        """使用随机森林计算特征掩码的准确率"""
        # 获取选中的特征
        selected_features = np.where(feature_mask == 1)[0]

        if len(selected_features) == 0:
            return 0.0

        X_selected = self.dataset.X_train[:, selected_features]
        X_test_selected = self.dataset.X_test[:, selected_features]

        rf = create_random_forest(
            n_estimators=self.rf_n_estimators,
            max_depth=self.rf_max_depth,
            random_state=self.rf_random_state,
            use_gpu=self.rf_use_gpu
        )

        rf.fit(X_selected, self.dataset.y_train)
        y_pred = rf.predict(X_test_selected)
        # 使用 numpy 计算准确率
        accuracy = float(np.mean(self.dataset.y_test == y_pred))

        return accuracy

    def _initialize_autoencoder(self):
        from models.autoencoder import create_autoencoder
        self.autoencoder = create_autoencoder(self.config, self.n_features)
        self.autoencoder.train_autoencoder(
            self.dataset.X_train,
            epochs=self.config.get('autoencoder_epochs', 50),
            batch_size=self.config.get('autoencoder_batch_size', 32)
        )
        self.autoencoder.freeze_parameters()


    def _initialize_column_autoencoders(self):
        """初始化列级自编码器管理器（每列一个 AE），用于生成固定 56 维状态。"""
        from models.column_ae_manager import ColumnAEManager

        encoding_dim = self.config.get('column_ae_encoding_dim', 7)
        hidden_sizes = self.config.get('column_ae_hidden_sizes', [128, 64])
        dropout = self.config.get('column_ae_dropout', 0.1)
        # 使用数据集相关的目录
        model_dir = self.column_ae_dir

        num_samples = self.dataset.X_train.shape[0]
        self.column_ae_manager = ColumnAEManager(
            num_features=self.n_features,
            num_samples=num_samples,
            encoding_dim=encoding_dim,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            model_dir=model_dir,
        )

        load_success = self.column_ae_manager.load_all()

        # 检查是否已有任意模型存在
        any_exists = False
        import os
        for i in range(self.n_features):
            if os.path.exists(os.path.join(model_dir, f"feature_{i}.pth")):
                any_exists = True
                break

        if not any_exists or not load_success:
            if not any_exists:
                print("未检测到列级自编码器权重，开始逐列预训练...")
            else:
                print("列级自编码器权重加载失败，重新进行预训练...")

            self.column_ae_manager.pretrain_all(
                X_full=self.dataset.X_train,
                epochs=self.config.get('column_ae_epochs', 200),
                lr=self.config.get('column_ae_lr', 1e-3),
                weight_decay=self.config.get('column_ae_weight_decay', 0.0),
                noise_std=self.config.get('column_ae_noise_std', 0.0),
                verbose=True,
            )
            # 重新加载训练好的模型
            self.column_ae_manager.load_all()
        else:
            print("列级自编码器权重加载成功")

    def reset(self, agent_features: Dict[int, List[int]], episode: int = 0) -> Dict[str, Any]:
        self.current_step = 0
        self.selected_features = set()
        # 深拷贝输入的分组，确保在环境中修改不会影响外部快照
        self.agent_features = {int(aid): list(feats) for aid, feats in agent_features.items()}
        # 记录本Episode起始时各智能体拥有的特征（用于可视化转移规模变化），同样深拷贝
        self.initial_agent_features = {int(aid): list(feats) for aid, feats in agent_features.items()}
        self.feature_ownership = {}
        self.episode_reward = 0.0
        self.episode_history = []

        # 更新当前回合数
        self.current_episode = episode

        # 动态设置智能体数量
        self.n_agents = len(agent_features)

        # 初始化DQN转移策略
        if self.dqn_transfer_strategy is None:
            self.dqn_transfer_strategy = DQNTransferStrategy(
                self.config, self.n_features, self.n_agents
            )

        # 初始化特征所有权和重要性
        for agent_id, features in agent_features.items():
            for feature_idx in features:
                self.feature_ownership[feature_idx] = agent_id
        initial_accuracy = 0.0
        self.previous_accuracy = 0.0

        return {
            'observations': self._get_observations(),
            'reward': initial_accuracy,
            'done': False,
            'info': {
                'step': self.current_step,
                'selected_features': list(self.selected_features),
                'agent_features': self.agent_features
            }
        }

    def _compute_current_accuracy(self) -> float:
        if len(self.selected_features) == 0:
            return 0.0

        # 创建特征掩码
        feature_mask = np.zeros(self.n_features)
        for feature_idx in self.selected_features:
            feature_mask[feature_idx] = 1.0

        accuracy = self._compute_accuracy_with_rf(feature_mask)
        return accuracy

    def step(self, actions: Dict[int, int]) -> Dict[str, Any]:
        self.current_step += 1

        # 执行动作

        self._execute_action(actions)

        # 计算当前准确率（用于新奖励设计器）
        current_accuracy = self._compute_current_accuracy()

        # 更新上一步准确率
        self.previous_accuracy = current_accuracy

        # 检查是否结束
        done = self.current_step >= self.max_steps

        # 记录历史（简化版本，主要记录准确率信息）
        # 同步记录当步的分组（agent_features）用于后续可视化与评估
        try:
            grouping_snapshot = {int(aid): list(feats) for aid, feats in self.agent_features.items()}
        except Exception:
            grouping_snapshot = self.agent_features.copy()
        self.episode_history.append({
            'step': self.current_step,
            'actions': actions,
            'selected_features': list(self.selected_features),
            'current_accuracy': current_accuracy,
            'agent_features': grouping_snapshot
        })

        return {
            'observations': self._get_observations(),
            'current_accuracy': current_accuracy,  # 提供给新奖励设计器使用
            'done': done,
            'info': {
                'step': self.current_step,
                'selected_features': list(self.selected_features),
                'agent_features': self.agent_features,
                'current_accuracy': current_accuracy,
            }
        }

    def _execute_action(self,actions):
        for agent_id, action in actions.items():
            agent_features = self.agent_features[agent_id]

            if action == self.ACTION_SELECT_ALL:
                for feature_idx in agent_features:
                    self.selected_features.add(feature_idx)

            elif action == self.ACTION_SELECT_NONE:
                for feature_idx in agent_features:
                    self.selected_features.discard(feature_idx)

            elif action == self.ACTION_TRANSFER:
                if len(agent_features) > 1:
                    feature_to_transfer = self._select_feature_for_transfer(agent_id, agent_features)
                    target_agent = self.dqn_transfer_strategy.select_target_agent(
                        agent_id, self.selected_features
                    )
                    agent_features_copy = self.agent_features[agent_id].copy()
                    agent_features_t_copy = self.agent_features[target_agent].copy()
                    state_now = self._get_observations_utils({agent_id:agent_features_copy,target_agent:agent_features_t_copy})
                    
                    agent_features_copy.remove(feature_to_transfer)
                    agent_features_t_copy.append(feature_to_transfer)
                    state_next = self._get_observations_utils({agent_id:agent_features_copy,target_agent:agent_features_t_copy})
                    
                    del agent_features_copy
                    del agent_features_t_copy
                    transfer_reward = self.dqn_transfer_strategy.compute_transfer_reward(agent_id,state_now,state_next,actions,self.critic_network)
                    
                    was_selected = feature_to_transfer in self.selected_features
                    self.agent_features[agent_id].remove(feature_to_transfer)
                    if target_agent not in self.agent_features:
                        self.agent_features[target_agent] = []
                    self.agent_features[target_agent].append(feature_to_transfer)
                    self.feature_ownership[feature_to_transfer] = target_agent
                    self.dqn_transfer_strategy.update_dqn_with_transfer(
                        agent_id, feature_to_transfer, target_agent, transfer_reward,
                        self.selected_features, self.agent_features
                    )
                    
                    if not hasattr(self, 'transfer_history'):
                        self.transfer_history = []
                    self.transfer_history.append({
                        'step': self.current_step,
                        'episode': self.current_episode,
                        'from_agent': agent_id,
                        'to_agent': target_agent,
                        'feature': feature_to_transfer,
                        'maintained_selection': was_selected,
                        'transfer_strategy': 'diversity_based'
                    })


    def _compute_current_accuracy(self) -> float:
        if len(self.selected_features) == 0:
            return 0.0
        feature_mask = np.zeros(self.n_features)
        for feature_idx in self.selected_features:
            feature_mask[feature_idx] = 1.0

        # 使用随机森林计算准确率
        return self._compute_accuracy_with_rf(feature_mask)

    def _compute_accuracy_with_rf(self, feature_mask: np.ndarray) -> float:

        selected_features = np.where(feature_mask == 1)[0]
        subset_dataset = self.dataset.get_feature_subset(selected_features)
        rf = create_random_forest(
            n_estimators=self.rf_n_estimators,
            max_depth=self.rf_max_depth,
            random_state=self.rf_random_state,
            use_gpu=self.rf_use_gpu
        )

        rf.fit(subset_dataset.X_train, subset_dataset.y_train)
        y_pred = rf.predict(subset_dataset.X_test)
        # 使用 numpy 计算准确率
        accuracy = float(np.mean(subset_dataset.y_test == y_pred))
        return float(accuracy)

    def _get_observations(self) -> Dict[int, np.ndarray]:
        observations = {}

        for agent_id in range(self.n_agents):
            owned = self.agent_features[agent_id]

            encoding_dim = self.column_ae_manager.encoding_dim
            if len(owned) == 0:
                observation = np.zeros(encoding_dim * 8, dtype=np.float32)  # 8 = 7 + 1
            else:
                is_selected = any(f in self.selected_features for f in owned)
                X_subset = self.dataset.X_train[:, owned]
                selection_status = torch.full((len(owned),),
                                            1.0 if is_selected else 0.0,
                                            device=self.column_ae_manager.device)

                D = self.column_ae_manager.encode_subset(X_subset, owned, selection_status)
                D_prime = self.column_ae_manager.stats_aggregate(D)
                s = D_prime.reshape(-1).detach().cpu().numpy().astype(np.float32)  # 长度 encoding_dim*8
                observation = s

            observations[agent_id] = observation

        return observations

    def _get_observations_utils(self,need_ob_agent) -> Dict[int, np.ndarray]:
        observations = {}
        
        for agent_id in range(self.n_agents):
            if agent_id in need_ob_agent:
                owned = need_ob_agent[agent_id]
            else:
                owned = []
            encoding_dim = self.column_ae_manager.encoding_dim
            if len(owned) == 0:
                observation = np.zeros(encoding_dim * 8, dtype=np.float32)  # 8 = 7 + 1
            else:
                is_selected = any(f in self.selected_features for f in owned)
                X_subset = self.dataset.X_train[:, owned]
                selection_status = torch.full((len(owned),),
                                            1.0 if is_selected else 0.0,
                                            device=self.column_ae_manager.device)

                D = self.column_ae_manager.encode_subset(X_subset, owned, selection_status)
                D_prime = self.column_ae_manager.stats_aggregate(D)
                s = D_prime.reshape(-1).detach().cpu().numpy().astype(np.float32)  # 长度 encoding_dim*8
                observation = s

            observations[agent_id] = observation

        return observations

    def set_state(self, state: Dict[str, Any]):
        """
        设置环境状态

        Args:
            state: 环境状态字典
        """
        self.current_step = state['current_step']
        self.selected_features = set(state['selected_features'])
        self.agent_features = state['agent_features'].copy()
        self.feature_ownership = state['feature_ownership'].copy()
        self.episode_reward = state['episode_reward']
        self.episode_history = state['episode_history'].copy()

    def get_feature_selection_result(self) -> Dict[str, Any]:

        selected_features = list(self.selected_features)

        if len(selected_features) == 0:
            return {
                'selected_features': [],
                'selected_feature_names': [],
                'accuracy': 0.0,
                'n_selected': 0
            }

        # 创建特征子集数据集
        subset_dataset = self.dataset.get_feature_subset(selected_features)

        # 训练cuML GPU随机森林并评估
        rf = create_random_forest(
            n_estimators=self.rf_n_estimators,
            max_depth=self.rf_max_depth,
            random_state=self.rf_random_state,
            use_gpu=self.rf_use_gpu
        )

        try:
            rf.fit(subset_dataset.X_train, subset_dataset.y_train)
            y_pred = rf.predict(subset_dataset.X_test)
            # 使用 numpy 计算准确率
            accuracy = float(np.mean(subset_dataset.y_test == y_pred))

            return {
                'selected_features': selected_features,
                'selected_feature_names': subset_dataset.feature_names,
                'accuracy': accuracy,
                'n_selected': len(selected_features),
                'rf_feature_importance': rf.feature_importances_.tolist() if hasattr(rf, 'feature_importances_') else []
            }

        except Exception as e:
            print(f"获取特征选择结果失败: {e}")
            return {
                'selected_features': selected_features,
                'selected_feature_names': [f"feature_{i}" for i in selected_features],
                'accuracy': 0.0,
                'n_selected': len(selected_features),
            }

    def _select_feature_for_transfer(self, agent_id: int, agent_features: List[int]) -> Optional[int]:
        if len(agent_features) <= 1:
            return None

        # 使用全局相似度矩阵进行查表
        similarity_matrix = self.feature_similarity

        # 找到最相似的特征对
        max_similarity = -1.0
        most_similar_pair = None

        for i_idx in range(len(agent_features)):
            for j_idx in range(i_idx + 1, len(agent_features)):
                fi = agent_features[i_idx]
                fj = agent_features[j_idx]
                similarity = float(similarity_matrix[fi, fj])
                if similarity > max_similarity:
                    max_similarity = similarity
                    most_similar_pair = (i_idx, j_idx)

        selected_idx = np.random.choice(most_similar_pair)
        return agent_features[selected_idx]

        return np.random.choice(agent_features)

    def set_critic_network(self, critic_network):
        self.critic_network = critic_network
