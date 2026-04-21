import numpy as np
from typing import List, Tuple, Dict, Any
import random


class FeatureGrouping:
    def __init__(self, config: Dict[str, Any]):

        self.config = config
        self.n_groups = config.get('n_groups', None)
        self.random_state = config.get('random_state', 42)
        
        # 设置随机种子
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        
        # 分组结果
        self.group_centers = None
        self.membership_matrix = None
        self.feature_groups = None
        
    def random_feature_grouping(self, n_features: int) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
        if self.n_groups is None:
            self.n_groups = max(2, n_features // 10)  # 确保至少有2个分组
        
        # 确保分组数不超过特征数，但至少为2
        self.n_groups = min(self.n_groups, n_features)
        self.n_groups = max(2, self.n_groups)  # 确保至少有2个分组
        
        # 随机打乱特征索引
        feature_indices = list(range(n_features))
        random.shuffle(feature_indices)
        
        # 计算每个分组应该包含的特征数
        features_per_group = n_features // self.n_groups
        remainder = n_features % self.n_groups
        
        # 创建分组
        feature_groups = []
        start_idx = 0
        
        for i in range(self.n_groups):
            # 前remainder个分组多分配一个特征
            group_size = features_per_group + (1 if i < remainder else 0)
            end_idx = start_idx + group_size
            
            group_features = feature_indices[start_idx:end_idx]
            feature_groups.append(group_features)
            start_idx = end_idx
        
        # 创建虚拟的分组中心（用于兼容性）
        group_centers = np.random.rand(self.n_groups, 10)  # 10维虚拟中心
        
        # 创建成员关系矩阵
        membership_matrix = np.zeros((n_features, self.n_groups))
        for group_idx, group_features in enumerate(feature_groups):
            for feature_idx in group_features:
                membership_matrix[feature_idx, group_idx] = 1.0
        
        return group_centers, membership_matrix, feature_groups
    
    def group_features(self, n_features: int) -> Dict[str, Any]:
        """
        执行特征分组
        
        Args:
            n_features: 特征总数
            
        Returns:
            分组结果字典
        """
        print(f"开始随机特征分组...")
        print(f"特征总数: {n_features}")
        print(f"分组数量: {self.n_groups}")
        
        # 执行随机分组
        self.group_centers, self.membership_matrix, self.feature_groups = \
            self.random_feature_grouping(n_features)
        
        # 打印分组统计信息
        print("分组完成！分组统计:")
        for i, group in enumerate(self.feature_groups):
            print(f"  分组 {i}: {len(group)} 个特征")
        
        return {
            'group_centers': self.group_centers,
            'membership_matrix': self.membership_matrix,
            'feature_groups': self.feature_groups,
            'n_groups': self.n_groups
        }
    
    def get_group_features(self, group_id: int) -> List[int]:
        """获取指定分组的特征列表"""
        if self.feature_groups is None:
            raise ValueError("请先执行特征分组")
        if group_id >= len(self.feature_groups):
            raise ValueError(f"分组ID {group_id} 超出范围")
        return self.feature_groups[group_id]
    
    def get_all_groups(self) -> List[List[int]]:
        """获取所有分组"""
        if self.feature_groups is None:
            raise ValueError("请先执行特征分组")
        return self.feature_groups
    
    def get_group_membership(self, feature_id: int) -> int:
        """获取指定特征所属的分组ID"""
        if self.membership_matrix is None:
            raise ValueError("请先执行特征分组")
        if feature_id >= self.membership_matrix.shape[0]:
            raise ValueError(f"特征ID {feature_id} 超出范围")
        
        # 找到特征所属的分组
        group_id = np.argmax(self.membership_matrix[feature_id])
        return group_id
    
    def get_group_quality(self) -> Dict[str, Any]:
        """获取分组质量统计信息"""
        if self.feature_groups is None:
            raise ValueError("请先执行特征分组")
        
        group_sizes = [len(group) for group in self.feature_groups]
        
        return {
            'n_groups': self.n_groups,
            'group_sizes': group_sizes,
            'min_group_size': min(group_sizes),
            'max_group_size': max(group_sizes),
            'avg_group_size': np.mean(group_sizes),
            'std_group_size': np.std(group_sizes),
            'balanced': max(group_sizes) - min(group_sizes) <= 1
        }
    
    def print_group_info(self):
        """打印分组信息"""
        if self.feature_groups is None:
            print("尚未执行特征分组")
            return
        
        print("=" * 50)
        print("特征分组信息")
        print("=" * 50)
        print(f"分组数量: {self.n_groups}")
        
        quality = self.get_group_quality()
        print(f"分组平衡性: {'平衡' if quality['balanced'] else '不平衡'}")
        print(f"平均分组大小: {quality['avg_group_size']:.2f}")
        print(f"分组大小范围: {quality['min_group_size']} - {quality['max_group_size']}")
        
        print("\n各分组详情:")
        for i, group in enumerate(self.feature_groups):
            print(f"  分组 {i}: {len(group)} 个特征")
            if len(group) <= 10:  # 如果特征数不多，显示具体特征
                print(f"    特征: {group}")
            else:
                print(f"    特征: {group[:5]} ... {group[-5:]}")
        print("=" * 50)
