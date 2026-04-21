"""
数据加载器 - 处理CSV数据读取和预处理
"""
import pandas as pd
import numpy as np
import numpy as np
from typing import Tuple, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """数据加载和预处理类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化数据加载器
        
        Args:
            config: 配置字典
        """
        self.config = config
        # 使用cuML的标准化器
        self.scaler = None  # 暂时不使用标准化
        self.label_encoder = None  # 暂时不使用标签编码
        self.feature_names = None
        self.label_name = None
        
    def load_data(self, data_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        加载和预处理数据
        
        Args:
            data_path: 数据文件路径
            
        Returns:
            X_train, X_test, y_train, y_test: 训练和测试数据
        """
        print(f"正在加载数据: {data_path}")
        
        # 读取CSV文件
        df = pd.read_csv(data_path)
        print(f"数据形状: {df.shape}")
        
        # 分离特征和标签（最后一列为标签）
        self.feature_names = df.columns[:-1].tolist()
        self.label_name = df.columns[-1]
        
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        
        print(f"特征数量: {X.shape[1]}")
        print(f"样本数量: {X.shape[0]}")
        print(f"标签类别: {np.unique(y)}")
        
        # 处理标签（简化版本）
        if y.dtype == 'object':
            # 多分类情况，使用简单的标签编码
            unique_labels = np.unique(y)
            label_map = {label: idx for idx, label in enumerate(unique_labels)}
            y = np.array([label_map[label] for label in y])
            print(f"标签编码完成，类别数: {len(unique_labels)}")
        
        # 特征标准化（简化版本，使用简单的Z-score标准化）
        X_mean = np.mean(X, axis=0)
        X_std = np.std(X, axis=0)
        X_std = np.where(X_std == 0, 1, X_std)  # 避免除零
        X = (X - X_mean) / X_std
        print("特征标准化完成")
        
        # 分割训练和测试集
        test_size = self.config.get('test_size', 0.2)
        random_state = self.config.get('random_state', 42)
        
        # 使用简单的随机分割替代sklearn的train_test_split
        np.random.seed(random_state)
        n_samples = len(X)
        n_test = int(n_samples * test_size)
        indices = np.random.permutation(n_samples)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        
        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]
        
        print(f"训练集大小: {X_train.shape}")
        print(f"测试集大小: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_info(self) -> Dict[str, Any]:
        """
        获取特征信息
        
        Returns:
            特征信息字典
        """
        return {
            'feature_names': self.feature_names,
            'label_name': self.label_name,
            'n_features': len(self.feature_names) if self.feature_names else 0,
            'n_classes': len(np.unique(self.y_train)) if hasattr(self, 'y_train') else 0
        }
    
    def inverse_transform_labels(self, y: np.ndarray) -> np.ndarray:
        """
        将编码后的标签转换回原始标签
        
        Args:
            y: 编码后的标签
            
        Returns:
            原始标签
        """
        # 简化版本：直接返回标签（因为我们已经简化了标签编码）
        return y
    
    def get_feature_subset(self, X: np.ndarray, feature_indices: list) -> np.ndarray:
        """
        获取特征子集
        
        Args:
            X: 原始特征矩阵
            feature_indices: 特征索引列表
            
        Returns:
            特征子集
        """
        return X[:, feature_indices]
    
    def get_feature_names_subset(self, feature_indices: list) -> list:
        """
        获取特征子集的名称
        
        Args:
            feature_indices: 特征索引列表
            
        Returns:
            特征名称列表
        """
        if self.feature_names is None:
            return [f"feature_{i}" for i in feature_indices]
        return [self.feature_names[i] for i in feature_indices]


class Dataset:
    """数据集类，用于存储和管理数据"""
    
    def __init__(self, X_train: np.ndarray, X_test: np.ndarray, 
                 y_train: np.ndarray, y_test: np.ndarray,
                 feature_names: list, label_name: str):
        """
        初始化数据集
        
        Args:
            X_train: 训练特征
            X_test: 测试特征
            y_train: 训练标签
            y_test: 测试标签
            feature_names: 特征名称
            label_name: 标签名称
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_names
        self.label_name = label_name
        self.n_features = X_train.shape[1]
        self.n_samples_train = X_train.shape[0]
        self.n_samples_test = X_test.shape[0]
        self.n_classes = len(np.unique(y_train))
    
    def get_feature_subset(self, feature_indices: list) -> 'Dataset':
        """
        创建特征子集的数据集
        
        Args:
            feature_indices: 特征索引列表
            
        Returns:
            新的数据集对象
        """
        X_train_subset = self.X_train[:, feature_indices]
        X_test_subset = self.X_test[:, feature_indices]
        feature_names_subset = [self.feature_names[i] for i in feature_indices]
        
        return Dataset(
            X_train_subset, X_test_subset,
            self.y_train, self.y_test,
            feature_names_subset, self.label_name
        )
    
    def get_info(self) -> Dict[str, Any]:
        """
        获取数据集信息
        
        Returns:
            数据集信息字典
        """
        return {
            'n_features': self.n_features,
            'n_samples_train': self.n_samples_train,
            'n_samples_test': self.n_samples_test,
            'n_classes': self.n_classes,
            'feature_names': self.feature_names,
            'label_name': self.label_name
        } 