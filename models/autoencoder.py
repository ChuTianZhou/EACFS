"""
自编码器 - 用于特征降维和重构
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import warnings

# 过滤警告
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)


class Autoencoder(nn.Module):
    """自编码器 - 用于特征降维和重构"""
    
    def __init__(self, n_features: int, encoding_dim: int = 32, hidden_sizes: List[int] = None, 
                 dropout: float = 0.2):
        """
        初始化自编码器
        
        Args:
            n_features: 原始特征数量
            encoding_dim: 编码后的维度
            hidden_sizes: 隐藏层大小列表，默认 [128, 64]
            dropout: Dropout率
        """
        super(Autoencoder, self).__init__()
        
        self.n_features = n_features
        self.encoding_dim = encoding_dim
        
        # 检查CUDA可用性
        self.device = torch.device('cpu')
        print(f"自编码器使用设备: {self.device}")
        
        # 默认隐藏层大小
        if hidden_sizes is None:
            hidden_sizes = [128, 64]
        
        # 编码器
        encoder_layers = []
        input_size = n_features
        
        for hidden_size in hidden_sizes:
            encoder_layers.extend([
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(hidden_size)
            ])
            input_size = hidden_size
        
        # 编码层
        encoder_layers.append(nn.Linear(input_size, encoding_dim))
        encoder_layers.append(nn.ReLU())
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # 解码器（对称结构）
        decoder_layers = []
        input_size = encoding_dim
        
        for hidden_size in reversed(hidden_sizes):
            decoder_layers.extend([
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(hidden_size)
            ])
            input_size = hidden_size
        
        # 输出层
        decoder_layers.append(nn.Linear(input_size, n_features))
        
        self.decoder = nn.Sequential(*decoder_layers)
        
        # 将模型移动到指定设备
        self.to(self.device)
        
        # 确保所有子模块都在正确的设备上
        self.encoder = self.encoder.to(self.device)
        self.decoder = self.decoder.to(self.device)
        

        
        # 优化器
        self.optimizer = optim.Adam(self.parameters(), lr=0.001)
        self.criterion = nn.MSELoss().to(self.device)
        
        # 训练历史
        self.training_history = []
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码输入数据
        
        Args:
            x: 输入张量 (batch_size, n_features)
            
        Returns:
            编码后的张量 (batch_size, encoding_dim)
        """
        # 确保输入数据在正确的设备上
        if x.device != self.device:
            x = x.to(self.device)
        
        # 对于单个样本，切换到评估模式以避免BatchNorm问题
        if x.size(0) == 1:
            self.eval()
            with torch.no_grad():
                return self.encoder(x)
        else:
            return self.encoder(x)
    
    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """
        解码编码后的数据
        
        Args:
            x: 编码后的张量 (batch_size, encoding_dim)
            
        Returns:
            解码后的张量 (batch_size, n_features)
        """
        # 确保输入数据在正确的设备上
        if x.device != self.device:
            x = x.to(self.device)
        
        # 对于单个样本，切换到评估模式以避免BatchNorm问题
        if x.size(0) == 1:
            self.eval()
            with torch.no_grad():
                return self.decoder(x)
        else:
            return self.decoder(x)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, n_features)
            
        Returns:
            (编码输出, 解码输出)
        """
        # 确保输入数据在正确的设备上
        if x.device != self.device:
            x = x.to(self.device)
        
        # 对于单个样本，切换到评估模式以避免BatchNorm问题
        if x.size(0) == 1:
            self.eval()
            with torch.no_grad():
                encoded = self.encoder(x)
                decoded = self.decoder(encoded)
                return encoded, decoded
        else:
            encoded = self.encoder(x)
            decoded = self.decoder(encoded)
            return encoded, decoded
    
    def train_step(self, features: torch.Tensor) -> float:
        """
        训练一步
        
        Args:
            features: 输入特征 (batch_size, n_features)
            
        Returns:
            训练损失
        """
        # 确保输入数据在正确的设备上
        if features.device != self.device:
            features = features.to(self.device)
        
        self.train()
        
        # 前向传播
        encoded, decoded = self.forward(features)
        
        # 计算损失
        loss = self.criterion(decoded, features)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def train_autoencoder(self, training_data: np.ndarray, epochs: int = 50, 
                          batch_size: int = 32, validation_split: float = 0.2) -> Dict[str, List[float]]:
        """
        训练自编码器
        
        Args:
            training_data: 训练数据 (n_samples, n_features)
            epochs: 训练轮数
            batch_size: 批次大小
            validation_split: 验证集比例
            
        Returns:
            训练历史字典
        """
        print(f"自编码器使用设备: {self.device}")
        
        # 分割训练集和验证集
        n_samples = training_data.shape[0]
        n_val = int(n_samples * validation_split)
        n_train = n_samples - n_val
        
        # 随机打乱数据
        indices = np.random.permutation(n_samples)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        train_data = training_data[train_indices]
        val_data = training_data[val_indices]
        
        print(f"训练集大小: {train_data.shape}, 验证集大小: {val_data.shape}")
        
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            # 训练阶段
            self.train()
            epoch_train_loss = 0.0
            num_batches = 0
            
            # 随机打乱训练数据
            train_indices_shuffled = np.random.permutation(len(train_data))
            
            for i in range(0, len(train_data), batch_size):
                batch_indices = train_indices_shuffled[i:i + batch_size]
                batch_data = train_data[batch_indices]
                
                if len(batch_data) < 2:  # 跳过太小的批次
                    continue
                
                # 转换为张量并移动到设备
                features = torch.FloatTensor(batch_data).to(self.device)
                
                # 训练一步
                loss = self.train_step(features)
                epoch_train_loss += loss
                num_batches += 1
            
            if num_batches > 0:
                avg_train_loss = epoch_train_loss / num_batches
                train_losses.append(avg_train_loss)
            else:
                avg_train_loss = 0.0
                train_losses.append(avg_train_loss)
            
            # 验证阶段
            self.eval()
            with torch.no_grad():
                val_features = torch.FloatTensor(val_data).to(self.device)
                encoded, decoded = self.forward(val_features)
                val_loss = self.criterion(decoded, val_features).item()
                val_losses.append(val_loss)
            
            # 打印进度
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}: 训练损失 = {avg_train_loss:.6f}, 验证损失 = {val_loss:.6f}")
        
        # 保存训练历史
        self.training_history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'epochs': epochs,
            'batch_size': batch_size
        }
        
        return self.training_history
    
    def save_model(self, path: str):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'n_features': self.n_features,
            'encoding_dim': self.encoding_dim,
            'training_history': self.training_history
        }, path)
    
    def load_model(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location='cpu')
        self.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_history = checkpoint.get('training_history', {})
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            'n_features': self.n_features,
            'encoding_dim': self.encoding_dim,
            'total_params': sum(p.numel() for p in self.parameters()),
            'trainable_params': sum(p.numel() for p in self.parameters() if p.requires_grad),
            'training_samples': len(self.training_history.get('train_losses', []))
        }
    
    def freeze_parameters(self):
        """冻结所有参数"""
        for param in self.parameters():
            param.requires_grad = False
        print("自编码器参数已冻结")
    
    def unfreeze_parameters(self):
        """解冻所有参数"""
        for param in self.parameters():
            param.requires_grad = True
        print("自编码器参数已解冻")


def create_autoencoder(config: Dict[str, Any], n_features: int) -> Autoencoder:
    """
    创建自编码器实例
    
    Args:
        config: 配置字典
        n_features: 特征数量
        
    Returns:
        自编码器实例
    """
    encoding_dim = config.get('autoencoder_encoding_dim', 32)
    hidden_sizes = config.get('autoencoder_hidden_sizes', [128, 64])
    dropout = config.get('autoencoder_dropout', 0.2)
    
    autoencoder = Autoencoder(
        n_features=n_features,
        encoding_dim=encoding_dim,
        hidden_sizes=hidden_sizes,
        dropout=dropout
    )
    
    return autoencoder
