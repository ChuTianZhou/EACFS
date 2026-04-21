"""
管理每个特征列对应的列级自编码器，提供批量预训练与子集编码接口。
"""
from typing import List, Optional, Dict

import os
import numpy as np
import torch

from .column_autoencoder import ColumnAutoencoder


class ColumnAEManager:
    def __init__(
            self,
            num_features: int,
            num_samples: int,
            encoding_dim: int = 7,
            hidden_sizes: Optional[List[int]] = None,
            dropout: float = 0.1,
            model_dir: str = "results/column_aes",
            device: Optional[torch.device] = None,
    ) -> None:
        self.num_features = int(num_features)
        self.num_samples = int(num_samples)
        self.encoding_dim = int(encoding_dim)
        self.hidden_sizes = hidden_sizes if hidden_sizes is not None else [128, 64]
        self.dropout = float(dropout)
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

        if device is None:
            device = torch.device("cpu")
        self.device = device

        self.autoencoders: List[ColumnAutoencoder] = [
            ColumnAutoencoder(
                input_dim=self.num_samples,  # 恢复1维输入
                encoding_dim=self.encoding_dim,
                hidden_sizes=self.hidden_sizes,
                dropout=self.dropout,
                device=self.device,
            )
            for _ in range(self.num_features)
        ]

    def _model_path(self, feature_idx: int) -> str:
        return os.path.join(self.model_dir, f"feature_{feature_idx}.pth")

    def pretrain_all(
            self,
            X_full: np.ndarray,
            epochs: int = 200,
            lr: float = 1e-3,
            weight_decay: float = 0.0,
            noise_std: float = 0.0,
            verbose: bool = True,
    ) -> None:
        assert X_full.shape[0] == self.num_samples and X_full.shape[1] == self.num_features
        for j in range(self.num_features):
            x_j = torch.tensor(X_full[:, j], dtype=torch.float32, device=self.device)
            losses = self.autoencoders[j].train_on_column(
                x_j, epochs=epochs, lr=lr, weight_decay=weight_decay, noise_std=noise_std, verbose=verbose
            )
            torch.save(self.autoencoders[j].state_dict(), self._model_path(j))

    def load_all(self) -> None:
        """加载所有列级自编码器，如果加载失败则返回False"""
        try:
            for j in range(self.num_features):
                path = self._model_path(j)
                if os.path.exists(path):
                    try:
                        state = torch.load(path, map_location=self.device)
                        self.autoencoders[j].load_state_dict(state)
                        self.autoencoders[j].eval()
                        self.autoencoders[j].freeze_parameters()
                    except Exception as e:
                        print(f"加载特征 {j} 的自编码器失败: {e}")
                        return False
            return True
        except Exception as e:
            print(f"加载列级自编码器时出错: {e}")
            return False

    def encode_subset(self, X_subset: np.ndarray, feature_indices: List[int], 
                     selection_status: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        X_subset: [M, n_j]，feature_indices: 选择的原始特征索引
        selection_status: [n_j] 选择状态张量，如果为None则不添加选择状态分量
        返回: D ∈ R^{(encoding_dim+1) × n_j} 或 D ∈ R^{encoding_dim × n_j}
        """
        if len(feature_indices) == 0:
            if selection_status is not None:
                return torch.zeros(self.encoding_dim + 1, 0, device=self.device)
            else:
                return torch.zeros(self.encoding_dim, 0, device=self.device)

        assert X_subset.shape[0] == self.num_samples
        assert X_subset.shape[1] == len(feature_indices)

        codes: List[torch.Tensor] = []
        for col_idx, feat_idx in enumerate(feature_indices):
            x_col = torch.tensor(X_subset[:, col_idx], dtype=torch.float32, device=self.device)
            ae = self.autoencoders[feat_idx]
            v = ae.encode(x_col)  # [encoding_dim]
            if v.dim() == 1:
                v = v.view(-1, 1)  # [encoding_dim, 1]
            else:
                v = v.transpose(0, 1)  # [encoding_dim, 1]
            
            # 如果提供了选择状态，添加选择状态分量
            if selection_status is not None:
                selection_val = selection_status[col_idx].view(1, 1)  # [1, 1]
                v = torch.cat([v, selection_val], dim=0)  # [encoding_dim+1, 1]
            
            codes.append(v)

        D = torch.cat(codes, dim=1)  # [encoding_dim(+1), n_j]
        return D

    @staticmethod
    def stats_aggregate(D: torch.Tensor) -> torch.Tensor:
        """
        将 D[encoding_dim(+1), n_j] 聚合成 D'[encoding_dim, 8]
        统计量：mean, std, max, min, p25, p50, p75, selection_status
        """
        total_dim, n_j = D.size(0), D.size(1)
        if n_j == 0:
            # 根据输入维度确定输出维度
            if total_dim > 7:  # 包含选择状态分量
                return torch.zeros(7, 8, device=D.device)
            else:
                return torch.zeros(7, 7, device=D.device)

        # 判断是否包含选择状态分量
        has_selection = total_dim > 7
        if has_selection:
            encoding_dim = total_dim - 1
            selection_row = D[-1, :]  # 选择状态行
        else:
            encoding_dim = total_dim

        stats_rows: List[torch.Tensor] = []
        for r in range(encoding_dim):
            row = D[r, :]
            mean = row.mean()
            std = row.std(unbiased=False)
            mx = row.max()
            mn = row.min()
            if row.numel() > 1:
                p25 = torch.quantile(row, 0.25)
                p50 = torch.quantile(row, 0.50)
                p75 = torch.quantile(row, 0.75)
            else:
                p25 = p50 = p75 = mean
            
            if has_selection:
                # 选择状态统计：由于所有特征的选择状态相同，取第一个值
                selection_status = selection_row[0] if selection_row.numel() > 0 else torch.tensor(0.0, device=D.device)
                stats_row = torch.stack([mean, std, mx, mn, p25, p50, p75, selection_status], dim=0)  # [8]
            else:
                stats_row = torch.stack([mean, std, mx, mn, p25, p50, p75], dim=0)  # [7]
            
            stats_rows.append(stats_row)

        D_prime = torch.stack(stats_rows, dim=0)  # [encoding_dim, 7/8]
        return D_prime
