from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim


class ColumnAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        encoding_dim: int = 7,
        hidden_sizes: Optional[List[int]] = None,
        dropout: float = 0.1,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [128, 64]

        self.input_dim = int(input_dim)
        self.encoding_dim = int(encoding_dim)
        self.hidden_sizes = list(hidden_sizes)
        self.dropout_p = float(dropout)

        layers: List[nn.Module] = []
        prev = self.input_dim
        for hs in self.hidden_sizes:
            layers.extend([nn.Linear(prev, hs), nn.ReLU(), nn.Dropout(self.dropout_p)])
            prev = hs
        layers.append(nn.Linear(prev, self.encoding_dim))
        self.encoder = nn.Sequential(*layers)

        dec_layers: List[nn.Module] = []
        prev = self.encoding_dim
        for hs in reversed(self.hidden_sizes):
            dec_layers.extend([nn.Linear(prev, hs), nn.ReLU(), nn.Dropout(self.dropout_p)])
            prev = hs
        dec_layers.append(nn.Linear(prev, self.input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        self.criterion = nn.MSELoss()

        if device is None:
            device = torch.device("cpu")
        self.device = device
        self.to(self.device)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [M] 或 [batch, M]
        返回: [encoding_dim]
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.to(self.device)
        self.eval()
        with torch.no_grad():
            z = self.encoder(x)
            if z.dim() == 2 and z.size(0) == 1:
                z = z.squeeze(0)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 1:
            z = z.unsqueeze(0)
        z = z.to(self.device)
        self.eval()
        with torch.no_grad():
            x_rec = self.decoder(z)
            if x_rec.dim() == 2 and x_rec.size(0) == 1:
                x_rec = x_rec.squeeze(0)
        return x_rec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def freeze_parameters(self) -> None:
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_parameters(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def train_on_column(
        self,
        column_values: torch.Tensor,
        epochs: int = 200,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        noise_std: float = 0.0,
        verbose: bool = False,
    ) -> List[float]:
        self.train()
        column_values = column_values.to(self.device).float().view(1, -1)
        optimizer = optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

        losses: List[float] = []
        for epoch in range(epochs):
            optimizer.zero_grad()
            if noise_std > 0.0:
                noisy = column_values + noise_std * torch.randn_like(column_values)
            else:
                noisy = column_values
            recon = self.forward(noisy)
            loss = self.criterion(recon, column_values)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        self.eval()
        return losses


