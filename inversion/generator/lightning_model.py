from __future__ import annotations

import lightning as L
import torch
import torch.nn.functional as F
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .model import *


class EndpointFlowModule(L.LightningModule):
    def __init__(self, data_dim: int = 80, width: int = 256, depth: int = 4, learning_rate: float = 2e-4, validation_seed: int = 10005,
                  mean: torch.Tensor | None = None, std: torch.Tensor | None = None, n_fractures: int = 20, token_dim: int = 4,
                  n_heads: int = 4, back_bone: str = "set_transformer") -> None:
        super().__init__()

        self.save_hyperparameters(ignore=["mean", "std"])

        if back_bone == "set_transformer":
            self.model = set_transformer(data_dim=data_dim, width=width, depth=depth, n_heads=n_heads, token_dim=token_dim)
        elif back_bone == "set_transformer_rope":
            self.model = set_transformer_rope(data_dim=data_dim, width=width, depth=depth, n_heads=n_heads, token_dim=token_dim)
        elif back_bone == "mlp":
            self.model = EndpointVelocityMLP(data_dim=data_dim, width=width, depth=depth)

        mean = torch.zeros(data_dim) if mean is None else torch.as_tensor(mean, dtype=torch.float32)
        std = torch.ones(data_dim) if std is None else torch.as_tensor(std, dtype=torch.float32)

        self.register_buffer("data_mean", mean)
        self.register_buffer("data_std", std)

    def get_x(self, batch) -> torch.Tensor:
        return batch["x"] if isinstance(batch, dict) else batch

    def flow_matching_loss(self, target: torch.Tensor, noise: torch.Tensor | None = None, time_value: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(target)

        if time_value is None:
            time_value = torch.rand(len(target), device=target.device)

        state_t = (1.0 - time_value[:, None]) * noise + time_value[:, None] * target
        true_velocity = target - noise
        predicted_velocity = self.model(state_t, time_value)

        return F.mse_loss(predicted_velocity, true_velocity)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        target = self.get_x(batch)
        loss = self.flow_matching_loss(target)

        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(target),sync_dist=True)

        return loss

    def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
        target = self.get_x(batch)

        generator = torch.Generator().manual_seed(self.hparams.validation_seed + batch_idx)
        noise = torch.randn(target.shape, generator=generator, dtype=target.dtype).to(target.device)
        time_value = torch.rand(len(target), generator=generator, dtype=target.dtype).to(target.device)

        loss = self.flow_matching_loss(target, noise=noise, time_value=time_value)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(target),sync_dist=True)

        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)

    def denormalize(self, normalized_endpoints: torch.Tensor) -> torch.Tensor:
        return normalized_endpoints * self.data_std + self.data_mean
