from __future__ import annotations

import lightning as L
import torch
import torch.nn.functional as F

from model import set_transformer, set_transformer_rope


class EndpointFlowModule(L.LightningModule):

    def __init__(self, data_dim: int = 80, width: int = 128, depth: int = 2, learning_rate: float = 2e-4, validation_seed: int = 10005,
                 mean: torch.Tensor | None = None, std: torch.Tensor | None = None, n_fractures: int = 20, token_dim: int = 4,
                 n_heads: int = 4, back_bone: str = "set_transformer") -> None:
        super().__init__()

        self.save_hyperparameters(ignore=["mean", "std"])

        backbone = {"set_transformer": set_transformer, "set_transformer_rope": set_transformer_rope}[back_bone]
        self.model = backbone(data_dim=data_dim, width=width, depth=depth, n_heads=n_heads, token_dim=token_dim)

        self.register_buffer("data_mean", torch.zeros(data_dim) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("data_std", torch.ones(data_dim) if std is None else torch.as_tensor(std, dtype=torch.float32))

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
        loss = self.flow_matching_loss(batch)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch))
        return loss

    def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.hparams.validation_seed + batch_idx)
        noise = torch.randn(batch.shape, generator=generator, dtype=batch.dtype).to(batch.device)
        time_value = torch.rand(len(batch), generator=generator, dtype=batch.dtype).to(batch.device)

        loss = self.flow_matching_loss(batch, noise=noise, time_value=time_value)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch))
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)

    def denormalize(self, normalized_endpoints: torch.Tensor) -> torch.Tensor:
        return normalized_endpoints * self.data_std + self.data_mean

    @torch.no_grad()
    def generate(self, z: torch.Tensor, steps: int = 100) -> torch.Tensor:
        x = z
        for step in range(steps):
            time = torch.full((len(x),), step / steps, device=x.device, dtype=x.dtype)
            x = x + self.model(x, time) / steps
        return self.denormalize(x).reshape(len(z), self.hparams.n_fractures, 4)
