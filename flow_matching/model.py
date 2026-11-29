from __future__ import annotations

import torch
from torch import nn


class set_transformer(nn.Module):

    def __init__(self, data_dim: int = 80, width: int = 128, depth: int = 2, n_heads: int = 4, token_dim: int = 4) -> None:
        super().__init__()
        self.data_dim = int(data_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.n_heads = int(n_heads)
        self.token_dim = int(token_dim)

        self.input_proj = nn.Linear(self.token_dim, self.width)
        self.time_proj = nn.Sequential(nn.Linear(1, self.width), nn.SiLU(), nn.Linear(self.width, self.width))
        self.transformer_layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(d_model=self.width, nhead=self.n_heads, batch_first=True, dim_feedforward=4 * self.width) for _ in range(self.depth)]
        )
        self.output_proj = nn.Linear(self.width, self.token_dim)

    def forward(self, endpoints_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        batch_size = endpoints_t.shape[0]

        x = endpoints_t.view(batch_size, -1, self.token_dim)
        time = self.time_proj(time.unsqueeze(1))
        x = self.input_proj(x)
        x = torch.cat([x, time.unsqueeze(1)], dim=1)

        for layer in self.transformer_layers:
            x = layer(x)
        x = x[:, :-1, :]
        x = self.output_proj(x)
        return x.view(batch_size, -1)


def rope_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class RopeEncoderLayer(nn.Module):

    def __init__(self, width: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.linear1 = nn.Linear(width, 4 * width)
        self.linear2 = nn.Linear(4 * width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch_size, n_tokens, width = x.shape
        q, k, v = self.qkv(x).view(batch_size, n_tokens, 3, self.n_heads, width // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = rope_rotate(q, cos, sin), rope_rotate(k, cos, sin)
        attention = nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout.p if self.training else 0.0)
        attention = attention.transpose(1, 2).reshape(batch_size, n_tokens, width)
        x = self.norm1(x + self.dropout(self.attention_out(attention)))
        x = self.norm2(x + self.dropout(self.linear2(self.dropout(torch.relu(self.linear1(x))))))
        return x


class set_transformer_rope(nn.Module):

    def __init__(self, data_dim: int = 80, width: int = 128, depth: int = 2, n_heads: int = 4, token_dim: int = 4, rope_base: float = 100.0) -> None:
        super().__init__()
        if width % n_heads or (width // n_heads) % 2:
            raise ValueError("width / n_heads must be an even integer")
        self.data_dim = int(data_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.n_heads = int(n_heads)
        self.token_dim = int(token_dim)

        self.input_proj = nn.Linear(self.token_dim, self.width)
        self.time_proj = nn.Sequential(nn.Linear(1, self.width), nn.SiLU(), nn.Linear(self.width, self.width))
        self.transformer_layers = nn.ModuleList([RopeEncoderLayer(self.width, self.n_heads) for _ in range(self.depth)])
        self.output_proj = nn.Linear(self.width, self.token_dim)

        head_dim = self.width // self.n_heads
        n_frac = self.data_dim // self.token_dim
        position = torch.cat([torch.arange(1, n_frac + 1), torch.zeros(1)]).float()
        frequency = rope_base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angle = position[:, None] * frequency[None, :]
        self.register_buffer("rope_cos", angle.cos(), persistent=False)
        self.register_buffer("rope_sin", angle.sin(), persistent=False)

    def forward(self, endpoints_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        batch_size = endpoints_t.shape[0]

        x = endpoints_t.view(batch_size, -1, self.token_dim)
        time = self.time_proj(time.unsqueeze(1))
        x = self.input_proj(x)
        x = torch.cat([x, time.unsqueeze(1)], dim=1)

        for layer in self.transformer_layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        x = x[:, :-1, :]
        x = self.output_proj(x)
        return x.view(batch_size, -1)
