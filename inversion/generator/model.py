from __future__ import annotations

import torch
from torch import nn


class EndpointVelocityMLP(nn.Module):

    def __init__(self, data_dim: int = 80, width: int = 256, depth: int = 4) -> None:
        super().__init__()
        if data_dim <= 0 or width <= 0 or depth <= 0:
            raise ValueError("data_dim, width, and depth must be positive")
        self.data_dim = int(data_dim)
        layers: list[nn.Module] = [nn.Linear(self.data_dim + 1, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.SiLU()])
        layers.append(nn.Linear(width, self.data_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, endpoints_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        if endpoints_t.ndim != 2 or endpoints_t.shape[1] != self.data_dim:
            raise ValueError(
                f"expected (batch, {self.data_dim}), got {tuple(endpoints_t.shape)}"
            )
        if time.ndim != 1 or len(time) != len(endpoints_t):
            raise ValueError("time must have shape (batch,)")
        return self.network(torch.cat([endpoints_t, time.unsqueeze(1)], dim=1))

class set_transformer(nn.Module):

    def __init__(self, data_dim: int = 80, width: int = 256, depth: int = 4, n_heads: int = 4, token_dim: int = 4) -> None:
        super().__init__()
        if data_dim <= 0 or width <= 0 or depth <= 0 or n_heads <= 0:
            raise ValueError("data_dim, width, depth, and n_heads must be positive")
        self.data_dim = int(data_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.n_heads = int(n_heads)
        self.token_dim = int(token_dim)

        self.input_proj = nn.Linear(self.token_dim, self.width)
        self.time_proj = nn.Sequential(nn.Linear(1, self.width), nn.SiLU(), nn.Linear(self.width, self.width))
        self.transformer_layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(d_model=self.width, nhead=self.n_heads,batch_first=True,dim_feedforward=4 * self.width,) for _ in range(self.depth)]
        )
        self.output_proj = nn.Linear(self.width, self.token_dim)

    def forward(self, endpoints_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        if time.ndim != 1 or len(time) != len(endpoints_t):
            raise ValueError("time must have shape (batch,)")

        batch_size = endpoints_t.shape[0]

        x = endpoints_t.view(batch_size, -1, self.token_dim)


        time = self.time_proj(time.unsqueeze(1))
        x  = self.input_proj(x)

        x = torch.cat([x, time.unsqueeze(1)], dim=1)

        for layer in self.transformer_layers:
            x = layer(x)
        x = x[:, :-1, :]
        x = self.output_proj(x)
        x = x.view(batch_size, -1)

        return x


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
        if data_dim <= 0 or width <= 0 or depth <= 0 or n_heads <= 0:
            raise ValueError("data_dim, width, depth, and n_heads must be positive")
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
        if time.ndim != 1 or len(time) != len(endpoints_t):
            raise ValueError("time must have shape (batch,)")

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

class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        g1 = 8 if in_ch % 8 == 0 else 1
        g2 = 8 if out_ch % 8 == 0 else 1
        self.main = nn.Sequential(
            nn.GroupNorm(g1, in_ch), nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(g2, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x) + self.skip(x)


def GN(c):
    g = min(8, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


class ResBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            GN(in_c), nn.SiLU(), nn.Conv2d(in_c, out_c, 3, padding=1),
            GN(out_c), nn.SiLU(), nn.Conv2d(out_c, out_c, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        return self.block(x) + self.skip(x)


class FlexibleUNet(nn.Module):
    def __init__(self, in_channels=20, base_channels=32, depth=3):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        ch = [base_channels * 2**i for i in range(depth)]
        self.input = ResBlock(in_channels + 1, ch[0])
        self.down = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1),
                ResBlock(ch[i + 1], ch[i + 1]),
            ) for i in range(depth - 1)
        ])
        self.middle = ResBlock(ch[-1], ch[-1])
        self.up = nn.ModuleList([
            nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2)
            for i in range(depth - 1, 0, -1)
        ])
        self.decode = nn.ModuleList([
            ResBlock(2 * ch[i - 1], ch[i - 1])
            for i in range(depth - 1, 0, -1)
        ])
        self.output = nn.Conv2d(ch[0], in_channels, 1)

    def forward(self, image_t, time):
        time_map = time[:, None, None, None].expand(-1, 1, *image_t.shape[-2:])
        x = self.input(torch.cat([image_t, time_map], dim=1))
        skips = []

        for down in self.down:
            skips.append(x)
            x = down(x)

        x = self.middle(x)

        for up, decode, skip in zip(self.up, self.decode, reversed(skips)):
            x = decode(torch.cat([up(x), skip], dim=1))

        return self.output(x)
