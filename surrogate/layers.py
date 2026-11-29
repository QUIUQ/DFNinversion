import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width))


class CrossDecoderLayer(nn.Module):

    def __init__(self, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(128)
        self.memory_norm = nn.LayerNorm(128)
        self.attention = nn.MultiheadAttention(128, 8, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, 128),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, memory, padding):
        q = self.query_norm(query)
        m = self.memory_norm(memory)
        update, _ = self.attention(q, m, m, key_padding_mask=padding, need_weights=False)
        query = query + self.dropout(update)
        return query + self.dropout(self.ffn(query))


class RawGraphLayer(nn.Module):

    def __init__(self):
        super().__init__()
        self.edge_mm = mlp(19, 32)
        self.edge_mc = mlp(22, 32)
        self.edge_cm = mlp(22, 32)
        self.edge_cc = mlp(25, 32)
        self.node_matrix = mlp(36, 32)
        self.node_chunk = mlp(39, 32)

    def forward(self, matrix, chunks, edge_attr, edge_index, valid_chunk):
        batch, cells, _ = matrix.shape
        chunk_count = chunks.shape[1]
        stride = cells + chunk_count
        source, target = edge_index
        source_case, source_node = torch.div(source, stride, rounding_mode='floor'), source % stride
        target_case, target_node = torch.div(target, stride, rounding_mode='floor'), target % stride
        source_is_matrix = source_node < cells
        target_is_matrix = target_node < cells

        edges = edge_attr.new_zeros(edge_attr.shape[0], 32)
        groups = (
            (True, True, self.edge_mm), (True, False, self.edge_mc),
            (False, True, self.edge_cm), (False, False, self.edge_cc),
        )
        for source_matrix, target_matrix, layer in groups:
            selected = (source_is_matrix == source_matrix) & (target_is_matrix == target_matrix)
            ids = torch.where(selected)[0]
            if source_matrix:
                source_features = matrix[source_case[ids], source_node[ids]]
            else:
                source_features = chunks[source_case[ids], source_node[ids] - cells]
            if target_matrix:
                target_features = matrix[target_case[ids], target_node[ids]]
            else:
                target_features = chunks[target_case[ids], target_node[ids] - cells]
            inputs = torch.cat([source_features, target_features, edge_attr[ids]], dim=-1)
            edges = edges.index_copy(0, ids, layer(inputs))

        degree = torch.bincount(target, minlength=batch * stride).to(matrix.dtype).unsqueeze(-1)
        incoming = matrix.new_zeros(batch * stride, 32)
        incoming.index_add_(0, target, edges)
        incoming = (incoming / degree.clamp_min(1)).reshape(batch, stride, 32)
        matrix = self.node_matrix(torch.cat([matrix, incoming[:, :cells]], dim=-1))
        chunks = self.node_chunk(torch.cat([chunks, incoming[:, cells:]], dim=-1))
        chunks = chunks.masked_fill(~valid_chunk.unsqueeze(-1), 0.)
        return matrix, chunks, edges, degree


class TemporalBlock(nn.Module):

    def __init__(self, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.attention = nn.MultiheadAttention(32, 4, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(32), nn.Linear(32, 128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, 32),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, times):
        batch, steps, cells, width = features.shape
        per_cell = features.permute(0, 2, 1, 3)
        outputs = []
        for case in range(batch):
            x = per_cell[case]
            q = self.norm(x)
            future = times[case][None, :] > times[case][:, None]
            update, _ = self.attention(q, q, q, attn_mask=future, need_weights=False)
            x = x + self.dropout(update)
            outputs.append(x + self.dropout(self.ffn(x)))
        return torch.stack(outputs).permute(0, 2, 1, 3)


class SpatialBlock(nn.Module):

    def __init__(self, dropout, field_size=64, patch_size=4):
        super().__init__()
        self.field_size = field_size
        self.patch_size = patch_size
        self.patch_conv = nn.Conv2d(32, 128, kernel_size=patch_size, stride=patch_size)
        self.position = nn.Linear(2, 128)
        self.norm = nn.LayerNorm(128)
        self.attention = nn.MultiheadAttention(128, 4, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, 128),
        )
        self.restore = nn.ConvTranspose2d(128, 32, kernel_size=patch_size, stride=patch_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, query_xy):
        batch, steps, _, channels = features.shape
        size, patch = self.field_size, self.patch_size
        rows = size // patch
        grid = features.reshape(batch * steps, size, size, channels).permute(0, 3, 1, 2)
        tokens = self.patch_conv(grid).flatten(2).transpose(1, 2)

        coords = query_xy.transpose(1, 2).reshape(batch, 2, size, size)
        patch_xy = F.avg_pool2d(coords, patch).flatten(2).transpose(1, 2)
        position = self.position(patch_xy)[:, None].expand(-1, steps, -1, -1)
        tokens = tokens + position.reshape(batch * steps, rows * rows, 128)
        q = self.norm(tokens)
        update, _ = self.attention(q, q, q, need_weights=False)
        tokens = tokens + self.dropout(update)
        tokens = tokens + self.dropout(self.ffn(tokens))

        patch_grid = tokens.transpose(1, 2).reshape(batch * steps, 128, rows, rows)
        update = self.restore(patch_grid)
        update = update.permute(0, 2, 3, 1).reshape(batch, steps, size * size, 32)
        return features + update
