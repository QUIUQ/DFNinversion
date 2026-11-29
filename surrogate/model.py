import torch
from torch import nn
from torch.nn import functional as F

from .geometry import prepare_raw_features
from .layers import CrossDecoderLayer, RawGraphLayer, SpatialBlock, TemporalBlock
from .backbone import SequenceDualChunkXYT, FusionBlock, LocalStateUpdate


class LearnedParentPool(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, chunks, parent_id, valid_chunk, parent_count):
        batch, _, width = chunks.shape
        scores = self.score(chunks).squeeze(-1).float().masked_fill(~valid_chunk, -torch.inf)
        largest = scores.new_full((batch, parent_count), -torch.inf)
        largest.scatter_reduce_(1, parent_id, scores, reduce='amax', include_self=True)
        maximum = largest.gather(1, parent_id)
        shifted = torch.where(valid_chunk, scores - maximum, torch.zeros_like(scores))
        weights = shifted.exp().masked_fill(~valid_chunk, 0.)
        total = weights.new_zeros(batch, parent_count)
        total.scatter_add_(1, parent_id, weights)
        weights = weights / total.gather(1, parent_id).clamp_min(1e-8)
        summary = chunks.new_zeros(batch, parent_count, width)
        summary.scatter_add_(1, parent_id[..., None].expand(-1, -1, width),
                             chunks * weights.to(chunks.dtype)[..., None])
        return summary


class DualRound(nn.Module):

    def __init__(self, width, local_width, heads, dropout, patch, local_layers, global_layers):
        super().__init__()
        self.local = LocalStateUpdate(local_width, local_layers)
        self.patch_position = nn.Linear(2, width)
        self.modality = nn.Parameter(torch.randn(2, width) * .02)
        self.global_blocks = nn.ModuleList(
            [FusionBlock(width, heads, dropout) for _ in range(global_layers)])
        self.global_norm = nn.LayerNorm(width)
        self.local_pool = LearnedParentPool(width)
        self.local_to_patch = nn.Conv2d(local_width, width, patch, stride=patch)
        self.local_to_parent = nn.Linear(local_width, width)
        self.global_to_matrix = nn.ConvTranspose2d(width, local_width, patch, stride=patch)
        self.global_to_chunk = nn.Linear(width, local_width)

    def forward(self, matrix, chunks, edges, patches, parents, geometry,
                valid_chunk, degree, patch_xy, size):
        batch, cells, _ = matrix.shape
        valid_parent = geometry['valid']
        parent_id = geometry['local_parent_id']
        patch_count = patches.shape[1]
        rows = size // self.local_to_patch.kernel_size[0]

        local_matrix, local_chunks, edges = self.local(matrix, chunks, edges, geometry, degree)
        local_chunks = local_chunks.masked_fill(~valid_chunk[..., None], 0.)

        tokens = torch.cat([patches + self.patch_position(patch_xy) + self.modality[0],
                            parents + self.modality[1]], dim=1)
        padding = F.pad(~valid_parent, (patch_count, 0), value=False)
        for layer in self.global_blocks:
            tokens = layer(tokens, padding)
        tokens = self.global_norm(tokens).masked_fill(padding[..., None], 0.)
        global_patches, global_parents = tokens[:, :patch_count], tokens[:, patch_count:]

        local_grid = local_matrix.transpose(1, 2).reshape(batch, -1, size, size).contiguous()
        local_patch = self.local_to_patch(local_grid).flatten(2).transpose(1, 2)
        projected_chunks = self.local_to_parent(local_chunks)
        local_parent = self.local_pool(projected_chunks, parent_id, valid_chunk, parents.shape[1])
        patch_grid = global_patches.transpose(1, 2).reshape(batch, -1, rows, rows)
        matrix_context = self.global_to_matrix(patch_grid).flatten(2).transpose(1, 2)
        parent_context = self.global_to_chunk(global_parents).gather(
            1, parent_id[..., None].expand(-1, -1, chunks.shape[-1]))

        matrix = local_matrix + matrix_context
        chunks = (local_chunks + parent_context).masked_fill(~valid_chunk[..., None], 0.)
        patches = global_patches + local_patch
        parents = global_parents + local_parent
        parents = parents.masked_fill(~valid_parent[..., None], 0.)
        return matrix, chunks, edges, patches, parents


class SurrogateModel(SequenceDualChunkXYT):

    model_name = 'Dual Chunk: raw XY decoder query'

    def __init__(self, local_gnn_layers=4, **kwargs):
        super().__init__(local_gnn_layers=local_gnn_layers, **kwargs)
        width = self.hparams.width
        local_width = self.hparams.exchange_width
        patch = self.hparams.patch_size
        self.matrix_embed = nn.Sequential(nn.Linear(4, width), nn.GELU(),
                                          nn.Linear(width, width))
        del self.matrix_property
        self.raw_graph = RawGraphLayer()
        self.chunk_embed = nn.Sequential(nn.Linear(7, width), nn.GELU(),
                                         nn.Linear(width, width))
        self.initial_parent_pool = LearnedParentPool(width)
        self.chunk_to_parent = nn.Linear(width, width)
        self.rounds = nn.ModuleList([
            DualRound(width, local_width, self.hparams.heads, self.hparams.dropout,
                      patch, local_gnn_layers - int(i == 0), self.hparams.fusion_layers)
            for i in range(self.hparams.exchange_rounds)
        ])
        self.final_parent_pool = LearnedParentPool(width)
        self.final_local_to_patch = nn.Conv2d(local_width, width, patch, stride=patch)
        self.final_local_to_parent = nn.Linear(local_width, width)
        del self.embed, self.edge_embed
        self.temporal = nn.ModuleList([TemporalBlock(self.hparams.dropout) for _ in range(2)])
        self.spatial_time = nn.ModuleList([
            SpatialBlock(self.hparams.dropout, self.hparams.field_size, self.hparams.spatial_patch_size)
            for _ in range(2)
        ])
        self.query_embed = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, 128))
        self.decoder = nn.ModuleList([
            CrossDecoderLayer(self.hparams.dropout) for _ in range(self.hparams.decoder_layers)
        ])

    def prepare_geometry(self, geometry):
        if 'query_features' in geometry:
            geometry = dict(geometry)
            geometry['query_features'] = geometry['query_features'][..., :2]
        return geometry

    def encode_geometry(self, geometry):
        geometry = self.prepare_geometry(geometry)
        raw = prepare_raw_features(geometry, self.hparams.field_size)
        valid_parent = geometry['valid']
        valid_chunk = raw['local_chunk_valid']
        parent_id = geometry['local_parent_id']
        chunk_embeddings = self.chunk_embed(raw['chunk_raw']).masked_fill(~valid_chunk[..., None], 0.)
        summary = self.initial_parent_pool(chunk_embeddings, parent_id, valid_chunk, valid_parent.shape[1])
        parents = self.chunk_to_parent(summary).masked_fill(~valid_parent[..., None], 0.)
        relations = geometry['pair_features'].float() if self.hparams.connectivity_bias else None
        for layer in self.encoder:
            parents = layer(parents, valid_parent, relations)
        parents = self.memory_norm(parents).masked_fill(~valid_parent[..., None], 0.)

        batch, size, patch = len(parents), self.hparams.field_size, self.hparams.patch_size
        positions = geometry.get('query_features')
        if positions is None:
            positions = self.grid_query_features[None, :, :2].expand(batch, -1, -1)
        matrix_initial = self.matrix_embed(raw['matrix_raw'])
        patch_xy = F.avg_pool2d(
            positions.transpose(1, 2).reshape(batch, 2, size, size), patch
        ).flatten(2).transpose(1, 2)
        patches = self.patch_embed(matrix_initial.transpose(1, 2).reshape(
            batch, self.hparams.width, size, size)).flatten(2).transpose(1, 2)

        matrix, chunks, edges, degree = self.raw_graph(
            raw['matrix_raw'], raw['chunk_raw'], raw['local_edge_attr'],
            geometry['local_edge_index'], valid_chunk)
        for block in self.rounds:
            matrix, chunks, edges, patches, parents = block(
                matrix, chunks, edges, patches, parents, geometry,
                valid_chunk, degree, patch_xy, size)

        local_grid = matrix.transpose(1, 2).reshape(batch, -1, size, size).contiguous()
        final_patch = patches + self.final_local_to_patch(local_grid).flatten(2).transpose(1, 2)
        projected_chunks = self.final_local_to_parent(chunks)
        final_parent = parents + self.final_parent_pool(
            projected_chunks, parent_id, valid_chunk, parents.shape[1])
        final_patch = final_patch + self.patch_position(patch_xy) + self.modality[0]
        final_parent = final_parent + self.modality[1]
        tokens = torch.cat([final_patch, final_parent], dim=1)
        padding = F.pad(~valid_parent, (final_patch.shape[1], 0), value=False)
        tokens = self.fusion_norm(tokens).masked_fill(padding[..., None], 0.)
        return parents, matrix, tokens, padding

    def predict_times(self, memory, geometry, times):
        _, _, tokens, padding = memory
        geometry = self.prepare_geometry(geometry)
        spatial_features = geometry.get('query_features')
        if spatial_features is None:
            spatial_features = self.grid_query_features[None, :, :2].expand(len(times), -1, -1)
        spatial_xy = (spatial_features + 1) / 2
        spatial = self.query_embed(spatial_xy)
        for layer in self.decoder:
            spatial = layer(spatial, tokens, padding)
        latent = self.compress(spatial)
        temporal = self.time_embed(self.temporal_input(times))
        query = self.time_query(temporal)
        context, _ = self.time_attention(self.time_norm(query), tokens, tokens,
                                         key_padding_mask=padding, need_weights=False)
        scale, shift = self.time_film(query + context).chunk(2, dim=-1)
        features = (1 + scale[:, :, None]) * latent[:, None] + shift[:, :, None] + temporal[:, :, None]
        for time_block, spatial_block in zip(self.temporal, self.spatial_time):
            features = time_block(features, times)
            features = spatial_block(features, spatial_xy)
        return self.output_to_fields(self._read_fields(features, spatial))
