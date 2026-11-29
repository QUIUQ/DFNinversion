import numpy as np
import lightning as L
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_LOSSES = {"temperature_C": "gridwise_mae", "pressure_MPa": "mse", "tracer_mgkg": "mse"}
SOFTPLUS_LOSSES = ("tracer_front", "tracer_mse")
WELL_MSE_LOSSES = ("tracer_mse", "field_mse")


def grid_coordinates(field_size):
    axis = (torch.arange(field_size).float() + 0.5) / field_size
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([x, y], -1).reshape(-1, 2)


def time_features(times):
    frequencies = times.new_tensor([1, 2, 4, 8]) * np.pi
    phase = times.unsqueeze(-1) * frequencies
    return torch.cat([times.unsqueeze(-1), phase.sin(), phase.cos()], -1)


def grid_features(field_size, wells):
    xy = grid_coordinates(field_size).to(wells.device)
    normalized_xy = 2 * xy - 1
    phase = normalized_xy.unsqueeze(-1) * xy.new_tensor([1, 2, 4, 8]) * np.pi
    well_distance = (xy.unsqueeze(1) - wells).norm(dim=-1)
    return torch.cat([normalized_xy, phase.sin().flatten(-2),
                      phase.cos().flatten(-2), well_distance], -1)


def point_segment_distance(points, endpoints):
    start = endpoints[:, :, 0]
    vector = endpoints[:, :, 1] - start
    displacement = points.unsqueeze(2) - start.unsqueeze(1)
    vectors = vector.unsqueeze(1)
    numerator = (displacement * vectors).sum(-1)
    denominator = vector.square().sum(-1).unsqueeze(1).clamp_min(1e-12)
    alpha = (numerator / denominator).clamp(0, 1)
    residual = displacement - alpha.unsqueeze(-1) * vectors
    return residual.norm(dim=-1)


def resolve_loss(target, loss_type="auto"):
    return DEFAULT_LOSSES[target] if loss_type == "auto" else loss_type


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def project_memory(self, memory):
        batch_size, token_count, width = memory.shape
        head_width = width // self.heads

        kv = self.kv(memory)
        kv = kv.reshape(batch_size, token_count, 2, self.heads, head_width)
        kv = kv.permute(2, 0, 3, 1, 4)
        keys, values = kv.unbind(0)
        return keys, values

    def forward(self, query, memory, key_valid, bias=None, projected=None):
        batch_size, query_count, width = query.shape
        head_width = width // self.heads

        queries = self.q(query)
        queries = queries.reshape(batch_size, query_count, self.heads, head_width)
        queries = queries.transpose(1, 2)

        if projected is None:
            keys, values = self.project_memory(memory)
        else:
            keys, values = projected
        token_count = keys.shape[-2]

        mask = query.new_zeros(batch_size, self.heads, query_count, token_count)
        if bias is not None:
            mask = mask + bias
        for case in range(batch_size):
            padded_fractures = ~key_valid[case]
            mask[case, :, :, padded_fractures] = float('-inf')

        dropout_probability = 0.
        if self.training:
            dropout_probability = self.dropout
        output = F.scaled_dot_product_attention(
            queries, keys, values, attn_mask=mask, dropout_p=dropout_probability,
        )
        output = output.transpose(1, 2)
        output = output.reshape(batch_size, query_count, width)
        output = self.out(output)
        return output


class EncoderBlock(nn.Module):
    def __init__(self, width, heads, dropout, connectivity_bias):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = Attention(width, heads, dropout)
        self.pair_bias = None
        if connectivity_bias:
            self.pair_bias = nn.Sequential(
                nn.Linear(5, width // 2),
                nn.SiLU(),
                nn.Linear(width // 2, heads),
            )
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, valid, relations):
        bias = None
        if self.pair_bias is not None:
            bias = self.pair_bias(relations)
            bias = bias.permute(0, 3, 1, 2)

        normalized = self.norm(h)
        attention_update = self.attention(normalized, normalized, valid, bias)
        attention_update = self.drop(attention_update)
        h = h + attention_update

        feature_update = self.ff(h)
        feature_update = self.drop(feature_update)
        h = h + feature_update
        return h


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = Attention(width, heads, dropout)
        self.spatial_bias = nn.Sequential(nn.Linear(6, width // 2), nn.SiLU(), nn.Linear(width // 2, heads))
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def prepare_memory(self, memory):
        normalized_memory = self.memory_norm(memory)
        keys, values = self.attention.project_memory(normalized_memory)
        return keys, values

    def prepare_bias(self, relations):
        bias = self.spatial_bias(relations)
        return bias.permute(0, 3, 1, 2)

    def forward(self, query, projected, valid, bias):
        normalized_query = self.query_norm(query)
        attention_update = self.attention(
            normalized_query, None, valid, bias=bias, projected=projected,
        )
        attention_update = self.drop(attention_update)
        query = query + attention_update

        feature_update = self.ff(query)
        feature_update = self.drop(feature_update)
        query = query + feature_update
        return query


class SpatialRefiner(nn.Module):
    def __init__(self, width):
        super().__init__()
        channels = min(width, 32)
        self.project = nn.Conv2d(width, channels, 1)
        self.fine = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(channels, channels, 3, padding=1))
        self.coarse = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(channels, channels, 3, padding=1))
        self.output = nn.Sequential(nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1),
                                    nn.GELU(), nn.Conv2d(channels, 1, 1))
        nn.init.normal_(self.output[-1].weight, std=1e-3)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, features):
        h = self.project(features)
        fine_correction = self.fine(h)
        fine = h + fine_correction

        downsampled = F.avg_pool2d(fine, 2)
        coarse = self.coarse(downsampled)
        upsampled = F.interpolate(
            coarse, size=h.shape[-2:], mode='bilinear', align_corners=False,
        )
        combined = fine + upsampled
        correction = self.output(combined)
        return correction


class FROST(L.LightningModule):
    def __init__(self, target_mean=0., target_std=1., field_size=64, width=64,
                 heads=4, layers=4, decoder_layers=4, dropout=0.1,
                 connectivity_bias=True,
                 learning_rate=2e-4, weight_decay=1e-3,
                 gradient_loss_weight=0.1, injector_xy=(2/256, 2/256),
                 producer_xy=(254/256, 254/256), data_config=None, decoder_type='spatial',
                 target="temperature_C", loss_type="auto", temporal_loss_weight=0.,
                 tracer_scale=0.01, tracer_active_threshold=0.01, tracer_log_weight=0.25,
                 well_loss_weight=0., well_loss_cells=()):
        super().__init__()
        loss_type = resolve_loss(target, loss_type)
        self.save_hyperparameters()
        saved_days = (data_config or {}).get('times_days', [])
        self.register_buffer('saved_times_days', torch.tensor(saved_days, dtype=torch.float32), persistent=False)
        cells = torch.as_tensor(well_loss_cells, dtype=torch.long).reshape(-1, 2)
        self.register_buffer('well_loss_cells', cells, persistent=False)
        self.register_buffer('target_mean', torch.tensor(float(target_mean)))
        self.register_buffer('target_std', torch.tensor(float(target_std)))
        self.register_buffer('wells', torch.tensor([injector_xy, producer_xy], dtype=torch.float32))
        axis = (torch.arange(field_size).float() + .5) / field_size
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        self.register_buffer('grid_xy', torch.stack([x, y], -1).reshape(-1, 2))
        fixed_query = grid_features(field_size, self.wells)
        self.register_buffer('grid_query_features', fixed_query, persistent=False)
        self.embed = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.encoder = nn.ModuleList()
        for layer_index in range(layers):
            layer = EncoderBlock(width, heads, dropout, connectivity_bias)
            self.encoder.append(layer)
        self.memory_norm = nn.LayerNorm(width)
        self.query_embed = nn.Sequential(nn.Linear(29, width), nn.GELU(), nn.Linear(width, width))
        self.decoder = nn.ModuleList()
        for layer_index in range(decoder_layers):
            layer = DecoderBlock(width, heads, dropout)
            self.decoder.append(layer)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        if decoder_type == 'spatial':
            self.spatial_refiner = SpatialRefiner(width)

    def prepare_geometry(self, geometry):
        if 'matrix_features' not in geometry:
            raise ValueError('Prepare token_features, pair_features and matrix_features before model inference')
        return geometry

    def encode_geometry(self, geometry):
        geometry = self.prepare_geometry(geometry)
        valid = geometry['valid']
        h = self.embed(geometry['token_features'].float())
        relations = None
        if self.hparams.connectivity_bias:
            relations = geometry['pair_features'].float()
        for layer in self.encoder:
            h = layer(h, valid, relations)
        return self.memory_norm(h)

    def _decode_time(self, projected_memory, spatial_biases, spatial_features, valid, time_feature):
        batch_size, point_count, _ = spatial_features.shape
        temporal = time_feature.unsqueeze(1).expand(-1, point_count, -1)
        query_features = torch.cat([spatial_features, temporal], -1)
        query = self.query_embed(query_features)
        for layer_index in range(len(self.decoder)):
            layer = self.decoder[layer_index]
            keys, values = projected_memory[layer_index]
            bias = spatial_biases[layer_index]
            query = layer(query, (keys, values), valid, bias)

        size = self.hparams.field_size
        base = self.readout(query).reshape(batch_size, 1, size, size)
        if self.hparams.decoder_type == 'pointwise':
            return base
        grid = query.reshape(batch_size, size, size, self.hparams.width)
        grid = grid.permute(0, 3, 1, 2).contiguous()
        correction = self.spatial_refiner(grid)
        return base + correction

    def predict_times(self, memory, geometry, times):
        batch_size, total_times = times.shape
        geometry = self.prepare_geometry(geometry)
        spatial_features = geometry.get('query_features')
        if spatial_features is None:
            spatial_features = self.grid_query_features.unsqueeze(0).expand(batch_size, -1, -1)

        temporal_features = None
        if 'feature_times' in geometry:
            saved_times = geometry['feature_times'].reshape(batch_size, -1)
            if torch.equal(saved_times, times):
                temporal_features = geometry['time_features'].reshape(batch_size, total_times, 9)
        if temporal_features is None:
            temporal_features = time_features(times)

        projected_memory = []
        spatial_biases = []
        relations = geometry['matrix_features'].float()
        for layer in self.decoder:
            keys, values = layer.prepare_memory(memory)
            projected_memory.append((keys, values))
            spatial_biases.append(layer.prepare_bias(relations))

        outputs = []
        for t in range(total_times):
            output = self._decode_time(projected_memory, spatial_biases,
                                       spatial_features, geometry['valid'], temporal_features[:, t])
            outputs.append(output)
        output = torch.stack(outputs, dim=1)
        if self.hparams.loss_type in SOFTPLUS_LOSSES:
            concentration = self.target_std * F.softplus(output.float())
            output = (concentration - self.target_mean) / self.target_std
        return output

    def forward(self, geometry, time):
        single = time.ndim == 1
        if single:
            times = time.unsqueeze(1)
        else:
            times = time

        memory = self.encode_geometry(geometry)
        output = self.predict_times(memory, geometry, times)
        if single:
            output = output[:, 0]
        return output

    def denormalize(self, value):
        return value.float() * self.target_std + self.target_mean

    @staticmethod
    def gradient_loss(prediction, target):
        prediction_dx = prediction[..., 1:] - prediction[..., :-1]
        target_dx = target[..., 1:] - target[..., :-1]
        prediction_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
        target_dy = target[..., 1:, :] - target[..., :-1, :]
        loss_x = F.l1_loss(prediction_dx, target_dx)
        loss_y = F.l1_loss(prediction_dy, target_dy)
        return loss_x + loss_y

    @staticmethod
    def temporal_gradient_loss(prediction, target, days, window_ids=None, time_indices=None):
        if prediction.ndim != 5 or prediction.shape[1] < 2:
            return prediction.sum() * 0.
        prediction, target = prediction.float(), target.float()
        dt = days[:, 1:] - days[:, :-1]
        valid = dt > 0
        if time_indices is not None:
            valid = valid & (time_indices[:, 1:] == time_indices[:, :-1] + 1)
        if window_ids is not None:
            valid = valid & (window_ids[:, 1:] == window_ids[:, :-1])

        safe_dt = torch.where(valid, dt, torch.ones_like(dt))
        safe_dt = safe_dt[:, :, None, None, None]
        predicted_rate = (prediction[:, 1:] - prediction[:, :-1]) / safe_dt
        true_rate = (target[:, 1:] - target[:, :-1]) / safe_dt
        pair_error = (predicted_rate - true_rate).abs().mean(dim=(2, 3, 4))
        return (pair_error * valid).sum() / valid.sum().clamp_min(1)

    @staticmethod
    def region_error(error, active):
        axes = (-3, -2, -1)
        active_count = active.sum(axes)
        background_count = (~active).sum(axes)
        active_error = (error * active).sum(axes) / active_count.clamp_min(1)
        background_error = (error * ~active).sum(axes) / background_count.clamp_min(1)
        regions = (active_count > 0).float() + (background_count > 0).float()
        return (active_error + background_error) / regions.clamp_min(1)

    def tracer_losses(self, prediction, target, window_ids, time_indices):
        concentration = self.denormalize(prediction).clamp_min(0)
        truth = self.denormalize(target).clamp_min(0)
        log_prediction = torch.log1p(concentration / self.hparams.tracer_scale)
        log_truth = torch.log1p(truth / self.hparams.tracer_scale)
        active = truth >= self.hparams.tracer_active_threshold
        region = self.region_error((log_prediction - log_truth).abs(), active).mean()

        temporal = prediction.sum() * 0.
        if prediction.ndim == 5 and prediction.shape[1] > 1 and self.hparams.temporal_loss_weight > 0:
            valid = time_indices[:, 1:] == time_indices[:, :-1] + 1
            if window_ids is not None:
                valid = valid & (window_ids[:, 1:] == window_ids[:, :-1])
            predicted_change = log_prediction[:, 1:] - log_prediction[:, :-1]
            true_change = log_truth[:, 1:] - log_truth[:, :-1]
            pair_active = active[:, 1:] | active[:, :-1]
            pair_error = self.region_error((predicted_change - true_change).abs(), pair_active)
            temporal = (pair_error * valid).sum() / valid.sum().clamp_min(1)
        return region, temporal

    def gridwise_mae(self, prediction, target):
        physical = self.denormalize(target)
        prediction_physical = self.denormalize(prediction)
        snapshots = physical.reshape(-1, *physical.shape[-3:])
        mean_target = snapshots.mean(0)
        denominator = mean_target.abs().clamp_min(1.)
        absolute_error = (prediction_physical - physical).abs()
        relative_error = absolute_error / denominator
        return relative_error.mean()

    def loss_metrics(self, prediction, target, days=None, window_ids=None, time_indices=None):
        prediction, target = prediction.float(), target.float()

        error = self.denormalize(prediction) - self.denormalize(target)

        mse = F.mse_loss(prediction, target)
        if self.hparams.loss_type in ("mse", "tracer_front", "tracer_mse", "field_mse"):
            loss = mse
        else:
            loss = self.gridwise_mae(prediction, target)
        gradient = self.gradient_loss(prediction, target)
        temporal = prediction.new_zeros(())
        region = prediction.new_zeros(())
        if self.hparams.loss_type == "tracer_front":
            region, temporal = self.tracer_losses(prediction, target, window_ids, time_indices)
            loss = loss + self.hparams.tracer_log_weight * region
        elif self.hparams.temporal_loss_weight > 0:
            temporal = self.temporal_gradient_loss(prediction, target, days, window_ids, time_indices)
        well_loss = prediction.new_zeros(())
        if ((self.hparams.target == "tracer_mgkg" or self.hparams.loss_type == "field_mse")
                and self.hparams.well_loss_weight > 0):
            cols, rows = self.well_loss_cells.unbind(-1)
            well_error = prediction[..., rows, cols] - target[..., rows, cols]
            well_loss = (well_error.square() if self.hparams.loss_type in WELL_MSE_LOSSES
                         else well_error.abs()).mean()
        total = loss + self.hparams.gradient_loss_weight * gradient
        total = total + self.hparams.temporal_loss_weight * temporal
        total = total + self.hparams.well_loss_weight * well_loss
        metrics = dict(loss=total, data_loss=loss, gradient_loss=gradient,
                       temporal_gradient_loss=temporal, mse=mse,
                       mae_physical=error.abs().mean(), mse_physical=error.square().mean())
        if self.hparams.loss_type == "tracer_front":
            metrics.update(region_log_loss=region,
                           weighted_region_loss=self.hparams.tracer_log_weight * region)
        if self.hparams.target == "tracer_mgkg" or self.hparams.loss_type == "field_mse":
            metrics.update(well_loss=well_loss, weighted_well_loss=self.hparams.well_loss_weight * well_loss)
        metrics["weighted_temporal_loss"] = self.hparams.temporal_loss_weight * temporal
        metrics[self.hparams.loss_type] = loss
        return metrics

    def _step(self, batch, stage):
        geometry, time, target = batch
        prediction = self(geometry, time)
        days = None
        if self.hparams.temporal_loss_weight > 0:
            days = self.saved_times_days[geometry['time_indices']]
        metrics = self.loss_metrics(prediction, target, days,
                                    geometry.get('window_ids'), geometry.get('time_indices'))
        for name, value in metrics.items():
            self.log(f'{stage}_{name}', value, on_step=False, on_epoch=True,
                     batch_size=time.numel(), sync_dist=True, prog_bar=name in ('loss', 'mae_physical'))
        return metrics['loss']

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)


def unweighted_metrics(prediction, truth, days, window_ids=None, time_indices=None, cells=(), tracer=True):
    error = prediction - truth
    scores = dict(mae=error.abs().mean(), mse=error.square().mean(), bias=error.mean())
    dx = error[..., 1:] - error[..., :-1]
    dy = error[..., 1:, :] - error[..., :-1, :]
    scores['spatial_difference_mae'] = .5 * (dx.abs().mean() + dy.abs().mean())
    if tracer:
        log_error = torch.log1p(prediction.clamp_min(0) / .01) - torch.log1p(truth.clamp_min(0) / .01)
        scores['log_mae_scale001'] = log_error.abs().mean()
    if prediction.ndim == 5 and prediction.shape[1] > 1 and days is not None:
        dt = days[:, 1:] - days[:, :-1]
        valid = dt > 0
        if time_indices is not None:
            valid = valid & (time_indices[:, 1:] == time_indices[:, :-1] + 1)
        if window_ids is not None:
            valid = valid & (window_ids[:, 1:] == window_ids[:, :-1])
        safe_dt = torch.where(valid, dt, torch.ones_like(dt))
        change = error[:, 1:] - error[:, :-1]
        rate_error = change / safe_dt[:, :, None, None, None]
        pair_rate = rate_error.abs().mean((2, 3, 4))
        scores['temporal_rate_mae_per_day'] = (pair_rate * valid).sum() / valid.sum().clamp_min(1)
        if tracer:
            log_change = (log_error[:, 1:] - log_error[:, :-1]).abs().mean((2, 3, 4))
            scores['log_increment_mae_scale001'] = (log_change * valid).sum() / valid.sum().clamp_min(1)
    for i, (col, row) in enumerate(cells):
        local = error[..., row, col]
        scores[f'well_{i}_mae'] = local.abs().mean()
        scores[f'well_{i}_mse'] = local.square().mean()
    return scores


class ExchangeBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fracture_norm = nn.LayerNorm(width)
        self.matrix_norm = nn.LayerNorm(width)
        self.to_matrix = nn.Sequential(nn.Linear(2 * width + 6, width), nn.GELU(),
                                       nn.Linear(width, width))
        self.to_fracture = nn.Sequential(nn.Linear(2 * width + 6, width), nn.GELU(),
                                         nn.Linear(width, width))
        self.local = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(width, width, 3, padding=1))

    def forward(self, fractures, matrix, edges, edge_features, cell_degree, fracture_degree, size):
        batch, cells, fracture_ids = edges
        f = self.fracture_norm(fractures)
        m = self.matrix_norm(matrix)
        inputs = torch.cat([f[batch, fracture_ids], m[batch, cells], edge_features], dim=-1)
        messages = self.to_matrix(inputs)
        total = torch.zeros_like(matrix)
        total.index_put_((batch, cells), messages, accumulate=True)
        matrix = matrix + total / cell_degree

        batch_size, point_count, width = matrix.shape
        grid = self.matrix_norm(matrix).reshape(batch_size, size, size, width)
        grid = grid.permute(0, 3, 1, 2).contiguous()
        local = self.local(grid).permute(0, 2, 3, 1).reshape(batch_size, point_count, width)
        matrix = matrix + local

        m = self.matrix_norm(matrix)
        inputs = torch.cat([m[batch, cells], f[batch, fracture_ids], edge_features], dim=-1)
        messages = self.to_fracture(inputs)
        total = torch.zeros_like(fractures)
        total.index_put_((batch, fracture_ids), messages, accumulate=True)
        fractures = fractures + total / fracture_degree
        return fractures, matrix


class ExchangeResolutionRefiner(nn.Module):
    def __init__(self, width):
        super().__init__()
        channels = min(width, 32)
        self.layers = nn.Sequential(nn.Conv2d(width, channels, 1), nn.GELU(),
                                     nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(channels, 1, 1))

    def forward(self, features):
        return self.layers(features)


class FROSTExchange(FROST):
    model_name = "FROST Exchange"

    def __init__(self, exchange_rounds=4, exchange_width=32, **kwargs):
        target = kwargs.get("target", "temperature_C")
        loss_type = kwargs.get("loss_type", "auto")
        if target == "tracer_mgkg" and loss_type == "auto":
            loss_type = "tracer_front"
        kwargs["loss_type"] = resolve_loss(target, loss_type)
        super().__init__(**kwargs)
        self.save_hyperparameters({"exchange_rounds": exchange_rounds, "exchange_width": exchange_width})
        width = self.hparams.width
        self.fracture_in = nn.Linear(width, exchange_width)
        self.matrix_in = nn.Sequential(nn.Linear(20, exchange_width), nn.GELU(),
                                        nn.Linear(exchange_width, exchange_width))
        self.exchange = nn.ModuleList()
        for _ in range(exchange_rounds):
            self.exchange.append(ExchangeBlock(exchange_width))
        self.fracture_out = nn.Sequential(nn.LayerNorm(exchange_width), nn.Linear(exchange_width, width))
        self.matrix_out = nn.Sequential(nn.LayerNorm(exchange_width), nn.Linear(exchange_width, width))
        if self.hparams.decoder_type == "spatial":
            self.spatial_refiner = ExchangeResolutionRefiner(width)

    def loss_metrics(self, prediction, target, days=None, window_ids=None, time_indices=None):
        metrics = super().loss_metrics(prediction, target, days, window_ids, time_indices)
        if days is None and time_indices is not None:
            days = self.saved_times_days[time_indices]
        with torch.no_grad():
            scores = unweighted_metrics(self.denormalize(prediction.float()), self.denormalize(target.float()),
                                        days, window_ids, time_indices, self.hparams.well_loss_cells,
                                        tracer=self.hparams.target == "tracer_mgkg")
        metrics.update({f'diag_{name}': value for name, value in scores.items()})
        return metrics

    def encode_geometry(self, geometry):
        geometry = self.prepare_geometry(geometry)
        memory = super().encode_geometry(geometry)
        batch_size = memory.shape[0]
        size = self.hparams.field_size
        spatial_features = geometry.get("query_features")
        if spatial_features is None:
            spatial_features = self.grid_query_features.unsqueeze(0).expand(batch_size, -1, -1)
        fractures = self.fracture_in(memory)
        matrix = self.matrix_in(spatial_features)

        relations = geometry["matrix_features"].float()
        connected = (relations[..., 3] > 0) & geometry["valid"].unsqueeze(1)
        edges = torch.where(connected)
        edge_features = relations[edges]
        cell_degree = connected.sum(2).clamp_min(1).unsqueeze(-1)
        fracture_degree = connected.sum(1).clamp_min(1).unsqueeze(-1)
        for block in self.exchange:
            fractures, matrix = block(fractures, matrix, edges, edge_features,
                                       cell_degree, fracture_degree, size)
        updated_memory = memory + self.fracture_out(fractures)
        updated_memory = updated_memory.masked_fill(~geometry["valid"].unsqueeze(-1), 0.)
        return updated_memory, self.matrix_out(matrix)

    def predict_times(self, memory, geometry, times):
        memory, matrix_context = memory
        batch_size, time_count = times.shape
        size, width = self.hparams.field_size, self.hparams.width
        geometry = self.prepare_geometry(geometry)
        spatial_features = geometry.get("query_features")
        if spatial_features is None:
            spatial_features = self.grid_query_features.unsqueeze(0).expand(batch_size, -1, -1)
        temporal_features = time_features(times)
        projected, biases = [], []
        for layer in self.decoder:
            projected.append(layer.prepare_memory(memory))
            biases.append(layer.prepare_bias(geometry["matrix_features"].float()))
        features = []
        for t in range(time_count):
            temporal = temporal_features[:, t].unsqueeze(1).expand(-1, size * size, -1)
            query = self.query_embed(torch.cat([spatial_features, temporal], dim=-1))
            query = query + matrix_context
            for i in range(len(self.decoder)):
                query = self.decoder[i](query, projected[i], geometry["valid"], biases[i])
            features.append(query)
        features = torch.stack(features, dim=1)
        output = self.readout(features).reshape(batch_size * time_count, 1, size, size)
        if self.hparams.decoder_type == "spatial":
            grid = features.reshape(batch_size * time_count, size, size, width)
            grid = grid.permute(0, 3, 1, 2).contiguous()
            output = output + self.spatial_refiner(grid)
        output = output.reshape(batch_size, time_count, 1, size, size)
        if self.hparams.loss_type in SOFTPLUS_LOSSES:
            concentration = self.target_std * F.softplus(output.float())
            output = (concentration - self.target_mean) / self.target_std
        return output


class TemporalBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, features, times):
        batch_size, time_count, point_count, width = features.shape
        h = features.permute(0, 2, 1, 3)
        qkv = self.qkv(self.norm(h))
        qkv = qkv.reshape(batch_size, point_count, time_count, 3, self.heads, width // self.heads)
        qkv = qkv.permute(3, 0, 1, 4, 2, 5)
        queries, keys, values = qkv.unbind(0)

        query_days = times.unsqueeze(2)
        key_days = times.unsqueeze(1)
        allowed = key_days <= query_days
        dropout = self.dropout if self.training else 0.
        updates = []
        for case in range(batch_size):
            update = F.scaled_dot_product_attention(
                queries[case], keys[case], values[case],
                attn_mask=allowed[case], dropout_p=dropout,
            )
            update = update.transpose(1, 2).reshape(point_count, time_count, width)
            updates.append(update)
        update = self.out(torch.stack(updates))
        h = h + self.drop(update)
        h = h + self.drop(self.ff(h))
        return h.permute(0, 2, 1, 3)


class FullResolutionRefiner(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, 1, 1),
        )

    def forward(self, features, geometry_skip):
        return self.fine(torch.cat([features, geometry_skip], dim=1))


class FROSTSequence(FROSTExchange):
    model_name = "FROST Sequence Exchange"
    output_mode = "direct"

    def __init__(self, target_mean=0., target_std=1., field_size=64, width=128,
                 heads=8, layers=4, decoder_layers=4, dropout=0.1,
                 connectivity_bias=True, learning_rate=2e-4, weight_decay=1e-3,
                 gradient_loss_weight=0.25, injector_xy=(2/256, 2/256),
                 producer_xy=(254/256, 254/256), data_config=None, decoder_type="spatial",
                 target="tracer_mgkg", loss_type="auto", temporal_loss_weight=0.25,
                 tracer_scale=0.01, tracer_active_threshold=0.01, tracer_log_weight=0.25,
                 well_loss_weight=0., well_loss_cells=(), temporal_layers=2, temporal_width=32, temporal_heads=4,
                 exchange_rounds=4, exchange_width=32):
        if target == "tracer_mgkg" and loss_type == "auto":
            loss_type = "tracer_front"
        loss_type = resolve_loss(target, loss_type)
        super().__init__(
            exchange_rounds=exchange_rounds, exchange_width=exchange_width,
            target_mean=target_mean, target_std=target_std, field_size=field_size, width=width,
            heads=heads, layers=layers, decoder_layers=decoder_layers, dropout=dropout,
            connectivity_bias=connectivity_bias, learning_rate=learning_rate, weight_decay=weight_decay,
            gradient_loss_weight=gradient_loss_weight, injector_xy=injector_xy, producer_xy=producer_xy,
            data_config=data_config, decoder_type=decoder_type, target=target, loss_type=loss_type,
            temporal_loss_weight=temporal_loss_weight, tracer_scale=tracer_scale,
            tracer_active_threshold=tracer_active_threshold, tracer_log_weight=tracer_log_weight,
            well_loss_weight=well_loss_weight, well_loss_cells=well_loss_cells,
        )
        self.save_hyperparameters({"temporal_layers": temporal_layers,
                                   "temporal_width": temporal_width, "temporal_heads": temporal_heads})
        self.query_embed = nn.Sequential(nn.Linear(20, width), nn.GELU(), nn.Linear(width, width))
        self.compress = nn.Linear(width, temporal_width)
        self.time_embed = nn.Sequential(nn.Linear(9, temporal_width), nn.GELU(),
                                        nn.Linear(temporal_width, temporal_width))
        self.readout = nn.Sequential(nn.LayerNorm(temporal_width), nn.Linear(temporal_width, temporal_width),
                                     nn.GELU(), nn.Linear(temporal_width, 1))
        if decoder_type == "spatial":
            self.skip_project = nn.Linear(width, temporal_width)
            self.spatial_refiner = FullResolutionRefiner(temporal_width)
        self.temporal = nn.ModuleList()
        for _ in range(temporal_layers):
            self.temporal.append(TemporalBlock(temporal_width, temporal_heads, dropout))

    def _decode_geometry(self, memory, geometry, spatial_features):
        fracture_memory, matrix_context = memory
        query = self.query_embed(spatial_features) + matrix_context
        valid = geometry["valid"]
        relations = geometry["matrix_features"].float()
        for layer in self.decoder:
            keys, values = layer.prepare_memory(fracture_memory)
            bias = layer.prepare_bias(relations)
            query = layer(query, (keys, values), valid, bias)
        return query

    def predict_times(self, memory, geometry, times):
        batch_size, time_count = times.shape
        geometry = self.prepare_geometry(geometry)
        spatial_features = geometry.get("query_features")
        if spatial_features is None:
            spatial_features = self.grid_query_features.unsqueeze(0).expand(batch_size, -1, -1)

        temporal_features = None
        if "feature_times" in geometry:
            if torch.equal(geometry["feature_times"], times):
                temporal_features = geometry["time_features"]
        if temporal_features is None:
            temporal_features = time_features(times)

        spatial = self._decode_geometry(memory, geometry, spatial_features)
        latent = self.compress(spatial)
        temporal = self.time_embed(temporal_features)
        features = latent.unsqueeze(1) + temporal.unsqueeze(2)
        for layer in self.temporal:
            features = layer(features, times)

        output = self._read_fields(features, spatial)
        return self.output_to_fields(output)

    def _read_fields(self, features, spatial):
        batch_size, time_count, point_count, channels = features.shape
        size = self.hparams.field_size
        output = self.readout(features).reshape(batch_size * time_count, 1, size, size)
        if self.hparams.decoder_type == "spatial":
            grid = features.reshape(batch_size * time_count, size, size, channels)
            grid = grid.permute(0, 3, 1, 2).contiguous()
            geometry_skip = self.skip_project(spatial)
            geometry_skip = geometry_skip.reshape(batch_size, size, size, channels)
            geometry_skip = geometry_skip.permute(0, 3, 1, 2)
            geometry_skip = geometry_skip.unsqueeze(1).expand(-1, time_count, -1, -1, -1)
            geometry_skip = geometry_skip.reshape(batch_size * time_count, channels, size, size)
            output = output + self.spatial_refiner(grid, geometry_skip)
        return output.reshape(batch_size, time_count, 1, size, size)

    def output_to_fields(self, output):
        if self.hparams.loss_type in SOFTPLUS_LOSSES:
            concentration = self.target_std * F.softplus(output.float())
            output = (concentration - self.target_mean) / self.target_std
        return output


class FusionBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens, padding):
        h = self.norm(tokens)
        update, _ = self.attention(h, h, h, key_padding_mask=padding, need_weights=False)
        tokens = tokens + self.drop(update)
        return tokens + self.drop(self.ff(tokens))


class SequenceFusion(FROSTSequence):
    model_name = "FROST Sequence Token Fusion"

    def __init__(self, fusion_layers=2, patch_size=4, **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters(dict(fusion_layers=fusion_layers, patch_size=patch_size))
        width, channels = self.hparams.width, self.hparams.temporal_width
        if self.hparams.field_size % patch_size:
            raise ValueError("field_size must be divisible by patch_size")
        self.patch_embed = nn.Conv2d(width, width, patch_size, stride=patch_size)
        self.patch_position = nn.Linear(20, width)
        self.modality = nn.Parameter(torch.randn(2, width) * .02)
        self.fusion = nn.ModuleList([FusionBlock(width, self.hparams.heads, self.hparams.dropout)
                                    for _ in range(fusion_layers)])
        self.fusion_norm = nn.LayerNorm(width)
        self.patch_restore = nn.ConvTranspose2d(width, width, patch_size, stride=patch_size)
        self.time_query = nn.Linear(channels, width)
        self.time_norm = nn.LayerNorm(width)
        self.time_attention = nn.MultiheadAttention(width, self.hparams.heads,
                                                    dropout=self.hparams.dropout, batch_first=True)
        self.time_film = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * channels))

    def encode_geometry(self, geometry):
        geometry = self.prepare_geometry(geometry)
        fractures, matrix = super().encode_geometry(geometry)
        batch, _, width = matrix.shape
        size, patch = self.hparams.field_size, self.hparams.patch_size
        grid = matrix.transpose(1, 2).reshape(batch, width, size, size)
        patches = self.patch_embed(grid).flatten(2).transpose(1, 2)
        spatial = geometry.get("query_features")
        if spatial is None:
            spatial = self.grid_query_features.unsqueeze(0).expand(batch, -1, -1)
        positions = spatial.transpose(1, 2).reshape(batch, 20, size, size)
        positions = F.avg_pool2d(positions, patch).flatten(2).transpose(1, 2)
        patches = patches + self.patch_position(positions) + self.modality[0]
        tokens = torch.cat([patches, fractures + self.modality[1]], dim=1)
        padding = F.pad(~geometry["valid"], (patches.shape[1], 0), value=False)
        for block in self.fusion:
            tokens = block(tokens, padding)
        tokens = self.fusion_norm(tokens).masked_fill(padding[..., None], 0.)
        patch_tokens, fracture_tokens = tokens[:, :patches.shape[1]], tokens[:, patches.shape[1]:]
        restored = self.patch_restore(patch_tokens.transpose(1, 2).reshape(batch, width, size // patch, size // patch))
        matrix = matrix + restored.flatten(2).transpose(1, 2)
        fractures = (fractures + fracture_tokens).masked_fill(~geometry["valid"][..., None], 0.)
        return fractures, matrix, tokens, padding

    def predict_times(self, memory, geometry, times):
        fractures, matrix, tokens, padding = memory
        geometry = self.prepare_geometry(geometry)
        spatial_features = geometry.get("query_features")
        if spatial_features is None:
            spatial_features = self.grid_query_features.unsqueeze(0).expand(len(times), -1, -1)
        spatial = self._decode_geometry((fractures, matrix), geometry, spatial_features)
        latent = self.compress(spatial)
        temporal = self.time_embed(time_features(times))
        query = self.time_query(temporal)
        context, _ = self.time_attention(self.time_norm(query), tokens, tokens,
                                         key_padding_mask=padding, need_weights=False)
        scale, shift = self.time_film(query + context).chunk(2, dim=-1)
        features = (1 + scale[:, :, None]) * latent[:, None] + shift[:, :, None] + temporal[:, :, None]
        for block in self.temporal:
            features = block(features, times)
        return self.output_to_fields(self._read_fields(features, spatial))


class TimeConditionedSpatialBlock(nn.Module):
    def __init__(self, channels, heads, field_size, patch_size):
        super().__init__()
        self.field_size, self.patch_size = field_size, patch_size
        self.position = nn.Linear(20, channels)
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 4 * channels),
                                nn.GELU(), nn.Linear(4 * channels, channels))
        self.restore = nn.Linear(channels, channels)
        nn.init.zeros_(self.restore.weight)
        nn.init.zeros_(self.restore.bias)

    def forward(self, features, spatial_features):
        batch, steps, _, channels = features.shape
        size, patch = self.field_size, self.patch_size
        grid = features.reshape(batch * steps, size, size, channels).permute(0, 3, 1, 2)
        patches = F.avg_pool2d(grid, patch).flatten(2).transpose(1, 2)

        positions = spatial_features.transpose(1, 2).reshape(batch, spatial_features.shape[-1], size, size)
        positions = F.avg_pool2d(positions, patch).flatten(2).transpose(1, 2)
        positions = self.position(positions)[:, None].expand(-1, steps, -1, -1)
        tokens = patches + positions.reshape(batch * steps, -1, channels)
        query = self.norm(tokens)
        update, _ = self.attention(query, query, query, need_weights=False)
        tokens = tokens + update
        tokens = tokens + self.ff(tokens)
        update = self.restore(tokens).transpose(1, 2).reshape(batch * steps, channels, size // patch, size // patch)
        update = F.interpolate(update, size=(size, size), mode="bilinear", align_corners=False)
        update = update.permute(0, 2, 3, 1).reshape(batch, steps, size * size, channels)
        return features + update


class SequenceFusionSpaceTime(SequenceFusion):
    model_name = "Sequence Fusion Time-Conditioned Spatial Exchange"

    def __init__(self, spatial_time_layers=1, spatial_patch_size=4, **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters(dict(spatial_time_layers=spatial_time_layers,
                                      spatial_patch_size=spatial_patch_size))
        if spatial_time_layers < 0:
            raise ValueError("spatial_time_layers must be nonnegative")
        if spatial_patch_size < 1 or self.hparams.field_size % spatial_patch_size:
            raise ValueError("spatial_patch_size must divide field_size")
        self.spatial_time = nn.ModuleList([
            TimeConditionedSpatialBlock(self.hparams.temporal_width, self.hparams.temporal_heads,
                                        self.hparams.field_size, spatial_patch_size)
            for _ in range(spatial_time_layers)
        ])

    def temporal_input(self, times):
        return time_features(times)

    def predict_times(self, memory, geometry, times):
        fractures, matrix, tokens, padding = memory
        geometry = self.prepare_geometry(geometry)
        spatial_features = geometry.get("query_features")
        if spatial_features is None:
            spatial_features = self.grid_query_features.unsqueeze(0).expand(len(times), -1, -1)
        spatial = self._decode_geometry((fractures, matrix), geometry, spatial_features)
        latent = self.compress(spatial)
        temporal = self.time_embed(self.temporal_input(times))
        query = self.time_query(temporal)
        context, _ = self.time_attention(self.time_norm(query), tokens, tokens,
                                         key_padding_mask=padding, need_weights=False)
        scale, shift = self.time_film(query + context).chunk(2, dim=-1)
        features = (1 + scale[:, :, None]) * latent[:, None] + shift[:, :, None] + temporal[:, :, None]

        if self.temporal:
            features = self.temporal[0](features, times)
        for block in self.spatial_time:
            features = block(features, spatial_features)
        for block in self.temporal[1:]:
            features = block(features, times)
        return self.output_to_fields(self._read_fields(features, spatial))


class GeometryRound(nn.Module):
    def __init__(self, width, local_width, heads, dropout, patch, global_layers):
        super().__init__()
        self.fracture_in = nn.Linear(width, local_width)
        self.matrix_in = nn.Linear(width, local_width)
        self.local = ExchangeBlock(local_width)
        self.fracture_out = nn.Sequential(nn.LayerNorm(local_width), nn.Linear(local_width, width))
        self.matrix_out = nn.Sequential(nn.LayerNorm(local_width), nn.Linear(local_width, width))
        self.patch_embed = nn.Conv2d(width, width, patch, stride=patch)
        self.patch_position = nn.Linear(20, width)
        self.modality = nn.Parameter(torch.randn(2,width)*.02)
        self.global_blocks = nn.ModuleList([FusionBlock(width,heads,dropout) for _ in range(global_layers)])
        self.norm = nn.LayerNorm(width)
        self.restore = nn.ConvTranspose2d(width,width,patch,stride=patch)
        self.global_fracture_out = nn.Linear(width,width)

    def forward(self, fractures, matrix, valid, positions, edges, edge_features, cell_degree, fracture_degree, size):
        local_f,local_m=self.local(self.fracture_in(fractures),self.matrix_in(matrix),
                                  edges,edge_features,cell_degree,fracture_degree,size)
        batch,_,width=matrix.shape
        grid=matrix.transpose(1,2).reshape(batch,width,size,size)
        patches=self.patch_embed(grid)
        rows,cols=patches.shape[-2:]
        patches=patches.flatten(2).transpose(1,2)+self.patch_position(positions)+self.modality[0]
        tokens=torch.cat([patches,fractures+self.modality[1]],dim=1)
        padding=F.pad(~valid,(patches.shape[1],0),value=False)
        for block in self.global_blocks:
            tokens=block(tokens,padding)
        tokens=self.norm(tokens).masked_fill(padding[...,None],0.)
        global_m=self.restore(tokens[:,:rows*cols].transpose(1,2).reshape(batch,width,rows,cols))
        global_f=self.global_fracture_out(tokens[:,rows*cols:])
        matrix=matrix+self.matrix_out(local_m)+global_m.flatten(2).transpose(1,2)
        fractures=(fractures+self.fracture_out(local_f)+global_f).masked_fill(~valid[...,None],0.)
        return fractures,matrix


class SequenceGeometryRounds(SequenceFusionSpaceTime):
    model_name='Four Round Parallel Geometry SpaceTime'

    def __init__(self, fusion_layers=1, **kwargs):
        super().__init__(fusion_layers=fusion_layers,**kwargs)
        del self.exchange,self.fracture_in,self.matrix_in,self.fracture_out,self.matrix_out
        del self.fusion,self.patch_restore
        width=self.hparams.width
        self.matrix_embed=nn.Sequential(nn.Linear(20,width),nn.GELU(),nn.Linear(width,width))
        self.rounds=nn.ModuleList([GeometryRound(width,self.hparams.exchange_width,self.hparams.heads,
            self.hparams.dropout,self.hparams.patch_size,fusion_layers) for _ in range(self.hparams.exchange_rounds)])

    def encode_geometry(self, geometry):
        geometry=self.prepare_geometry(geometry)
        fractures=FROST.encode_geometry(self,geometry)
        batch,size,patch=len(fractures),self.hparams.field_size,self.hparams.patch_size
        positions=geometry.get('query_features')
        if positions is None:
            positions=self.grid_query_features[None].expand(batch,-1,-1)
        matrix=self.matrix_embed(positions)
        patch_positions=F.avg_pool2d(positions.transpose(1,2).reshape(batch,positions.shape[-1],size,size),patch).flatten(2).transpose(1,2)
        valid=geometry['valid']
        relations=geometry['matrix_features'].float()
        connected=(relations[...,3]>0)&valid[:,None]
        edges=torch.where(connected)
        edge_features=relations[edges]
        cell_degree=connected.sum(2).clamp_min(1).unsqueeze(-1)
        fracture_degree=connected.sum(1).clamp_min(1).unsqueeze(-1)
        for block in self.rounds:
            fractures,matrix=block(fractures,matrix,valid,patch_positions,edges,edge_features,
                                   cell_degree,fracture_degree,size)
        patches=self.patch_embed(matrix.transpose(1,2).reshape(batch,self.hparams.width,size,size)).flatten(2).transpose(1,2)
        patches=patches+self.patch_position(patch_positions)+self.modality[0]
        tokens=torch.cat([patches,fractures+self.modality[1]],dim=1)
        padding=F.pad(~valid,(patches.shape[1],0),value=False)
        tokens=self.fusion_norm(tokens).masked_fill(padding[...,None],0.)
        return fractures,matrix,tokens,padding


class SequenceRoundsTimeExchange(SequenceGeometryRounds):
    pass


class SequenceRoundsTimeXYT(SequenceRoundsTimeExchange):
    model_name = 'Four Round Time Connection Exchange with Raw XYT'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        width, channels = self.hparams.width, self.hparams.temporal_width
        self.grid_query_features = self.grid_query_features[:, :2].clone()
        self.matrix_embed[0] = nn.Linear(2, width)
        self.query_embed[0] = nn.Linear(2, width)
        self.patch_position = nn.Linear(2, width)
        for block in self.rounds:
            block.patch_position = nn.Linear(2, width)
        for block in self.spatial_time:
            block.position = nn.Linear(2, channels)
        self.time_embed[0] = nn.Linear(1, channels)

    def prepare_geometry(self, geometry):
        geometry = super().prepare_geometry(geometry)
        if 'query_features' in geometry:
            geometry = dict(geometry)
            geometry['query_features'] = geometry['query_features'][..., :2]
        return geometry

    def temporal_input(self, times):
        return times.unsqueeze(-1)


def pool_parents(chunks, parent_id, lengths, parent_count):
    batch, _, width = chunks.shape
    total = chunks.new_zeros(batch, parent_count, width)
    total.scatter_add_(1, parent_id[..., None].expand(-1, -1, width), chunks * lengths)
    weight = lengths.new_zeros(batch, parent_count, 1)
    weight.scatter_add_(1, parent_id[..., None], lengths)
    return total / weight.clamp_min(1e-8)


class SequenceChunkTimeXYT(SequenceRoundsTimeXYT):
    model_name = 'Time XYT with Chunk Local Exchange'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        width, local_width = self.hparams.width, self.hparams.exchange_width
        self.chunk_embed = nn.Sequential(nn.Linear(8, local_width), nn.GELU(),
                                         nn.Linear(local_width, local_width))
        self.chunk_to_parent = nn.Linear(local_width, width)
        self.matrix_property = nn.Linear(1, width, bias=False)

    def encode_geometry(self, geometry):
        geometry = self.prepare_geometry(geometry)
        valid = geometry['valid']
        parent_id = geometry['local_parent_id']
        lengths = geometry['local_chunk_length'][..., None]
        log_k = torch.log10(geometry['chunk_permeability'] / 1e-8)
        log_a = torch.log10(geometry['chunk_aperture'] / 0.002)
        chunk_input = torch.cat([geometry['local_chunk_features'],
                                 log_k[..., None], log_a[..., None]], dim=-1)
        chunks = self.chunk_embed(chunk_input).masked_fill(lengths == 0, 0.)

        summary = pool_parents(chunks, parent_id, lengths, valid.shape[1])
        fractures = self.embed(geometry['token_features'].float()) + self.chunk_to_parent(summary)
        relations = geometry['pair_features'].float() if self.hparams.connectivity_bias else None
        for layer in self.encoder:
            fractures = layer(fractures, valid, relations)
        fractures = self.memory_norm(fractures)

        batch, size, patch = len(fractures), self.hparams.field_size, self.hparams.patch_size
        positions = geometry.get('query_features')
        if positions is None:
            positions = self.grid_query_features[None].expand(batch, -1, -1)
        matrix = self.matrix_embed(positions)
        matrix = matrix + self.matrix_property(
            torch.log10(geometry['matrix_permeability'] / 5e-15)[..., None])
        patch_positions = F.avg_pool2d(
            positions.transpose(1, 2).reshape(batch, 2, size, size), patch
        ).flatten(2).transpose(1, 2)

        edges = tuple(geometry['local_mf_index'])
        edge_features = geometry['local_mf_features']
        edge_batch, cells, chunk_ids = edges
        cell_degree = matrix.new_zeros(batch, size * size, 1)
        chunk_degree = chunks.new_zeros(batch, chunks.shape[1], 1)
        ones = matrix.new_ones(len(cells), 1)
        cell_degree.index_put_((edge_batch, cells), ones, accumulate=True)
        chunk_degree.index_put_((edge_batch, chunk_ids), ones, accumulate=True)
        cell_degree = cell_degree.clamp_min(1)
        chunk_degree = chunk_degree.clamp_min(1)

        for block in self.rounds:
            parent_context = block.fracture_in(fractures).gather(
                1, parent_id[..., None].expand(-1, -1, chunks.shape[-1]))
            local_chunks, local_matrix = block.local(
                chunks + parent_context, block.matrix_in(matrix), edges, edge_features,
                cell_degree, chunk_degree, size)
            local_parents = pool_parents(local_chunks, parent_id, lengths, valid.shape[1])
            chunks = (local_chunks - parent_context).masked_fill(lengths == 0, 0.)

            grid = matrix.transpose(1, 2).reshape(batch, self.hparams.width, size, size)
            patches = block.patch_embed(grid)
            rows, cols = patches.shape[-2:]
            patches = (patches.flatten(2).transpose(1, 2)
                       + block.patch_position(patch_positions) + block.modality[0])
            tokens = torch.cat([patches, fractures + block.modality[1]], dim=1)
            padding = F.pad(~valid, (patches.shape[1], 0), value=False)
            for fusion in block.global_blocks:
                tokens = fusion(tokens, padding)
            tokens = block.norm(tokens).masked_fill(padding[..., None], 0.)
            global_matrix = block.restore(tokens[:, :rows * cols].transpose(1, 2).reshape(
                batch, self.hparams.width, rows, cols)).flatten(2).transpose(1, 2)
            global_fractures = block.global_fracture_out(tokens[:, rows * cols:])
            matrix = matrix + block.matrix_out(local_matrix) + global_matrix
            fractures = (fractures + block.fracture_out(local_parents) + global_fractures)
            fractures = fractures.masked_fill(~valid[..., None], 0.)

        patches = self.patch_embed(matrix.transpose(1, 2).reshape(
            batch, self.hparams.width, size, size)).flatten(2).transpose(1, 2)
        patches = patches + self.patch_position(patch_positions) + self.modality[0]
        tokens = torch.cat([patches, fractures + self.modality[1]], dim=1)
        padding = F.pad(~valid, (patches.shape[1], 0), value=False)
        tokens = self.fusion_norm(tokens).masked_fill(padding[..., None], 0.)
        return fractures, matrix, tokens, padding


def mlp(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width))


class GraphLayer(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.node_norm = nn.LayerNorm(width)
        self.edge_norm = nn.LayerNorm(width)
        self.edge_update = mlp(3 * width, width)
        self.node_update = mlp(2 * width, width)

    def forward(self, nodes, edges, edge_index, degree):
        source, target = edge_index
        h = self.node_norm(nodes)
        messages = torch.cat([h[source], h[target], self.edge_norm(edges)], dim=-1)
        edges = edges + self.edge_update(messages)
        incoming = torch.zeros_like(nodes)
        incoming.index_add_(0, target, edges)
        incoming = incoming / degree.clamp_min(1)
        inputs = torch.cat([h, incoming], dim=-1)
        return nodes + self.node_update(inputs), edges


class LocalStateUpdate(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.layers = nn.ModuleList([GraphLayer(width) for _ in range(layers)])

    def forward(self, matrix, chunks, edges, geometry, degree):
        batch, cells, width = matrix.shape
        nodes = torch.cat([matrix, chunks], dim=1).reshape(-1, width)
        for layer in self.layers:
            nodes, edges = layer(nodes, edges, geometry['local_edge_index'], degree)
        nodes = nodes.reshape(batch, -1, width)
        return nodes[:, :cells], nodes[:, cells:], edges


class SequenceDualChunkXYT(SequenceChunkTimeXYT):
    model_name = 'Chunk Time XYT with Local GNN'

    def __init__(self, local_gnn_layers=4, **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters(dict(local_gnn_layers=local_gnn_layers))
        local_width = self.hparams.exchange_width
        self.edge_embed = mlp(11, local_width)
        for block in self.rounds:
            block.local = LocalStateUpdate(local_width, local_gnn_layers)

    def encode_geometry(self, geometry):
        geometry = self.prepare_geometry(geometry)
        valid = geometry['valid']
        parent_id = geometry['local_parent_id']
        lengths = geometry['local_chunk_length'][..., None]
        log_k = torch.log10(geometry['chunk_permeability'] / 1e-8)
        log_a = torch.log10(geometry['chunk_aperture'] / 0.002)
        chunk_input = torch.cat([geometry['local_chunk_features'],
                                 log_k[..., None], log_a[..., None]], dim=-1)
        chunks = self.chunk_embed(chunk_input).masked_fill(lengths == 0, 0.)

        summary = pool_parents(chunks, parent_id, lengths, valid.shape[1])
        fractures = self.embed(geometry['token_features'].float()) + self.chunk_to_parent(summary)
        relations = geometry['pair_features'].float() if self.hparams.connectivity_bias else None
        for layer in self.encoder:
            fractures = layer(fractures, valid, relations)
        fractures = self.memory_norm(fractures)

        batch, size, patch = len(fractures), self.hparams.field_size, self.hparams.patch_size
        positions = geometry.get('query_features')
        if positions is None:
            positions = self.grid_query_features[None].expand(batch, -1, -1)
        matrix = self.matrix_embed(positions)
        matrix = matrix + self.matrix_property(
            torch.log10(geometry['matrix_permeability'] / 5e-15)[..., None])
        patch_positions = F.avg_pool2d(
            positions.transpose(1, 2).reshape(batch, 2, size, size), patch
        ).flatten(2).transpose(1, 2)

        cells = size * size
        node_count = batch * (cells + chunks.shape[1])
        edge_index = geometry['local_edge_index']
        degree = torch.bincount(edge_index[1], minlength=node_count).to(matrix.dtype)[:, None]
        node_log_k = torch.cat([
            torch.log10(geometry['matrix_permeability'] / 5e-15),
            torch.log10(geometry['chunk_permeability'] / 5e-15)
        ], dim=1).reshape(-1)
        edge_attr = geometry['local_edge_attr'].clone()
        edge_attr[:, 5] = node_log_k[edge_index[0]]
        edge_attr[:, 6] = node_log_k[edge_index[1]]
        edges = self.edge_embed(edge_attr)

        for block in self.rounds:
            parent_context = block.fracture_in(fractures).gather(
                1, parent_id[..., None].expand(-1, -1, chunks.shape[-1]))
            local_matrix, local_chunks, edges = block.local(
                block.matrix_in(matrix), chunks + parent_context,
                edges, geometry, degree)
            local_parents = pool_parents(local_chunks, parent_id, lengths, valid.shape[1])
            chunks = (local_chunks - parent_context).masked_fill(lengths == 0, 0.)

            grid = matrix.transpose(1, 2).reshape(batch, self.hparams.width, size, size)
            patches = block.patch_embed(grid)
            rows, cols = patches.shape[-2:]
            patches = (patches.flatten(2).transpose(1, 2)
                       + block.patch_position(patch_positions) + block.modality[0])
            tokens = torch.cat([patches, fractures + block.modality[1]], dim=1)
            padding = F.pad(~valid, (patches.shape[1], 0), value=False)
            for fusion in block.global_blocks:
                tokens = fusion(tokens, padding)
            tokens = block.norm(tokens).masked_fill(padding[..., None], 0.)
            global_matrix = block.restore(tokens[:, :rows * cols].transpose(1, 2).reshape(
                batch, self.hparams.width, rows, cols)).flatten(2).transpose(1, 2)
            global_fractures = block.global_fracture_out(tokens[:, rows * cols:])
            matrix = matrix + block.matrix_out(local_matrix) + global_matrix
            fractures = (fractures + block.fracture_out(local_parents) + global_fractures)
            fractures = fractures.masked_fill(~valid[..., None], 0.)

        patches = self.patch_embed(matrix.transpose(1, 2).reshape(
            batch, self.hparams.width, size, size)).flatten(2).transpose(1, 2)
        patches = patches + self.patch_position(patch_positions) + self.modality[0]
        tokens = torch.cat([patches, fractures + self.modality[1]], dim=1)
        padding = F.pad(~valid, (patches.shape[1], 0), value=False)
        tokens = self.fusion_norm(tokens).masked_fill(padding[..., None], 0.)
        return fractures, matrix, tokens, padding
