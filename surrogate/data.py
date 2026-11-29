from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import h5py
import lightning as L
import numpy as np
from scipy.signal import find_peaks
import torch
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

from . import geometry as graph_geometry

FIELD_SPECS = {
    'temperature_C': 'days_ptphi',
    'pressure_MPa': 'days_ptphi',
    'tracer_mgkg': 'days_tracer',
}
GRAPH_KEYS = ('chunk_features', 'parent_id', 'chunk_length',
              'edge_index', 'edge_attr', 'pair_features')


@dataclass(frozen=True)
class Normalization:
    mean: float
    std: float

    def as_dict(self):
        return {'mean': self.mean, 'std': self.std}


def field_statistics(fields, cases, seed, max_cases=256):
    selected = np.asarray(cases)
    if len(selected) > max_cases:
        selected = np.random.default_rng(seed).choice(selected, max_cases, replace=False)
    total, value_sum, square_sum = 0, 0., 0.
    for start in range(0, len(selected), 8):
        values = fields[np.sort(selected)[start:start + 8]].numpy().astype(np.float64)
        total += values.size
        value_sum += values.sum()
        square_sum += np.square(values).sum()
    mean = float(value_sum / total)
    return Normalization(mean, float(np.sqrt(max(square_sum / total - mean * mean, 1e-12))))


def tracer_peaks(curve, prominence=0.001, relative_prominence=0.05):
    threshold = max(prominence, relative_prominence * np.ptp(curve))
    return find_peaks(curve, prominence=threshold)[0]


def segments_intersection(p1, p2, p3, p4):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-12:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denominator
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return x1 + t * (x2 - x1), y1 + t * (y2 - y1)
    return None


def grid_coordinates(field_size):
    axis = (torch.arange(field_size).float() + 0.5) / field_size
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([x, y], -1).reshape(-1, 2)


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


def geometry_features(endpoints, connected):
    eps = torch.as_tensor(endpoints, dtype=torch.float32).clone()
    a, b = eps.unbind(-2)
    flip = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    eps[flip] = eps[flip].flip(1)
    connected = torch.as_tensor(connected, dtype=torch.bool)
    centers = eps.mean(1)
    vectors = eps[:, 1] - eps[:, 0]
    directions = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    delta = centers[None] - centers[:, None]
    distance = point_segment_distance(eps.flatten(0, 1)[None], eps[None])
    distance = distance.reshape(len(eps), 2, len(eps)).amin(1)
    distance = torch.minimum(distance, distance.T).masked_fill(connected, 0.)
    alignment = (directions @ directions.T).abs()
    pairs = torch.cat([delta, distance[..., None], alignment[..., None],
                       connected.float()[..., None]], -1)

    return pairs.numpy()

def add_parent_features(graph, size=64):
    parent_id = np.asarray(graph['parent_id'])
    count = int(parent_id.max()) + 1
    chunks = np.asarray(graph['chunk_features'])[:, :4].reshape(-1, 2, 2)
    parents = np.zeros((count, 2, 2), dtype=np.float32)
    for parent in range(count):
        endpoints = chunks[parent_id == parent].reshape(-1, 2)
        order = np.lexsort((endpoints[:, 1], endpoints[:, 0]))
        parents[parent] = endpoints[[order[0], order[-1]]]
    connected = np.zeros((count, count), dtype=bool)
    intersections = np.asarray(graph['edge_attr'])[:, 10] > 0
    source, target = np.asarray(graph['edge_index'])[:, intersections] - size ** 2
    connected[parent_id[source], parent_id[target]] = True
    graph['pair_features'] = geometry_features(parents, connected)
    return {key: torch.as_tensor(graph[key]) for key in GRAPH_KEYS}


def build_tokens(endpoints, size=64):
    return add_parent_features(graph_geometry.build_geometry(endpoints, size), size)


def collate_local_chunks(batch):
    geometries, times, fields = zip(*batch)
    batch_size = len(batch)
    cells = fields[0].shape[-2] * fields[0].shape[-1]
    chunks = max(len(g['parent_id']) for g in geometries)
    parents = max(int(g['parent_id'].max()) + 1 for g in geometries)
    packed = {
        'valid': torch.zeros(batch_size, parents, dtype=torch.bool),
        'pair_features': torch.zeros(batch_size, parents, parents, 5),
        'local_chunk_features': torch.zeros(batch_size, chunks, 6),
        'local_parent_id': torch.zeros(batch_size, chunks, dtype=torch.long),
        'local_chunk_length': torch.zeros(batch_size, chunks),
        'matrix_permeability': torch.full((batch_size, cells), graph_geometry.K_MATRIX),
        'chunk_permeability': torch.full((batch_size, chunks), graph_geometry.K_FRACTURE),
        'chunk_aperture': torch.full((batch_size, chunks), graph_geometry.APERTURE),
    }
    for i, g in enumerate(geometries):
        count = len(g['parent_id'])
        parent_count = int(g['parent_id'].max()) + 1
        packed['valid'][i, :parent_count] = True
        packed['pair_features'][i, :parent_count, :parent_count] = g['pair_features']
        for name in ('chunk_features', 'parent_id', 'chunk_length'):
            packed['local_' + name][i, :count] = g[name]
        for name in ('matrix_permeability', 'chunk_permeability', 'chunk_aperture'):
            if name in g:
                packed[name][i, :len(g[name])] = torch.as_tensor(g[name])
    packed['local_edge_index'] = torch.cat([
        g['edge_index'] + i * (cells + chunks) for i, g in enumerate(geometries)], dim=1)
    packed['local_edge_attr'] = torch.cat([g['edge_attr'] for g in geometries])
    if any('local_edge_area' in g for g in geometries):
        if not all('local_edge_area' in g for g in geometries):
            raise ValueError('Provide local_edge_area for every case in the batch')
        packed['local_edge_area'] = torch.cat([g['local_edge_area'] for g in geometries])
    packed['query_features'] = (2 * grid_coordinates(fields[0].shape[-1]) - 1).unsqueeze(0).repeat(batch_size, 1, 1)
    for name in ('time_indices', 'feature_times'):
        if name in geometries[0]:
            packed[name] = torch.stack([g[name] for g in geometries])
    return packed, torch.stack(times), torch.stack(fields)


class SequenceDataset(Dataset):
    def __init__(self, fields, geometries, cases, times_days, normalization, snapshots=False):
        self.fields, self.geometries = fields, geometries
        self.case_indices = np.asarray(cases)
        self.storage_indices = self.case_indices
        self.times_days = times_days
        self.normalization = normalization
        self.snapshots = snapshots
        self.time_indices = torch.arange(len(times_days))
        first, last = float(times_days.min()), float(times_days.max())
        normalized = 2 * (times_days - first) / (last - first) - 1 if last > first else np.zeros_like(times_days)
        self.times = torch.as_tensor(normalized, dtype=torch.float32)

    def __len__(self):
        return len(self.case_indices) * (len(self.times) if self.snapshots else 1)

    def __getitem__(self, index):
        indices = self.time_indices
        if self.snapshots:
            index, position = divmod(index, len(indices))
            indices = indices[position]
        case = int(self.storage_indices[index])
        fields = self.fields[case, indices].unsqueeze(-3)
        fields = (fields - self.normalization.mean) / self.normalization.std
        geometry = dict(self.geometries[case], time_indices=indices, feature_times=self.times[indices])
        return geometry, self.times[indices], fields


class LocalChunkDataModule(L.LightningDataModule):
    collate_fn = staticmethod(collate_local_chunks)

    def __init__(self, h5_path, cache_dir=None, batch_size=4, num_workers=8,
                 seed=5, target='tracer_mgkg', multipeak_repeats=5,
                 peak_prominence=0.001, peak_relative_prominence=0.05, time_step_days=15):
        super().__init__()
        self.h5_path = Path(h5_path).resolve()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.batch_size, self.num_workers = batch_size, num_workers
        self.seed, self.target = seed, target
        self.multipeak_repeats = multipeak_repeats
        self.peak_prominence, self.peak_relative_prominence = peak_prominence, peak_relative_prominence
        self.time_step_days = time_step_days
        self.val_fraction = 0.1

    def setup(self, stage=None):
        if hasattr(self, 'train_dataset'):
            return
        with h5py.File(self.h5_path, 'r') as h5:
            source = h5[f'fields/{self.target}']
            n_cases, original_times, self.field_size, _ = source.shape
            self.time_key = FIELD_SPECS[self.target]
            self.reference_days = np.asarray(h5[f'time/{self.time_key}'], np.float32)
            self.source_time_indices = np.arange(original_times)
            if self.target == 'tracer_mgkg' and self.time_step_days > 0:
                self.source_time_indices = np.flatnonzero(self.reference_days % self.time_step_days == 0)
            self.times_days = self.reference_days[self.source_time_indices]
            self.fields = torch.empty((n_cases, len(self.times_days), self.field_size, self.field_size),
                                      dtype=torch.float32)
            if self.num_workers:
                self.fields.share_memory_()
            names = h5['locations/names'].asstr()[:]
            cells = h5['locations/col_row_index'][:]
            monitors = [(name, cell.tolist()) for name, cell in zip(names, cells) if name.startswith('MON')]
            producer = [self.field_size - 1, self.field_size - 1]
            report_wells = monitors[:4] + [('PRODUCER_MATRIX_PROXY', producer)]
            self.report_well_names = [name for name, _ in report_wells]
            self.report_well_cells = [cell for _, cell in report_wells]
            self.well_loss_names, self.well_loss_cells = [], []
            if self.target == 'tracer_mgkg':
                for name, cell in monitors + [('PRODUCER_MATRIX_PROXY', producer)]:
                    if cell not in self.well_loss_cells:
                        self.well_loss_names.append(name)
                        self.well_loss_cells.append(cell)
            cols, rows = np.asarray(self.report_well_cells).T
            self.reference_well_curves = np.empty((n_cases, original_times, len(cols)), np.float32)
            for case in range(n_cases):
                values = source[case]
                self.fields[case].copy_(torch.from_numpy(values[self.source_time_indices]))
                self.reference_well_curves[case] = values[:, rows, cols]
            endpoints = np.asarray(h5['geometry/endpoints_m'], np.float32)
            valid = np.asarray(h5['geometry/valid_mask'], bool)
        h = 1 / self.field_size
        self.well_coordinates = {'injector_xy': [h / 2, h / 2],
                                 'producer_xy': [1 - h / 2, 1 - h / 2]}
        print(f'Loaded {self.target}: {tuple(self.fields.shape)}', flush=True)

        digest = hashlib.sha256(endpoints.tobytes() + valid.tobytes() + str(self.field_size).encode())
        digest.update(Path(graph_geometry.__file__).read_bytes())
        base_geometry_key = digest.hexdigest()[:20]
        digest.update(Path(__file__).read_bytes())
        self.geometry_key = self.chunk_geometry_key = digest.hexdigest()[:20]
        destination = None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            destination = self.cache_dir / f'dual_chunk_graph_{self.geometry_key}.h5'
        self.geometries = []
        if destination and destination.exists():
            with h5py.File(destination, 'r') as cache:
                for case in range(n_cases):
                    group = cache[f'cases/{case}']
                    self.geometries.append({key: torch.from_numpy(group[key][:]) for key in GRAPH_KEYS})
            print(f'Loaded chunk graphs: {destination}', flush=True)
        else:
            base_cache = self.cache_dir / f'final_frost_graph_{base_geometry_key}.h5' if self.cache_dir else None
            final_geometry = Path(__file__).resolve().parent.parent / 'final_version_frost' / 'geometry.py'
            if self.cache_dir and not base_cache.exists() and final_geometry.exists():
                current_source = Path(graph_geometry.__file__).read_bytes()
                final_source = final_geometry.read_bytes()
                marker = b'\ndef build_inputs('
                if (current_source.count(marker) == final_source.count(marker) == 1
                        and current_source.split(marker)[0] == final_source.split(marker)[0]):
                    final_digest = hashlib.sha256(
                        endpoints.tobytes() + valid.tobytes() + str(self.field_size).encode())
                    final_digest.update(final_source)
                    base_cache = self.cache_dir / f'final_frost_graph_{final_digest.hexdigest()[:20]}.h5'
            if base_cache and base_cache.exists():
                print(f'Reusing compatible chunk graph cache: {base_cache}', flush=True)
                base_keys = ('chunk_features', 'parent_id', 'chunk_length', 'edge_index', 'edge_attr')
                with h5py.File(base_cache, 'r') as cache:
                    for case in range(n_cases):
                        group = cache[f'cases/{case}']
                        graph = {key: group[key][:] for key in base_keys}
                        self.geometries.append(add_parent_features(graph, self.field_size))
                        if (case + 1) % 100 == 0:
                            print(f'Prepared parent features: {case + 1}/{n_cases}', flush=True)
            else:
                for case in range(n_cases):
                    self.geometries.append(build_tokens(endpoints[case][valid[case]], self.field_size))
                    if (case + 1) % 100 == 0:
                        print(f'Prepared chunk graphs: {case + 1}/{n_cases}', flush=True)
            if destination:
                temporary = destination.with_suffix(f'.{uuid4().hex}.tmp')
                with h5py.File(temporary, 'w') as cache:
                    for case, graph in enumerate(self.geometries):
                        group = cache.create_group(f'cases/{case}')
                        for key, values in graph.items():
                            group.create_dataset(key, data=values.numpy(), compression='lzf')
                temporary.replace(destination)
                print(f'Saved chunk graphs: {destination}', flush=True)
        if self.num_workers:
            for key in GRAPH_KEYS:
                storage = torch.empty(sum(g[key].numel() for g in self.geometries),
                                      dtype=self.geometries[0][key].dtype).share_memory_()
                offset = 0
                for graph in self.geometries:
                    values = graph[key]
                    end = offset + values.numel()
                    storage[offset:end].copy_(values.flatten())
                    graph[key] = storage[offset:end].view(values.shape)
                    offset = end

        order = np.random.default_rng(self.seed).permutation(n_cases)
        n_val = max(1, round(n_cases * self.val_fraction))
        validation, training = order[:n_val], order[n_val:]
        self.split_case_indices = {'train': training.tolist(), 'validation': validation.tolist()}
        self.normalization = field_statistics(self.fields, training, self.seed)
        common = (self.fields, self.geometries)
        self.train_dataset = SequenceDataset(*common, training, self.times_days, self.normalization)
        self.val_dataset = SequenceDataset(*common, validation, self.times_days, self.normalization)
        self.snapshot_val_dataset = SequenceDataset(*common, validation, self.times_days,
                                                    self.normalization, snapshots=True)
        self.peak_counts = np.zeros(n_cases, dtype=int)
        if self.target == 'tracer_mgkg':
            for case in range(n_cases):
                curve = self.reference_well_curves[case, :, -1]
                self.peak_counts[case] = len(tracer_peaks(curve, self.peak_prominence,
                                                          self.peak_relative_prominence))
        self.multipeak_cases = {name: [case for case in cases if self.peak_counts[case] >= 2]
                                for name, cases in self.split_case_indices.items()}
        self.epoch_indices = [i for i, case in enumerate(training)
                              for _ in range(self.multipeak_repeats if self.peak_counts[case] >= 2 else 1)]
        print(f'Ready: {len(training)} training and {len(validation)} validation cases; '
              f'{len(self.epoch_indices)} training draws per epoch.', flush=True)

    def set_normalization(self, normalization):
        self.normalization = normalization
        for dataset in (self.train_dataset, self.val_dataset, self.snapshot_val_dataset):
            dataset.normalization = normalization

    def _loader(self, dataset, sampler=None):
        return DataLoader(dataset, batch_size=self.batch_size, sampler=sampler,
                          num_workers=self.num_workers, pin_memory=True,
                          persistent_workers=self.num_workers > 0,
                          prefetch_factor=1 if self.num_workers > 0 else None,
                          collate_fn=collate_local_chunks)

    def train_dataloader(self):
        return self._loader(self.train_dataset, SubsetRandomSampler(self.epoch_indices))

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def evaluation_view(self):
        return SimpleNamespace(val_dataset=self.snapshot_val_dataset,
                               val_dataloader=lambda: self._loader(self.snapshot_val_dataset))
