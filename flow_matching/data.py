from __future__ import annotations

from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def sort_fractures(endpoints: np.ndarray) -> np.ndarray:
    value = np.asarray(endpoints, dtype=np.float32)
    ordered = np.empty_like(value)

    for index, network in enumerate(value):
        center_x = 0.5 * (network[:, 0] + network[:, 2])
        center_y = 0.5 * (network[:, 1] + network[:, 3])
        ordered[index] = network[np.lexsort((center_x, center_y))]

    return ordered


def load_endpoint_data(path: str | Path, validation_fraction: float = 0.1, seed: int = 5, sort: bool = False, normalization: str = "pointwise", train_all: bool = False) -> dict:
    endpoints = np.asarray(np.load(path)["endpoints"], dtype=np.float32)

    if sort:
        endpoints = sort_fractures(endpoints)

    order = np.random.default_rng(seed).permutation(len(endpoints))
    n_validation = round(validation_fraction * len(endpoints))
    validation_indices, training_indices = order[:n_validation], (order if train_all else order[n_validation:])

    flattened = torch.from_numpy(endpoints.reshape(len(endpoints), -1))
    training_raw, validation_raw = flattened[training_indices], flattened[validation_indices]

    if normalization == "pointwise":
        mean = training_raw.mean(dim=0)
        std = training_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
    else:
        mean = torch.full((flattened.shape[1],), float(training_raw.mean()))
        std = torch.full((flattened.shape[1],), float(training_raw.std(unbiased=False)))

    return {"training_raw": training_raw, "validation_raw": validation_raw, "mean": mean, "std": std, "n_fractures": endpoints.shape[1]}


class DFNDataset(Dataset):
    def __init__(self, endpoint_vectors: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
        self.x = (endpoint_vectors - mean) / std

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, item: int) -> torch.Tensor:
        return self.x[item]


class DFNDataModule(L.LightningDataModule):
    def __init__(self, data: str, validation_fraction: float = 0.1, batch_size: int = 64, seed: int = 5, sort: bool = False, num_workers: int = 0, normalization: str = "pointwise", train_all: bool = False):
        super().__init__()
        self.save_hyperparameters()
        self.data_info = None

    def setup(self, stage: str | None = None):
        if self.data_info is not None:
            return

        self.data_info = load_endpoint_data(self.hparams.data, self.hparams.validation_fraction, self.hparams.seed, self.hparams.sort, self.hparams.normalization, self.hparams.train_all)
        self.mean, self.std, self.n_fractures = self.data_info["mean"], self.data_info["std"], self.data_info["n_fractures"]
        self.training_dataset = DFNDataset(self.data_info["training_raw"], self.mean, self.std)
        self.validation_dataset = DFNDataset(self.data_info["validation_raw"], self.mean, self.std)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.training_dataset, batch_size=self.hparams.batch_size, shuffle=True, num_workers=self.hparams.num_workers)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.validation_dataset, batch_size=self.hparams.batch_size, shuffle=False, num_workers=self.hparams.num_workers)
