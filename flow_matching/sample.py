from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from flow import EndpointFlowModule

ROOT = Path(__file__).resolve().parent


def best_checkpoint(case: str) -> Path:
    return sorted((ROOT / "runs" / case).glob("endpoint-*.ckpt"))[-1]


def sample(case: str, n: int, seed: int = 5, steps: int = 100, device: str = "cpu") -> np.ndarray:
    module = EndpointFlowModule.load_from_checkpoint(best_checkpoint(case), map_location=device, weights_only=False).eval()
    torch.manual_seed(seed)
    z = torch.randn(n, module.model.data_dim, device=device)
    return module.generate(z, steps=steps).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["unsorted", "sorted", "sorted_global"])
    parser.add_argument("--number-of-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    endpoints = sample(args.case, args.number_of_samples, seed=args.seed, steps=args.steps, device=args.device)
    output = ROOT / "runs" / args.case / f"samples_{args.number_of_samples}.npz"
    np.savez(output, endpoints=endpoints)
    print(output, endpoints.shape)


if __name__ == "__main__":
    main()
