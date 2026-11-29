from __future__ import annotations

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Literal

import numpy as np
import torch

from generator.model import EndpointVelocityMLP
from generator.lightning_model import EndpointFlowModule
SolverName = Literal["euler", "heun"]


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_lightning_checkpoint(checkpoint_path: str|Path, device: torch.device) -> EndpointFlowModule:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    hyperparameters = checkpoint["hyper_parameters"]
    back_bone = hyperparameters.get("back_bone", "mlp")
    module = EndpointFlowModule.load_from_checkpoint(checkpoint_path=str(checkpoint_path),
                                                      map_location=device,back_bone = back_bone)
    module.to(device)
    module.eval()

    return module


@torch.no_grad()
def euler_integrate( model: EndpointVelocityMLP, initial: torch.Tensor,*,steps: int = 100,) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be positive")
    value = initial
    step_size = 1.0 / steps
    for step in range(steps):
        time = torch.full((len(value),), step / steps,device=value.device,
                          dtype=value.dtype,)
        volecity = model(value, time)
        value = value + step_size * volecity
    return value
@torch.no_grad()
def heun_integrate(model: EndpointVelocityMLP, initial: torch.Tensor, *, steps: int = 100,) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be positive")
    value = initial
    step_size = 1.0 / steps
    for step in range(steps):
        time = torch.full((len(value),), step / steps, device=value.device,
                          dtype=value.dtype,)
        velocity_0 = model(value, time)
        predictor = value + step_size * velocity_0
        time_next = torch.full((len(value),), (step + 1) / steps, device=value.device,
                               dtype=value.dtype,)
        velocity_1 = model(predictor, time_next)
        value = value + step_size * 0.5 * (velocity_0 + velocity_1)
    return value

@torch.no_grad()
def integrate_model(model: EndpointVelocityMLP, initial: torch.Tensor, *, steps: int = 100, solver: SolverName = "euler",) -> torch.Tensor:
    if solver == "euler":
        return euler_integrate(model, initial, steps=steps)
    elif solver == "heun":
        return heun_integrate(model, initial, steps=steps)
    else:
        raise ValueError(f"unknown solver {solver!r}")


@torch.no_grad()
def sample_checkpoint(
    checkpoint_path: str | Path, n: int, *, seed: int = 5, solver: SolverName = "euler",
      steps: int = 100, device: str = "auto" ) -> np.ndarray:

    device = torch.device(pick_device(device))

    module = load_lightning_checkpoint(checkpoint_path, device=device)
    torch.manual_seed(seed)
    noise = torch.randn(n, module.model.data_dim, device=device)
    normalized = integrate_model(module.model, noise, steps=steps,solver=solver)
    endpoints = module.denormalize(normalized)
    endpoints = endpoints.reshape(n, module.hparams.n_fractures, 4)
    return endpoints.cpu().numpy()

def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/endpoint_lightning/endpoint-epoch=0399-val_loss=1.348611.ckpt")
    parser.add_argument("--number-of-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--solver", choices=["euler", "heun"], default="euler")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="data/sample/endpoint_samples_v1.npz")

    args = parser.parse_args()


    samples = sample_checkpoint(
        args.checkpoint,
        args.number_of_samples,
        seed=args.seed,
        solver=args.solver,
        steps=args.steps,
        device=args.device,
    )

    np.savez(args.output, endpoints=samples)

if __name__ == "__main__":
    main()
