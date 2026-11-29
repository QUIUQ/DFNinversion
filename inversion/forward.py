import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import torch

from data import DAYS, SHARED

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generator.lightning_model import EndpointFlowModule
from generator.sampling import integrate_model
from surrogate.data import build_tokens, collate_local_chunks
from surrogate.model import SurrogateModel


def tokenize(endpoints):
    return build_tokens(endpoints, 64)


class Forward:
    def __init__(self, device, workers=0):
        self.device = device
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        self.pool = None
        folder = SHARED / "models"
        self.generator = EndpointFlowModule.load_from_checkpoint(
            folder / "generator.ckpt", map_location="cpu", weights_only=False).eval().to(device)
        self.models, self.times = {}, {}
        for target, name in (("temperature_C", "temperature"), ("tracer_mgkg", "tracer")):
            model = SurrogateModel.load_from_checkpoint(
                folder / (name + ".ckpt"), map_location="cpu", weights_only=False).eval().to(device)
            days = np.asarray(model.hparams.data_config["times_days"])
            np.testing.assert_array_equal(days, DAYS[target])
            if model.hparams.target != target:
                raise ValueError(f"Wrong checkpoint target for {target}")
            self.models[target] = model
            self.times[target] = torch.tensor(2*(days-days.min())/np.ptp(days)-1,
                                              dtype=torch.float32, device=device)
        torch.set_num_threads(4)
        if workers:
            self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))

    @torch.inference_mode()
    def generate(self, z):
        latent = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        result = integrate_model(self.generator.model, latent, solver="euler", steps=100)
        return self.generator.denormalize(result).reshape(len(z), 20, 4).cpu().numpy()

    @torch.inference_mode()
    def fields(self, networks):
        tokens = list(self.pool.map(tokenize, networks)) if self.pool else list(map(tokenize, networks))
        geometry, _, _ = collate_local_chunks([(t, torch.empty(0), torch.empty(0,64,64)) for t in tokens])
        geometry = {k: v.to(self.device) for k,v in geometry.items()}
        output = {}
        for target, model in self.models.items():
            times = self.times[target][None].expand(len(networks), -1)
            field = model.denormalize(model(geometry, times))[:, :, 0].cpu().numpy()
            if not np.isfinite(field).all():
                raise FloatingPointError(f"Nonfinite {target} prediction")
            output[target] = field
        return output

    def close(self):
        if self.pool:
            self.pool.shutdown()
