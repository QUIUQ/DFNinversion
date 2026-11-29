import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


class JointForward:
    def __init__(self, model, obs, scales, errors, data, wells, mode="Joint"):
        self.model, self.obs, self.wells, self.mode = model, obs, wells, mode
        self.scales, self.errors, self.data = scales, errors, data
        self.dimension = model.generator.hparams.data_dim
        self.cols, self.rows = obs["col_row"].T

    def well_predictions(self, networks):
        try:
            fields = self.model.fields(networks)
        except FloatingPointError:
            if len(networks) == 1:
                return {t: np.full((1, len(days), 6), np.nan, np.float32)
                        for t, days in self.data.DAYS.items()}
            parts = [self.well_predictions(net[None]) for net in networks]
            return {t: np.concatenate([p[t] for p in parts]) for t in self.data.DAYS}
        return {t: a[:, :, self.rows, self.cols] for t, a in fields.items()}

    def __call__(self, z):
        nets = self.model.generate(z)
        valid = np.isfinite(nets).all(axis=(1, 2))
        if valid.all():
            predictions = self.well_predictions(nets)
        else:
            predictions = {t: np.full((len(z), len(days), 6), np.nan, np.float32)
                           for t, days in self.data.DAYS.items()}
            if valid.any():
                for t, value in self.well_predictions(nets[valid]).items():
                    predictions[t][valid] = value
        y, d, sd = self.data.pack(predictions, self.obs, self.wells, self.mode, self.scales, self.errors)
        phi = 0.5 * np.sum(((y - d) / sd) ** 2, axis=1)
        return np.where(np.isfinite(phi), phi, np.inf), predictions, nets


def export_fields(folder, model, obs, shared, days):
    checkpoint = folder / "chain.npz"
    with np.load(checkpoint) as chain:
        n, ladders = chain["phi"].shape
        burn = 2 * n // 5
        rng = np.random.default_rng(173)
        steps = np.concatenate([rng.choice(n - burn, 100, replace=False) + burn for _ in range(ladders)])
        chains = np.repeat(np.arange(ladders), 100)
        networks = chain["endpoints"][steps, chains]
        curves = chain["prediction"][steps, chains].reshape(len(networks), 108, 6)

    fields = {t: np.empty((len(networks), len(clock), 64, 64), np.float32) for t, clock in days.items()}
    cols, rows = obs["col_row"].T
    for start in range(0, len(networks), 5):
        block = slice(start, start + 5)
        evaluated = model.fields(networks[block])
        replay = np.concatenate([evaluated[t][:, :, rows, cols] for t in days], axis=1)
        np.testing.assert_allclose(replay, curves[block], rtol=1e-2, atol=1e-3)
        for t in days:
            fields[t][block] = evaluated[t]

    with checkpoint.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with np.load(shared / "prior.npz") as prior:
        for t in days:
            fields[t + "_prior_mean"] = prior[t + "_prior_fields"].mean(axis=0)
            fields[t + "_truth"] = obs[t + "_truth_field"]
    tmp = folder / "final_fields.tmp.npz"
    np.savez(tmp, **fields, checkpoint_sha256=sha, model_sha256=json.dumps(read_json(shared / "model_sha256.json")),
             temperature_days=days["temperature_C"], tracer_days=days["tracer_mgkg"],
             temperature_unit="degC", tracer_unit="mg/kg", case=obs["case"], burn_in=burn,
             saved_sweeps=n, seed=173, sweep_index=steps, chain_index=chains)
    tmp.replace(folder / "final_fields.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extend-from", type=int, help="completed step count of the run that config.json now extends")
    args = parser.parse_args()
    folder = Path.cwd()
    config, inputs = read_json("config.json"), read_json("inputs.json")
    shared = (folder / inputs["normalization"]).resolve().parent
    with np.load(inputs["observations"]) as saved:
        obs = dict(saved)
    if int(obs["case"]) != config["case"]:
        raise ValueError("Case ID and saved observations disagree")

    import data
    import forward
    import pt_kernel
    np.testing.assert_array_equal(obs["names"], data.WELLS)
    for target, days in data.DAYS.items():
        np.testing.assert_array_equal(obs[target + "_days"], days)
    errors = read_json(inputs["well_errors"])["sd"]
    scales = read_json(inputs["normalization"])
    forward.SHARED = shared
    model = forward.Forward(config["device"], config["geometry_workers"])
    try:
        likelihood = JointForward(model, obs, scales, errors, data, config["wells"], config["mode"])
        pt_kernel.check_output(folder, config, args.resume)
        deadline = pt_kernel.phase_deadline(folder, config, args.resume, args.extend_from)
        info = dict(names=obs["names"], forecast_days=data.DAYS,
                    targets={t: {"surrogate_sd": sd} for t, sd in errors.items()})
        pt_kernel.sample(config, likelihood, info, folder,
                         args.resume, deadline, folder / "stop.request", args.extend_from)
        if read_json("summary.json")["status"] != "complete":
            raise SystemExit(75)
        export_fields(folder, model, obs, shared, data.DAYS)
    finally:
        model.close()


if __name__ == "__main__":
    main()
