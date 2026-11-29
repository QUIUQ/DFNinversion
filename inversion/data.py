from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "shared"
DATASET = ROOT / "data/dfn_tough_dataset.h5"
CASES = (3920, 1959, 2386, 1224, 2838)
WELLS = ("PrdCe", "CENTER", "MON01", "MON02", "MON03", "MON04")
LAYOUTS = {1: WELLS[:1], 2: WELLS[:2], 6: WELLS}
MODES = {"T": ("temperature_C",), "C": ("tracer_mgkg",), "Joint": ("temperature_C", "tracer_mgkg")}
KS = (4, 8, 16, 32, 64)
DAYS = {"temperature_C": np.arange(30, 1801, 30), "tracer_mgkg": np.arange(15, 721, 15)}
CLOCK = {"temperature_C": "days_ptphi", "tracer_mgkg": "days_tracer"}
FIELD_DAY = {"temperature_C": 1800, "tracer_mgkg": 180}
MEASUREMENT_SD = {"temperature_C": 2.0, "tracer_mgkg": 0.01}


def run_folder(case, wells, mode, k):
    return ROOT / f"case_{case}" / f"{wells}well" / mode / f"K{k:03d}"


def write_npz(path, **arrays):
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def lock(path, wait=False):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def cells(source):
    lookup = dict(zip(source["locations/names"].asstr()[:], source["locations/col_row_index"][:]))
    lookup["CENTER"] = [31, 31]
    return np.array([lookup[name] for name in WELLS])


def read_times(source, target, days):
    native = source["time/" + CLOCK[target]][:]
    idx = np.searchsorted(native, days)
    np.testing.assert_array_equal(native[idx], days)
    return idx


def pack(prediction, observations, wells, mode, scales, errors):
    y, d, sigma = [], [], []
    names = LAYOUTS[wells]
    for target in MODES[mode]:
        columns = [WELLS.index(name) for name in names]
        obs = observations[target + "_observed"][:, columns]
        times = np.searchsorted(DAYS[target], observations[target + "_obs_days"])
        raw = prediction[target][:, times][:, :, columns]
        mean, std = scales[target]["mean"], scales[target]["std"]
        per_well = [errors[target][name] for name in names]
        sd = np.hypot(MEASUREMENT_SD[target], per_well) / std
        y.append(((raw.astype(float) - mean) / std).reshape(len(raw), -1))
        d.append(((obs - mean) / std).ravel())
        sigma.append(np.broadcast_to(sd, obs.shape).ravel())
    return np.concatenate(y, axis=1), np.concatenate(d), np.concatenate(sigma)
