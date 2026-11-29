import argparse
import json
import h5py
import numpy as np
from data import (DATASET, DAYS, SHARED, WELLS, cells, read_times, digest, lock, write_json)
from forward import Forward


def identity():
    code = SHARED.parent / "code"
    from hashlib import sha256
    paths = sorted((code/"generator").rglob("*.py")) + [code/n for n in ("forward.py","calibrate.py","data.py")]
    return dict(model_sha={p.name: digest(p) for p in sorted(SHARED/"models"/n for n in ("temperature.ckpt", "tracer.ckpt"))},
                code_sha=sha256("".join(digest(p) for p in paths).encode()).hexdigest(),
                validation_sha=digest(SHARED/"validation_producer_temperature.npz"),
                sites=list(WELLS), history_end=720, ddof=0, cases=500)


def calibrate(device, workers):
    path = SHARED / "well_errors.json"
    signature = identity()
    if path.exists():
        cache = json.loads(path.read_text())
        if cache["identity"] != signature:
            raise ValueError("Calibration inputs changed; review the saved calibration")
        return
    with np.load(SHARED/"validation_producer_temperature.npz") as f:
        indices = f["case_rows"]
    if len(np.unique(indices)) != 500:
        raise ValueError("Expected 500 distinct validation cases")
    residuals = {target: [] for target in DAYS}
    forward = Forward(device, workers)
    try:
        with h5py.File(DATASET, "r") as src:
            xy = cells(src)
            dates = {t: read_times(src,t,days[days<=720]) for t,days in DAYS.items()}
            for start in range(0, len(indices), 5):
                rows = indices[start:start+5]
                networks = [src["geometry/endpoints_m"][i][src["geometry/valid_mask"][i].astype(bool)] for i in rows]
                fields = forward.fields(networks)
                for t,days in DAYS.items():
                    truth = np.stack([src["fields/"+t][i, dates[t]][:,xy[:,1],xy[:,0]] for i in rows])
                    forecast = fields[t][:,days<=720][:,:,xy[:,1],xy[:,0]]
                    residuals[t].append(truth.astype(float)-forecast)
                if (start+5)%50 == 0:
                    print(f"Calibrated {start+5}/500", flush=True)
    finally:
        forward.close()
    sd, bias = {}, {}
    for t, batches in residuals.items():
        values = np.concatenate(batches)
        sd[t] = dict(zip(WELLS,values.std(axis=(0,1)).tolist()))
        bias[t] = dict(zip(WELLS,values.mean(axis=(0,1)).tolist()))
    write_json(path, dict(identity=signature, device=device, sd=sd, bias=bias))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--workers",type=int,default=0)
    a = p.parse_args()
    with lock(SHARED/".calibration.lock"):
        calibrate(a.device,a.workers)
