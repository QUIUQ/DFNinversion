from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from data import DFNDataModule
from flow import EndpointFlowModule

CASES = {
    "unsorted": dict(sort=False, back_bone="set_transformer", normalization="pointwise", train_all=False),
    "sorted": dict(sort=True, back_bone="set_transformer_rope", normalization="pointwise", train_all=True),
    "sorted_global": dict(sort=True, back_bone="set_transformer_rope", normalization="global", train_all=True),
}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("case", choices=list(CASES))
    parser.add_argument("--data", default=str(ROOT.parent / "data/nf_sets.npz"))
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--accelerator", default="gpu")

    args = parser.parse_args()
    case = CASES[args.case]

    L.seed_everything(args.seed, workers=True)

    data_module = DFNDataModule(data=args.data, batch_size=args.batch_size, seed=args.seed, sort=case["sort"], num_workers=args.num_workers, normalization=case["normalization"], train_all=case["train_all"])
    data_module.setup(stage="fit")

    model = EndpointFlowModule(width=args.width, depth=args.depth, learning_rate=args.learning_rate, validation_seed=args.seed + 10_000,
                               mean=data_module.mean, std=data_module.std, n_fractures=data_module.n_fractures, n_heads=args.n_heads, back_bone=case["back_bone"])

    logger = CSVLogger(save_dir=ROOT / "runs", name=args.case, version="")
    for old in Path(logger.log_dir).glob("*.ckpt"):
        old.unlink()
    checkpoint_callback = ModelCheckpoint(dirpath=logger.log_dir, filename="endpoint-{epoch:04d}-{val_loss:.6f}", monitor="val_loss", mode="min", save_top_k=1, save_last=True)

    logger.log_hyperparams({**vars(args), **case, "total_parameters": sum(p.numel() for p in model.parameters())})

    trainer = L.Trainer(max_epochs=args.epochs, accelerator=args.accelerator, devices=1, check_val_every_n_epoch=args.validate_every, logger=logger,
                        callbacks=[checkpoint_callback], deterministic=True, log_every_n_steps=10, default_root_dir=logger.log_dir)
    trainer.fit(model=model, datamodule=data_module)

    print(f"best checkpoint: {checkpoint_callback.best_model_path}")
    print(f"best validation loss: {float(checkpoint_callback.best_model_score):.6f}")


if __name__ == "__main__":
    main()
