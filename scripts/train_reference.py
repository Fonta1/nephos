"""Train TorchGeo's U-Net on Cloud-S2 as a reference."""

import argparse

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from torchgeo.datasets import CopernicusBenchCloudS2
from torchgeo.tasks import SemanticSegmentation

from nephos.data import BAND_STATS, IGNORE_INDEX, PrepareSample

BANDS = {
    "all": CopernicusBenchCloudS2.all_bands,
    "rgb": CopernicusBenchCloudS2.rgb_bands,
}


def make_loader(split: str, bands: tuple[str, ...], batch_size: int) -> DataLoader:
    """Return a loader of normalised patches, shuffled only for training."""
    mean, std = torch.tensor([BAND_STATS[band] for band in bands]).unbind(dim=1)
    dataset = CopernicusBenchCloudS2(
        root="data", split=split, bands=bands, transforms=PrepareSample(mean, std)
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=4,
        persistent_workers=True,
        pin_memory=True,
    )


def main() -> None:
    """Train one model with the bands chosen on the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--bands", choices=BANDS, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--quick-test", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_name = f"reference-{args.bands}-seed{args.seed}"
    seed_everything(args.seed, workers=True)
    bands = BANDS[args.bands]
    task = SemanticSegmentation(
        model="unet",
        backbone="resnet18",
        weights=None,
        in_channels=len(bands),
        num_classes=4,
        loss="ce",
        ignore_index=IGNORE_INDEX,
    )
    trainer = Trainer(
        max_epochs=args.epochs,
        accelerator="gpu",
        precision="bf16-mixed",
        logger=CSVLogger("logs", name=run_name),
        callbacks=ModelCheckpoint(
            dirpath=f"checkpoints/{run_name}", monitor="val_loss"
        ),
        fast_dev_run=5 if args.quick_test else False,
        log_every_n_steps=10,
    )
    trainer.fit(
        task,
        make_loader("train", bands, args.batch_size),
        make_loader("val", bands, args.batch_size),
    )


if __name__ == "__main__":
    main()
