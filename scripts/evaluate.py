"""Save one confusion matrix per patch for every trained model."""

import argparse
from pathlib import Path

import torch
from torchgeo.trainers import SemanticSegmentation
from train_reference import BANDS, make_loader

from nephos.metrics import confusion_matrix


@torch.inference_mode()
def evaluate(bands: str, seed: int, split: str) -> torch.Tensor:
    """Return the confusion matrices of one model, one per patch."""
    (path,) = Path(f"checkpoints/reference-{bands}-seed{seed}").glob("*.ckpt")
    model = SemanticSegmentation.load_from_checkpoint(path).cuda().eval()
    matrices = []
    for batch in make_loader(split, BANDS[bands], batch_size=8):
        predictions = model(batch["image"].cuda()).argmax(dim=1).cpu()
        for prediction, mask in zip(predictions, batch["mask"], strict=True):
            matrices.append(confusion_matrix(prediction, mask))
    return torch.stack(matrices)


def main() -> None:
    """Evaluate all the models on the split chosen on the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    split = parser.parse_args().split

    results = {
        bands: torch.stack([evaluate(bands, seed, split) for seed in range(5)])
        for bands in BANDS
    }
    Path("results").mkdir(exist_ok=True)
    torch.save(results, f"results/{split}.pt")


if __name__ == "__main__":
    main()
