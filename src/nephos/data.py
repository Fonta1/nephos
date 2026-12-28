import torch

PADDING = 3  # patches are 509 x 509, zero-padded to 512 on the right and bottom
IGNORE_INDEX = 255  # label for padding pixels, skipped by the loss and the metrics


class PrepareSample:
    """Normalise a Cloud-S2 sample and mark its padding to be ignored."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Store one mean and one standard deviation per selected band."""

        self.mean = mean.float()[:, None, None]
        self.std = std.float()[:, None, None]

    def __call__(self, sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return the normalised image and the mask, with padding set to 0 and 255."""

        sample["image"] = (sample["image"] - self.mean) / self.std
        sample["image"][:, -PADDING:, :] = 0
        sample["image"][:, :, -PADDING:] = 0
        sample["mask"][-PADDING:, :] = IGNORE_INDEX
        sample["mask"][:, -PADDING:] = IGNORE_INDEX
        return {"image": sample["image"], "mask": sample["mask"]}
