import torch

from nephos.data import IGNORE_INDEX, PrepareSample


def test_prepare_sample_normalises_and_marks_padding() -> None:
    sample = {
        "image": torch.full((13, 512, 512), 5.0),
        "mask": torch.zeros((512, 512), dtype=torch.int64),
    }
    prepare = PrepareSample(mean=torch.full((13,), 3.0), std=torch.full((13,), 2.0))

    result = prepare(sample)

    assert torch.allclose(
        result["image"][:, :509, :509], torch.full((13, 509, 509), 1.0)
    )
    assert torch.allclose(result["image"][:, 508, 508], torch.ones((13,)))
    assert result["mask"][508, 508] == torch.zeros(
        1,
    )

    assert result["mask"][509, 0] == torch.tensor(IGNORE_INDEX)
    assert result["mask"][0, 509] == torch.tensor(IGNORE_INDEX)
    assert torch.allclose(result["image"][:, 509, 0], torch.zeros((13,)))
    assert torch.allclose(result["image"][:, 0, 509], torch.zeros((13,)))

    assert result["image"].dtype == torch.float32
