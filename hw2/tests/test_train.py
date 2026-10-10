import numpy as np
import pytest
import torch

from models import resnet18_lowres
from train import RunConfig, decay_boundaries, lr_at, make_subset


def test_paper_schedule_boundaries_and_values():
    cfg = RunConfig("x", steps=78_000)
    b = decay_boundaries(cfg)
    assert b == [23_400, 46_800, 62_400]  # epochs 60/120/160 x 390 steps
    assert lr_at(1, 0.1, b, 0.2) == pytest.approx(0.1)
    assert lr_at(23_400, 0.1, b, 0.2) == pytest.approx(0.1)
    assert lr_at(23_401, 0.1, b, 0.2) == pytest.approx(0.02)
    assert lr_at(62_401, 0.1, b, 0.2) == pytest.approx(0.1 * 0.2**3)


def test_compressed_and_scoring_schedules():
    assert decay_boundaries(RunConfig("x", steps=11_700)) == [3_510, 7_020, 9_360]
    assert decay_boundaries(RunConfig("x", steps=5_850)) == [1_755, 3_510, 4_680]
    # Scoring runs stop at epoch 20 of the paper's schedule, so LR stays at 0.1.
    b = decay_boundaries(RunConfig("x", steps=7_800, schedule_steps=78_000))
    assert all(lr_at(t, 0.1, b, 0.2) == pytest.approx(0.1) for t in (1, 7_800))


def test_make_subset_modes(tmp_path):
    scores = np.arange(100, dtype=np.float32)
    np.save(tmp_path / "s.npy", scores)
    full = make_subset(RunConfig("f"), 100)
    np.testing.assert_array_equal(full, np.arange(100))
    top = make_subset(
        RunConfig("m", subset="max", keep=10, score_file=str(tmp_path / "s.npy")), 100
    )
    np.testing.assert_array_equal(top, np.arange(90, 100))
    rnd = make_subset(RunConfig("r", subset="random", keep=10, subset_seed=1), 100)
    assert len(np.unique(rnd)) == 10
    with pytest.raises(ValueError):
        make_subset(RunConfig("bad", subset="random"), 100)


def test_resnet18_lowres_shape_params_and_seeded_init():
    a, b = resnet18_lowres(seed=1), resnet18_lowres(seed=1)
    assert torch.equal(a.stem[0].weight, b.stem[0].weight)
    assert not torch.equal(a.stem[0].weight, resnet18_lowres(seed=2).stem[0].weight)
    n_params = sum(p.numel() for p in a.parameters())
    assert n_params == 11_173_962  # ResNet18 with a 3x3 stem and a 10-way head
    out = a.eval()(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)
    # lecun_normal truncated at two standard deviations
    w = a.blocks[0].conv1.weight
    std = (1 / w[0].numel()) ** 0.5 / 0.87962566103423978
    assert float(w.detach().abs().max()) <= 2 * std + 1e-6
