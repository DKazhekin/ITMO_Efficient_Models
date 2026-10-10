import numpy as np
import pytest
import torch
import torch.nn.functional as F

from data import RECORD_BYTES, augment, batch_indices, parse_records


def test_parse_records_reads_label_and_channel_planes():
    rec = np.zeros(RECORD_BYTES, dtype=np.uint8)
    rec[0] = 7
    rec[1] = 11  # red, row 0, col 0
    rec[1 + 1024 + 33] = 22  # green, row 1, col 1
    rec[1 + 2048 + 1023] = 33  # blue, row 31, col 31
    images, labels = parse_records(np.concatenate([rec, rec]).tobytes())
    assert images.shape == (2, 3, 32, 32) and labels.tolist() == [7, 7]
    assert images[0, 0, 0, 0] == 11 and images[0, 1, 1, 1] == 22 and images[0, 2, 31, 31] == 33


def test_parse_records_rejects_truncated_input():
    with pytest.raises(ValueError):
        parse_records(bytes(RECORD_BYTES + 1))


def test_batch_indices_fixed_steps_drop_last_and_subset_only():
    subset = np.arange(10, 35)  # 25 examples, batch 10 -> 2 batches per pass, 5 dropped
    batches = list(batch_indices(subset, steps=7, batch_size=10, seed=0))
    assert [s for s, _ in batches] == list(range(1, 8))
    for _, idx in batches:
        assert len(idx) == 10 and len(set(idx.tolist())) == 10
        assert set(idx.tolist()) <= set(subset.tolist())
    # Batches 1-2, 3-4, 5-6 each come from one permutation: no repeats within a pass.
    for k in range(0, 6, 2):
        both = np.concatenate([batches[k][1], batches[k + 1][1]])
        assert len(np.unique(both)) == 20


def test_batch_indices_is_seeded():
    subset = np.arange(100)
    a = [idx for _, idx in batch_indices(subset, 5, 16, seed=1)]
    b = [idx for _, idx in batch_indices(subset, 5, 16, seed=1)]
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_augment_one_crop_offset_per_batch_and_per_image_flips():
    x = torch.randn(64, 3, 32, 32)
    gen = torch.Generator().manual_seed(0)
    out = augment(x, gen)
    assert out.shape == x.shape
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    matches = []
    for dy in range(9):
        for dx in range(9):
            crop = padded[:, :, dy : dy + 32, dx : dx + 32]
            same = torch.isclose(out, crop).flatten(1).all(1)
            flipped = torch.isclose(out, crop.flip(3)).flatten(1).all(1)
            if bool((same | flipped).all()):
                matches.append((dy, dx, int(flipped.sum())))
    assert len(matches) == 1, "every image must come from the same crop offset"
    n_flipped = matches[0][2]
    assert 0 < n_flipped < 64, "flips are drawn per image"
