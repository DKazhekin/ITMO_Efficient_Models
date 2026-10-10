import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from scores import el2n, grand, input_norm, select


def tiny_net() -> nn.Module:
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1, bias=False),
        nn.BatchNorm2d(4),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 10),
    )
    # Non-trivial running statistics so that eval mode differs from train mode.
    net[1].running_mean.uniform_(-0.5, 0.5)
    net[1].running_var.uniform_(0.5, 2.0)
    return net


def test_el2n_matches_manual_formula():
    net = tiny_net()
    x = torch.randn(7, 3, 8, 8)
    y = torch.randint(0, 10, (7,))
    got = el2n(net, x, y, batch_size=3)
    net.eval()
    with torch.no_grad():
        p = F.softmax(net(x), dim=1).numpy()
    onehot = np.eye(10)[y.numpy()]
    expected = np.sqrt(((p - onehot) ** 2).sum(axis=1))
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_el2n_restores_training_mode():
    net = tiny_net().train()
    el2n(net, torch.randn(2, 3, 8, 8), torch.tensor([1, 2]))
    assert net.training


def test_grand_matches_per_example_loop():
    net = tiny_net()
    x = torch.randn(5, 3, 8, 8)
    y = torch.randint(0, 10, (5,))
    got = grand(net, x, y, chunk=2)
    net.eval()
    expected = []
    for i in range(len(x)):
        net.zero_grad()
        F.cross_entropy(net(x[i : i + 1]), y[i : i + 1]).backward()
        sq = sum(p.grad.pow(2).sum() for p in net.parameters())
        expected.append(float(sq.sqrt()))
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-6)


def test_input_norm():
    x = torch.zeros(2, 3, 2, 2)
    x[1, 0, 0, 0] = 3.0
    x[1, 2, 1, 1] = 4.0
    np.testing.assert_allclose(input_norm(x), [0.0, 5.0])


def test_select_max_keeps_highest_scores():
    scores = np.array([0.5, 0.1, 0.9, 0.3, 0.7])
    np.testing.assert_array_equal(select(scores, 2, "max", seed=0, n=5), [2, 4])


def test_select_random_is_seeded_sorted_and_unique():
    a = select(None, 100, "random", seed=3, n=1000)
    b = select(None, 100, "random", seed=3, n=1000)
    np.testing.assert_array_equal(a, b)
    assert len(np.unique(a)) == 100
    assert np.all(np.diff(a) > 0)
    assert not np.array_equal(a, select(None, 100, "random", seed=4, n=1000))


def test_select_rejects_bad_input():
    with pytest.raises(ValueError):
        select(np.array([0.1, np.nan]), 1, "max", seed=0, n=2)
    with pytest.raises(ValueError):
        select(np.zeros(3), 1, "max", seed=0, n=4)
    with pytest.raises(ValueError):
        select(None, 5, "random", seed=0, n=4)
    with pytest.raises(ValueError):
        select(None, 1, "min", seed=0, n=4)
