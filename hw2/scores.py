"""Per-example scores and subset selection (authors' data_diet/scores.py and data.py).

EL2N: L2 norm of softmax(f(x)) - onehot(y), model in eval mode, un-augmented images.
GraNd: L2 norm of the per-example gradient of the cross-entropy loss w.r.t. all parameters,
model in eval mode (the authors score with get_apply_fn_test, i.e. BatchNorm running statistics).
Scores are averaged over independent runs by the caller.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.func import functional_call, grad, vmap


@torch.no_grad()
def el2n(
    model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1000
) -> np.ndarray:
    was_training = model.training
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        probs = F.softmax(model(x[i : i + batch_size]), dim=1)
        onehot = F.one_hot(y[i : i + batch_size], probs.shape[1]).to(probs.dtype)
        out.append(torch.linalg.vector_norm(probs - onehot, dim=1).cpu())
    model.train(was_training)
    return torch.cat(out).numpy()


def grand(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, chunk: int = 32) -> np.ndarray:
    was_training = model.training
    model.eval()
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def loss_one(p, xi, yi):
        logits = functional_call(model, (p, buffers), (xi.unsqueeze(0),))
        return F.cross_entropy(logits, yi.unsqueeze(0))

    per_example_grad = vmap(grad(loss_one), in_dims=(None, 0, 0))
    out = []
    for i in range(0, len(x), chunk):
        grads = per_example_grad(params, x[i : i + chunk], y[i : i + chunk])
        per_param = [g.reshape(g.shape[0], -1).pow(2).sum(dim=1) for g in grads.values()]
        out.append(torch.stack(per_param).sum(dim=0).sqrt().detach().cpu())
    model.train(was_training)
    return torch.cat(out).numpy()


def input_norm(x: torch.Tensor) -> np.ndarray:
    """L2 norm of each normalized input image (Kirsch, 2023: GraNd at init tracks it)."""
    return torch.linalg.vector_norm(x.reshape(len(x), -1), dim=1).cpu().numpy()


def select(scores: np.ndarray | None, keep: int, mode: str, seed: int, n: int) -> np.ndarray:
    """Indices of the kept examples, sorted.

    mode="max": the `keep` highest scores (authors' keep_max_scores: scores.argsort()[-size:]).
    mode="random": uniform subset (authors' subset_train_idxs_randomly with RandomState(seed)).
    """
    if not 0 < keep <= n:
        raise ValueError(f"keep={keep} must be in (0, {n}]")
    if mode == "max":
        if scores is None or len(scores) != n:
            raise ValueError("mode='max' needs one score per training example")
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores contain NaN or inf")
        idx = np.argsort(scores, kind="stable")[-keep:]
    elif mode == "random":
        idx = np.random.RandomState(seed).choice(n, keep, replace=False)
    else:
        raise ValueError(f"unknown selection mode {mode!r}")
    return np.sort(idx).astype(np.int64)


def spearman_matrix(score_sets: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    names = list(score_sets)
    mat = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            rho = spearmanr(score_sets[names[i]], score_sets[names[j]]).statistic
            mat[i, j] = mat[j, i] = rho
    return names, mat
