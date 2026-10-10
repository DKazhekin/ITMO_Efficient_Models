"""One training run with the authors' protocol (data_diet/train.py and scripts/run_*.py).

SGD with Nesterov momentum 0.9, weight decay 5e-4 added to the gradient of every parameter
(flax.optim.Momentum), batch 128, base LR 0.1 multiplied by 0.2 after 30%, 60% and 80% of the
schedule (epochs 60/120/160 of 200). A pruned subset is trained for the same number of steps as the
full dataset ("we keep the number of iterations and schedule fixed for different pruning levels").
"""

import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import NUM_CLASSES, augment, batch_indices
from models import resnet18_lowres
from scores import el2n, select

STEPS_PER_EPOCH = 390  # authors' EP_STEPS = 50_000 // 128
HERE = Path(__file__).resolve().parent  # relative score_file paths are resolved against it


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    subset: str = "full"  # "full" | "random" | "max" (keep the highest scores from score_file)
    keep: int | None = None
    score_file: str | None = None
    subset_seed: int = 0
    steps: int = 200 * STEPS_PER_EPOCH
    schedule_steps: int | None = None  # length the LR schedule is defined over; None means steps
    decay_fracs: tuple[float, ...] = (0.3, 0.6, 0.8)
    decay_factor: float = 0.2
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    batch_size: int = 128
    eval_every: int = STEPS_PER_EPOCH
    model_seed: int = 42
    data_seed: int = 4242
    score_steps: tuple[int, ...] = ()
    save_steps: tuple[int, ...] = ()


def decay_boundaries(cfg: RunConfig) -> list[int]:
    total = cfg.schedule_steps or cfg.steps
    return [round(frac * total) for frac in cfg.decay_fracs]


def lr_at(step: int, base_lr: float, boundaries: list[int], factor: float) -> float:
    """Flax stepped schedule as used by the authors: base * factor**#{b : b < step}, step from 1."""
    return base_lr * factor ** sum(1 for b in boundaries if b < step)


def make_subset(cfg: RunConfig, n: int) -> np.ndarray:
    if cfg.subset == "full":
        if cfg.keep not in (None, n):
            raise ValueError(f"subset='full' with keep={cfg.keep}")
        return np.arange(n, dtype=np.int64)
    if cfg.keep is None:
        raise ValueError(f"subset={cfg.subset!r} needs keep")
    if cfg.subset == "random":
        return select(None, cfg.keep, "random", cfg.subset_seed, n)
    if cfg.subset == "max":
        if cfg.score_file is None:
            raise ValueError("subset='max' needs score_file")
        path = Path(cfg.score_file)
        scores = np.load(path if path.is_absolute() else HERE / path)
        return select(scores, cfg.keep, "max", cfg.subset_seed, n)
    raise ValueError(f"unknown subset {cfg.subset!r}")


@torch.no_grad()
def evaluate(model, x, y, batch_size: int = 1000) -> tuple[float, float]:
    model.eval()
    loss_sum = torch.zeros((), device=x.device)
    correct = torch.zeros((), device=x.device, dtype=torch.long)
    for i in range(0, len(x), batch_size):
        logits = model(x[i : i + batch_size])
        loss_sum += F.cross_entropy(logits, y[i : i + batch_size], reduction="sum")
        correct += (logits.argmax(dim=1) == y[i : i + batch_size]).sum()
    model.train()
    return loss_sum.item() / len(x), correct.item() / len(x)


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def train(
    cfg: RunConfig,
    data: dict[str, torch.Tensor],
    out_dir: Path,
    scores_dir: Path,
    ckpt_dir: Path,
    amp: bool = False,
) -> dict:
    """Train one model; write log.csv, subset.npy and, last, final.json (the completion marker)."""
    if cfg.steps < 1:
        raise ValueError(f"steps={cfg.steps} must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_test, y_test = (
        data["x_train"],
        data["y_train"],
        data["x_test"],
        data["y_test"],
    )
    device = x_train.device
    use_amp = amp and device.type == "cuda"

    subset = make_subset(cfg, len(x_train))
    np.save(out_dir / "subset.npy", subset)
    class_counts = np.bincount(y_train.cpu().numpy()[subset], minlength=NUM_CLASSES)

    model = resnet18_lowres(cfg.model_seed).to(device)
    opt = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        nesterov=True,
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    boundaries = decay_boundaries(cfg)
    aug_gen = torch.Generator().manual_seed(cfg.data_seed + 1)
    if cfg.score_steps:
        scores_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_steps:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "log.csv"
    columns = [
        "step",
        "epoch",
        "lr",
        "train_loss",
        "train_acc",
        "test_loss",
        "test_acc",
        "elapsed_s",
    ]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(columns)

    print(
        f"[{cfg.run_id}] start: subset={cfg.subset} n={len(subset)} steps={cfg.steps} "
        f"decays at {boundaries} device={device}",
        flush=True,
    )
    t0 = time.perf_counter()
    running = torch.zeros(2, device=device)  # summed loss, correct count since the last eval
    seen = 0
    test_loss = test_acc = float("nan")
    last_eval_step = 0
    model.train()
    for step, idx in batch_indices(subset, cfg.steps, cfg.batch_size, cfg.data_seed):
        lr = lr_at(step, cfg.lr, boundaries, cfg.decay_factor)
        for group in opt.param_groups:
            group["lr"] = lr
        idx_t = torch.from_numpy(idx).to(device)
        xb = augment(x_train[idx_t], aug_gen)
        yb = y_train[idx_t]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        running[0] += loss.detach().float() * len(idx)
        running[1] += (logits.detach().argmax(dim=1) == yb).sum()
        seen += len(idx)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            train_loss, train_correct = running.tolist()
            train_loss, train_acc = train_loss / seen, train_correct / seen
            if not math.isfinite(train_loss):
                raise RuntimeError(f"[{cfg.run_id}] non-finite training loss at step {step}")
            test_loss, test_acc = evaluate(model, x_test, y_test)
            elapsed = time.perf_counter() - t0
            row = [
                step,
                step / STEPS_PER_EPOCH,
                lr,
                train_loss,
                train_acc,
                test_loss,
                test_acc,
                elapsed,
            ]
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow(row)
            eta_min = elapsed / step * (cfg.steps - step) / 60
            print(
                f"[{cfg.run_id}] step {step}/{cfg.steps} lr {lr:.4g} train_acc {train_acc:.4f} "
                f"test_acc {test_acc:.4f} elapsed {elapsed / 60:.1f}m eta {eta_min:.1f}m",
                flush=True,
            )
            running.zero_()
            seen = 0
            last_eval_step = step
        if step in cfg.score_steps:
            np.save(scores_dir / f"el2n_{cfg.run_id}_step{step}.npy", el2n(model, x_train, y_train))
        if step in cfg.save_steps:
            torch.save(model.state_dict(), ckpt_dir / f"{cfg.run_id}_step{step}.pt")

    if last_eval_step != cfg.steps:
        raise RuntimeError(
            f"[{cfg.run_id}] last evaluation at step {last_eval_step}, not {cfg.steps}"
        )
    elapsed = time.perf_counter() - t0
    final = {
        "config": asdict(cfg),
        "subset_size": int(len(subset)),
        "class_counts": class_counts.tolist(),
        "decay_boundaries": boundaries,
        "final_test_loss": test_loss,
        "final_test_acc": test_acc,
        "elapsed_s": elapsed,
        "train_img_per_s": cfg.steps * cfg.batch_size / elapsed,
        "device": str(device),
        "amp": use_amp,
    }
    _write_json(out_dir / "final.json", final)
    print(f"[{cfg.run_id}] done: test_acc {test_acc:.4f} in {elapsed / 60:.1f}m", flush=True)
    return final
