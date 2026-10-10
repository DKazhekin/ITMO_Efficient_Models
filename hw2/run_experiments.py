"""Experiment queue for the reproduction of "Deep Learning on a Data Diet" (CIFAR-10, ResNet18).

Stages run in the order given on the command line. A job is skipped when its output exists, so an
interrupted queue resumes where it stopped. A failed job writes its traceback to
results/errors/<job>.txt; the queue moves on to the next job and exits with code 1 at the end.

    python run_experiments.py --stage smoke
    python run_experiments.py --stage scores short_base main curve kirsch compute
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data import load_cifar10, normalize
from models import resnet18_lowres
from scores import grand, input_norm
from train import STEPS_PER_EPOCH, RunConfig, train

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "cifar10"
RESULTS = HERE / "results"
CKPT_DIR = HERE / "checkpoints"

N_TRAIN = 50_000
MAIN_STEPS = 200 * STEPS_PER_EPOCH  # 78,000 steps: the paper's protocol
SHORT_STEPS = 30 * STEPS_PER_EPOCH  # 11,700 steps: compressed protocol of the extra checks
SCORE_EPOCH = 20  # EL2N used for pruning is computed at epoch 20
SCORE_EPOCHS = (1, 5, 10, 20)  # EL2N is stored at these epochs for the stability analysis
N_SCORE_RUNS = 4
RANDOM_SUBSET_SEED = 0
# Paper, appendix B.3: "When evaluating scores, we train new randomly initialized models with
# different seeds from those used to calculate the scores." Scoring uses runs 0..3.
EVAL_RUN = N_SCORE_RUNS
STAGES = ("smoke", "scores", "short_base", "main", "curve", "kirsch", "compute", "grand_ep20")


def model_seed(run: int) -> int:
    return 42 + run * 424242  # authors' META_MODEL_SEED + RUN * SEED_INCR


def data_seed(run: int) -> int:
    return 4242 + run * 424242  # authors' META_TRAIN_SEED + RUN * SEED_INCR


@dataclass
class Job:
    name: str
    run: Callable[[], object]
    done: Callable[[], bool]


_DATA: dict[str, dict[str, torch.Tensor]] = {}


def get_data(device: torch.device) -> dict[str, torch.Tensor]:
    key = str(device)
    if key not in _DATA:
        raw = load_cifar10(DATA_DIR)
        _DATA[key] = {
            "x_train": normalize(raw["x_train"], device),
            "y_train": torch.from_numpy(raw["y_train"]).to(device),
            "x_test": normalize(raw["x_test"], device),
            "y_test": torch.from_numpy(raw["y_test"]).to(device),
        }
    return _DATA[key]


@dataclass
class Context:
    root: Path
    device: torch.device
    amp: bool

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def scores(self) -> Path:
        return self.root / "scores"

    @property
    def data(self) -> dict[str, torch.Tensor]:
        return get_data(self.device)

    def score_file(self, method: str) -> Path:
        files = {
            "el2n": self.scores / f"el2n_mean_step{SCORE_EPOCH * STEPS_PER_EPOCH}.npy",
            "grand_init": self.scores / "grand_init_mean.npy",
            "input_norm": self.scores / "input_norm.npy",
        }
        return files[method]


def train_job(ctx: Context, cfg: RunConfig) -> Job:
    out = ctx.runs / cfg.run_id
    return Job(
        cfg.run_id,
        lambda: train(cfg, ctx.data, out, ctx.scores, CKPT_DIR, ctx.amp),
        lambda: (out / "final.json").exists(),
    )


def full_cfg(prefix: str, steps: int, suffix: str = "") -> RunConfig:
    return RunConfig(
        f"{prefix}_full{suffix}",
        subset="full",
        steps=steps,
        model_seed=model_seed(EVAL_RUN),
        data_seed=data_seed(EVAL_RUN),
    )


def subset_cfg(
    ctx: Context, prefix: str, method: str, pruned_pct: int, steps: int, suffix: str = ""
):
    """Train EVAL_RUN (same init and batch order as the full run) on a pruned subset."""
    keep = round(N_TRAIN * (100 - pruned_pct) / 100)
    common = dict(steps=steps, model_seed=model_seed(EVAL_RUN), data_seed=data_seed(EVAL_RUN))
    run_id = f"{prefix}_{method}_p{pruned_pct}{suffix}"
    if method == "random":
        return RunConfig(
            run_id, subset="random", keep=keep, subset_seed=RANDOM_SUBSET_SEED, **common
        )
    score_file = ctx.score_file(method).relative_to(HERE).as_posix()
    return RunConfig(run_id, subset="max", keep=keep, score_file=score_file, **common)


def average_el2n(ctx: Context) -> None:
    for epoch in SCORE_EPOCHS:
        step = epoch * STEPS_PER_EPOCH
        paths = [ctx.scores / f"el2n_score_r{r}_step{step}.npy" for r in range(N_SCORE_RUNS)]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing EL2N files: {missing}")
        np.save(
            ctx.scores / f"el2n_mean_step{step}.npy", np.mean([np.load(p) for p in paths], axis=0)
        )


def save_input_norm(ctx: Context) -> None:
    ctx.scores.mkdir(parents=True, exist_ok=True)
    np.save(ctx.score_file("input_norm"), input_norm(ctx.data["x_train"]))


def grand_scores(ctx: Context, tag: str, load_ckpt: Callable[[int], dict | None]) -> None:
    """GraNd for the N_SCORE_RUNS models (at init or from checkpoints), then their mean."""
    ctx.scores.mkdir(parents=True, exist_ok=True)
    per_run = []
    for r in range(N_SCORE_RUNS):
        path = ctx.scores / f"grand_{tag}_r{r}.npy"
        if not path.exists():
            model = resnet18_lowres(model_seed(r))
            state = load_ckpt(r)
            if state is not None:
                model.load_state_dict(state)
            model = model.to(ctx.device)
            t = time.perf_counter()
            np.save(path, grand(model, ctx.data["x_train"], ctx.data["y_train"]))
            print(f"[grand_{tag}] run {r}: {(time.perf_counter() - t) / 60:.1f}m", flush=True)
        per_run.append(np.load(path))
    np.save(ctx.scores / f"grand_{tag}_mean.npy", np.mean(per_run, axis=0))


def smoke_jobs(ctx: Context) -> list[Job]:
    """Short end-to-end check on real data: training, EL2N, both subset modes, GraNd timing."""
    score_rel = (ctx.scores / "el2n_smoke_full_step200.npy").relative_to(HERE).as_posix()
    cfgs = [
        RunConfig("smoke_full", steps=200, eval_every=100, score_steps=(100, 200)),
        RunConfig(
            "smoke_max", subset="max", keep=2000, score_file=score_rel, steps=50, eval_every=50
        ),
        RunConfig("smoke_random", subset="random", keep=2000, steps=50, eval_every=50),
    ]
    jobs = [train_job(ctx, cfg) for cfg in cfgs]

    def grand_timing() -> None:
        model = resnet18_lowres(model_seed(0)).to(ctx.device)
        x, y = ctx.data["x_train"][:256], ctx.data["y_train"][:256]
        t = time.perf_counter()
        scores = grand(model, x, y)
        per_s = len(scores) / (time.perf_counter() - t)
        if not np.all(np.isfinite(scores)):
            raise RuntimeError("non-finite GraNd scores")
        out = {"grand_examples_per_s": per_s, "grand_minutes_per_50k": N_TRAIN / per_s / 60}
        (ctx.root / "grand_timing.json").write_text(json.dumps(out, indent=2))
        print(f"[smoke] GraNd {per_s:.0f} examples/s", flush=True)

    jobs.append(
        Job("grand_timing", grand_timing, lambda: (ctx.root / "grand_timing.json").exists())
    )
    return jobs


def stage_jobs(ctx: Context, stage: str) -> list[Job]:
    if stage == "smoke":
        return smoke_jobs(ctx)
    if stage == "scores":
        jobs = [
            train_job(
                ctx,
                RunConfig(
                    f"score_r{r}",
                    steps=SCORE_EPOCH * STEPS_PER_EPOCH,
                    schedule_steps=MAIN_STEPS,  # the first 20 epochs of the paper's schedule: LR 0.1
                    model_seed=model_seed(r),
                    data_seed=data_seed(r),
                    score_steps=tuple(e * STEPS_PER_EPOCH for e in SCORE_EPOCHS),
                    save_steps=(SCORE_EPOCH * STEPS_PER_EPOCH,),
                ),
            )
            for r in range(N_SCORE_RUNS)
        ]
        jobs.append(
            Job("el2n_mean", lambda: average_el2n(ctx), lambda: ctx.score_file("el2n").exists())
        )
        jobs.append(
            Job(
                "input_norm",
                lambda: save_input_norm(ctx),
                lambda: ctx.score_file("input_norm").exists(),
            )
        )
        return jobs
    if stage == "short_base":
        cfgs = [
            full_cfg("short", SHORT_STEPS),
            subset_cfg(ctx, "short", "random", 50, SHORT_STEPS),
            subset_cfg(ctx, "short", "el2n", 50, SHORT_STEPS),
        ]
        return [train_job(ctx, c) for c in cfgs]
    if stage == "main":
        cfgs = [
            subset_cfg(ctx, "main", "el2n", 50, MAIN_STEPS),
            subset_cfg(ctx, "main", "random", 50, MAIN_STEPS),
            full_cfg("main", MAIN_STEPS),
        ]
        return [train_job(ctx, c) for c in cfgs]
    if stage == "curve":
        cfgs = [
            subset_cfg(ctx, "short", m, p, SHORT_STEPS)
            for p in (30, 70)
            for m in ("random", "el2n")
        ]
        return [train_job(ctx, c) for c in cfgs]
    if stage == "kirsch":
        return [
            Job(
                "grand_init",
                lambda: grand_scores(ctx, "init", lambda r: None),
                lambda: ctx.score_file("grand_init").exists(),
            ),
            Job(
                "input_norm",
                lambda: save_input_norm(ctx),
                lambda: ctx.score_file("input_norm").exists(),
            ),
            train_job(ctx, subset_cfg(ctx, "short", "grand_init", 50, SHORT_STEPS)),
            train_job(ctx, subset_cfg(ctx, "short", "input_norm", 50, SHORT_STEPS)),
        ]
    if stage == "compute":
        half = SHORT_STEPS // 2  # 30 epochs over 25,000 examples
        cfgs = [subset_cfg(ctx, "short", m, 50, half, suffix="_half") for m in ("el2n", "random")]
        # Compute-matched baseline: the full dataset for the same number of steps.
        cfgs.append(full_cfg("short", half, suffix="_half"))
        return [train_job(ctx, c) for c in cfgs]
    if stage == "grand_ep20":
        step = SCORE_EPOCH * STEPS_PER_EPOCH

        def load(r: int) -> dict:
            return torch.load(CKPT_DIR / f"score_r{r}_step{step}.pt", map_location="cpu")

        return [
            Job(
                "grand_ep20",
                lambda: grand_scores(ctx, f"step{step}", load),
                lambda: (ctx.scores / f"grand_step{step}_mean.npy").exists(),
            )
        ]
    raise ValueError(f"unknown stage {stage!r}")


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_hardware(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    return platform.processor()


def record_meta(root: Path, device: torch.device, stages: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "meta.json"
    history = json.loads(path.read_text()) if path.exists() else []
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout.strip()
    # hw2/ may be uncommitted while the queue runs, so the commit alone does not pin the code.
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(HERE.glob("*.py"))
    }
    history.append(
        {
            "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "stages": stages,
            "device": str(device),
            "hardware": describe_hardware(device),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git_commit": commit,
            "source_sha256": sources,
        }
    )
    path.write_text(json.dumps(history, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--stage", nargs="+", required=True, choices=STAGES)
    parser.add_argument("--device", default=None, help="mps | cuda | cpu (default: best available)")
    parser.add_argument("--amp", action="store_true", help="float16 autocast, CUDA only")
    parser.add_argument("--force", action="store_true", help="rerun jobs whose output exists")
    args = parser.parse_args()

    device = pick_device(args.device)
    failed = []
    for stage in args.stage:
        root = RESULTS / "smoke" if stage == "smoke" else RESULTS
        record_meta(root, device, [stage])
        ctx = Context(root, device, args.amp)
        print(f"=== stage {stage} ===", flush=True)
        for job in stage_jobs(ctx, stage):
            if job.done() and not args.force:
                print(f"--- {job.name}: done, skipping", flush=True)
                continue
            print(f"--- {job.name}: start", flush=True)
            try:
                job.run()
            except Exception:
                tb = traceback.format_exc()
                errors = root / "errors"
                errors.mkdir(parents=True, exist_ok=True)
                (errors / f"{job.name}.txt").write_text(tb)
                print(f"--- {job.name}: FAILED\n{tb}", file=sys.stderr, flush=True)
                print(f"--- {job.name}: FAILED (see {errors / job.name}.txt)", flush=True)
                failed.append(f"{stage}/{job.name}")
        print(f"=== stage {stage} finished ===", flush=True)
    if failed:
        print("QUEUE FAILED: " + ", ".join(failed), flush=True)
        sys.exit(1)
    print("QUEUE DONE", flush=True)


if __name__ == "__main__":
    main()
