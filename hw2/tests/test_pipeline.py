import json
from pathlib import Path

import numpy as np
import torch

import run_experiments as rx
import train as tr
from train import RunConfig, train


def synthetic_data(n_train: int = 256, n_test: int = 64) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "x_train": torch.randn(n_train, 3, 32, 32, generator=g),
        "y_train": torch.randint(0, 10, (n_train,), generator=g),
        "x_test": torch.randn(n_test, 3, 32, 32, generator=g),
        "y_test": torch.randint(0, 10, (n_test,), generator=g),
    }


def test_train_writes_log_scores_checkpoint_and_final(tmp_path):
    cfg = RunConfig("unit", steps=4, eval_every=2, batch_size=32, score_steps=(4,), save_steps=(4,))
    train(cfg, synthetic_data(), tmp_path / "run", tmp_path / "scores", tmp_path / "ckpt")
    final = json.loads((tmp_path / "run" / "final.json").read_text())
    assert final["subset_size"] == 256 and final["config"]["steps"] == 4
    assert np.isfinite(final["final_test_acc"])
    log = (tmp_path / "run" / "log.csv").read_text().strip().splitlines()
    assert len(log) == 3  # header and evaluations at steps 2 and 4
    scores = np.load(tmp_path / "scores" / "el2n_unit_step4.npy")
    assert scores.shape == (256,) and np.all(np.isfinite(scores))
    assert (tmp_path / "ckpt" / "unit_step4.pt").exists()


def test_stage_wiring_score_files_paths_and_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "HERE", tmp_path)
    monkeypatch.setattr(tr, "HERE", tmp_path)
    ctx = rx.Context(tmp_path / "results", torch.device("cpu"), False)
    ctx.scores.mkdir(parents=True)

    # Scoring jobs are named score_r{r}; train() writes el2n_{run_id}_step{step}.npy.
    names = [job.name for job in rx.stage_jobs(ctx, "scores") if job.name.startswith("score_r")]
    assert names == [f"score_r{r}" for r in range(rx.N_SCORE_RUNS)]
    rng = np.random.default_rng(0)
    per_run = {}
    for r in range(rx.N_SCORE_RUNS):
        for epoch in rx.SCORE_EPOCHS:
            values = rng.random(rx.N_TRAIN)
            np.save(ctx.scores / f"el2n_score_r{r}_step{epoch * tr.STEPS_PER_EPOCH}.npy", values)
            per_run[(r, epoch)] = values
    rx.average_el2n(ctx)
    expected = np.mean([per_run[(r, rx.SCORE_EPOCH)] for r in range(rx.N_SCORE_RUNS)], axis=0)
    np.testing.assert_allclose(np.load(ctx.score_file("el2n")), expected)

    # Pruned runs reach the averaged file through a path relative to hw2/.
    cfg = rx.subset_cfg(ctx, "main", "el2n", 50, rx.MAIN_STEPS)
    assert not Path(cfg.score_file).is_absolute()
    assert tmp_path / cfg.score_file == ctx.score_file("el2n")
    kept = tr.make_subset(cfg, rx.N_TRAIN)
    np.testing.assert_array_equal(kept, np.sort(np.argsort(expected, kind="stable")[-25_000:]))

    # Evaluation networks use seeds that no scoring run used (paper, appendix B.3).
    scoring_seeds = {rx.model_seed(r) for r in range(rx.N_SCORE_RUNS)}
    for c in (
        cfg,
        rx.full_cfg("main", rx.MAIN_STEPS),
        rx.subset_cfg(ctx, "short", "random", 30, 100),
    ):
        assert c.model_seed not in scoring_seeds
