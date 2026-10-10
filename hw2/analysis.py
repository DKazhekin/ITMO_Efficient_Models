"""Tables and figures for the report and slides, built from results/ only.

    python analysis.py

Writes results/summary.csv, results/summary.md, results/score_stability.csv and
results/figures/*.png. A figure whose inputs are missing is reported and skipped.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import load_cifar10  # noqa: E402
from scores import spearman_matrix  # noqa: E402
from train import STEPS_PER_EPOCH  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUNS = RESULTS / "runs"
SCORES = RESULTS / "scores"
FIGURES = RESULTS / "figures"
N_TRAIN = 50_000
BATCH = 128

# Light chart chrome and categorical slots (validated: blue, orange, aqua, yellow).
SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
COLOR = {
    "el2n": "#2a78d6",
    "random": "#eb6834",
    "grand_init": "#1baf7a",
    "input_norm": "#eda100",
    "full": INK2,
}
LABEL = {
    "full": "Полная выборка",
    "random": "Случайные",
    "el2n": "EL2N",
    "grand_init": "GraNd на инициализации",
    "input_norm": "Норма входа",
}
CLASSES = [
    "самолёт",
    "автомобиль",
    "птица",
    "кошка",
    "олень",
    "собака",
    "лягушка",
    "лошадь",
    "корабль",
    "грузовик",
]

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2,
        "font.size": 10,
    }
)


def parse_run_id(run_id: str) -> dict:
    protocol = run_id.split("_")[0]
    if run_id.endswith("_half"):
        protocol += "_half"
    m = re.search(r"_p(\d+)", run_id)
    if run_id.removesuffix("_half") in ("main_full", "short_full"):
        method, pruned = "full", 0
    elif m:
        method = run_id[len(run_id.split("_")[0]) + 1 : m.start()]
        pruned = int(m.group(1))
    else:
        return {"protocol": protocol, "method": None, "pruned_pct": None}
    return {"protocol": protocol, "method": method, "pruned_pct": pruned}


def load_runs() -> pd.DataFrame:
    rows = []
    for final_path in sorted(RUNS.glob("*/final.json")):
        final = json.loads(final_path.read_text())
        run_id = final["config"]["run_id"]
        info = parse_run_id(run_id)
        if info["method"] is None:  # scoring runs
            continue
        rows.append(
            {
                "run_id": run_id,
                **info,
                "kept": final["subset_size"],
                "steps": final["config"]["steps"],
                # full passes over the subset: the incomplete last batch of each pass is dropped
                "epochs_over_subset": final["config"]["steps"] / (final["subset_size"] // BATCH),
                "examples_processed_m": final["config"]["steps"] * BATCH / 1e6,
                "final_test_acc": final["final_test_acc"],
                "elapsed_min": final["elapsed_s"] / 60,
                "train_img_per_s": final["train_img_per_s"],
            }
        )
    return pd.DataFrame(rows)


def load_log(run_id: str) -> pd.DataFrame | None:
    path = RUNS / run_id / "log.csv"
    return pd.read_csv(path) if path.exists() else None


def ru(x: float, digits: int = 2) -> str:
    """Number with a decimal comma, as in the Russian report."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def comma_ticks(fig) -> None:
    """Decimal commas on numeric axes; categorical tick labels are left as set."""
    fmt = ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ticker.ScalarFormatter):
                axis.set_major_formatter(fmt)


def save(fig, name: str) -> None:
    comma_ticks(fig)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {name}")


def skip(name: str, missing) -> None:
    print(f"skip {name}: missing {missing}")


def fig_main_curves(df: pd.DataFrame) -> None:
    ids = ["main_full", "main_random_p50", "main_el2n_p50"]
    logs = {i: load_log(i) for i in ids}
    if any(v is None for v in logs.values()):
        return skip("fig_main_curves.png", [i for i, v in logs.items() if v is None])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    final_acc = df.set_index("run_id")["final_test_acc"]
    for run_id, log in logs.items():
        method = parse_run_id(run_id)["method"]
        label = f"{LABEL[method]} — {ru(100 * final_acc[run_id])}% в конце"
        ax.plot(log["epoch"], 100 * log["test_acc"], color=COLOR[method], label=label)
    for epoch in (60, 120, 160):
        ax.axvline(epoch, color=AXIS, linewidth=0.8, linestyle=":")
    ax.set_ylim(80, 97)
    ax.set_xlabel("Эпохи полной выборки (шаг / 390)")
    ax.set_ylabel("Точность на тесте, %")
    ax.set_title("Протокол статьи: 78 000 шагов, ResNet18, CIFAR-10")
    ax.legend(loc="lower right")
    save(fig, "fig_main_curves.png")


def fig_pruning_curve(df: pd.DataFrame) -> None:
    short = df[df.protocol == "short"]
    full = short[short.method == "full"]
    if full.empty:
        return skip("fig_pruning_curve.png", "short_full")
    full_acc = 100 * full.final_test_acc.iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(full_acc, color=COLOR["full"], linewidth=1.2, linestyle="--")
    ax.annotate(
        f"{LABEL['full']}: {ru(full_acc)}%",
        (70, full_acc),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        color=INK2,
        fontsize=9,
    )
    for method in ("random", "el2n"):
        part = short[short.method == method].sort_values("pruned_pct")
        if part.empty:
            continue
        x = [0, *part.pruned_pct.tolist()]
        y = [full_acc, *(100 * part.final_test_acc).tolist()]
        ax.plot(x, y, color=COLOR[method], marker="o", markersize=8, label=LABEL[method])
        ax.annotate(
            LABEL[method],
            (x[-1], y[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=INK2,
        )
    ax.set_xticks([0, 30, 50, 70])
    ax.set_xlabel("Доля отсечённых примеров, %")
    ax.set_ylabel("Точность на тесте, %")
    ax.set_title("Сжатый протокол: 11 700 шагов при любой доле отсечения")
    ax.legend(loc="lower left")
    save(fig, "fig_pruning_curve.png")


def fig_kirsch(df: pd.DataFrame) -> None:
    short = df[(df.protocol == "short") & (df.pruned_pct.isin([0, 50]))].set_index("method")
    methods = ["random", "el2n", "grand_init", "input_norm"]
    missing = [m for m in ["full", *methods] if m not in short.index]
    if missing:
        return skip("fig_kirsch.png", missing)
    full_acc = 100 * short.loc["full", "final_test_acc"]
    accs = [100 * short.loc[m, "final_test_acc"] for m in methods]
    # Dot plot, not bars: the axis does not start at zero.
    fig, ax = plt.subplots(figsize=(8, 3.6))
    rows = list(range(len(methods)))[::-1]
    for row, method, acc in zip(rows, methods, accs):
        ax.scatter(acc, row, s=110, color=COLOR[method], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(
            f"{ru(acc)}%",
            (acc, row),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    ax.axvline(full_acc, color=COLOR["full"], linewidth=1.2, linestyle="--")
    ax.annotate(
        f"{LABEL['full']}: {ru(full_acc)}%",
        (full_acc, rows[0] + 0.45),
        xytext=(-4, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=INK2,
        fontsize=9,
    )
    ax.set_yticks(rows, [LABEL[m] for m in methods])
    ax.set_ylim(-0.6, len(methods) - 0.2)
    ax.set_xlim(np.floor(min(accs)) - 0.5, np.ceil(max(accs + [full_acc])) + 0.5)
    ax.set_xlabel("Точность на тесте, %")
    ax.set_title("Отсечение 50% по разным оценкам, сжатый протокол (11 700 шагов)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_kirsch.png")


def fig_compute(df: pd.DataFrame) -> None:
    short = df[df.protocol.isin(["short", "short_half"]) & df.pruned_pct.isin([0, 50])]
    short = short[short.method.isin(["full", "random", "el2n"])]
    if short.protocol.nunique() < 2:
        return skip("fig_compute.png", "short_half runs")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in ("full", "random", "el2n"):
        part = short[short.method == method].sort_values("examples_processed_m")
        if part.empty:
            continue
        ax.plot(
            part.examples_processed_m,
            100 * part.final_test_acc,
            color=COLOR[method],
            marker="o",
            markersize=8,
            label=LABEL[method] + ("" if method == "full" else " 50%"),
        )
        for _, row in part.iterrows():
            ax.annotate(
                f"{ru(100 * row.final_test_acc)}%",
                (row.examples_processed_m, 100 * row.final_test_acc),
                xytext=(9, -1),
                textcoords="offset points",
                color=INK2,
                fontsize=9,
            )
    ax.set_xticks([0.7488, 1.4976], ["5850 шагов\n0,75 млн примеров", "11 700 шагов\n1,5 млн примеров"])
    ax.set_xlim(0.6, 1.7)
    ax.set_xlabel("Вычисления на одно обучение")
    ax.set_ylabel("Точность на тесте, %")
    ax.set_title("Точность против вычислений, сжатый протокол")
    ax.legend(loc="lower right")
    save(fig, "fig_compute.png")


def score_stability() -> None:
    step = 20 * STEPS_PER_EPOCH
    runs = {f"запуск {r}": SCORES / f"el2n_score_r{r}_step{step}.npy" for r in range(4)}
    if not all(p.exists() for p in runs.values()):
        return skip("fig_score_stability.png", [k for k, p in runs.items() if not p.exists()])
    per_run = {k: np.load(p) for k, p in runs.items()}
    mean4 = np.mean(list(per_run.values()), axis=0)
    names, mat = spearman_matrix({**per_run, "среднее по 4": mean4})
    pd.DataFrame(mat, index=names, columns=names).round(4).to_csv(RESULTS / "score_stability.csv")

    epochs = [1, 5, 10, 20]
    by_epoch = {e: SCORES / f"el2n_mean_step{e * STEPS_PER_EPOCH}.npy" for e in epochs}
    vals = list(per_run.values())
    from scipy.stats import spearmanr

    k_rho = [spearmanr(np.mean(vals[:k], axis=0), mean4).statistic for k in (1, 2, 3)]
    halves = spearmanr(np.mean(vals[:2], axis=0), np.mean(vals[2:], axis=0)).statistic
    out = {
        "rho_mean_of_k_vs_mean_of_4": dict(zip(["1", "2", "3"], k_rho)),
        "rho_disjoint_halves": halves,
    }
    if all(p.exists() for p in by_epoch.values()):
        ref = np.load(by_epoch[20])
        out["rho_epoch_vs_epoch20"] = {
            str(e): spearmanr(np.load(p), ref).statistic for e, p in by_epoch.items()
        }
    (RESULTS / "score_stability.json").write_text(json.dumps(out, indent=2))
    print(f"score stability: {json.dumps(out)}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    im = ax.imshow(mat, cmap="Blues", vmin=min(0.5, mat.min()), vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j,
                i,
                ru(mat[i, j]),
                ha="center",
                va="center",
                color=SURFACE if mat[i, j] > 0.85 else INK,
                fontsize=8,
            )
    ax.set_title("Ранговая корреляция EL2N (20-я эпоха)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax = axes[1]
    ax.plot([1, 2, 3, 4], [*k_rho, 1.0], color=COLOR["el2n"], marker="o", markersize=8)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Сколько запусков усреднено")
    ax.set_ylabel("Корреляция Спирмена со средним по 4")
    ax.set_title("Устойчивость оценки при усреднении")
    save(fig, "fig_score_stability.png")


def fig_grand_vs_input_norm() -> None:
    g, n = SCORES / "grand_init_mean.npy", SCORES / "input_norm.npy"
    if not (g.exists() and n.exists()):
        return skip("fig_grand_vs_input_norm.png", [p.name for p in (g, n) if not p.exists()])
    from scipy.stats import spearmanr

    grand, norm = np.load(g), np.load(n)
    rho = spearmanr(grand, norm).statistic
    el2n_path = SCORES / f"el2n_mean_step{20 * STEPS_PER_EPOCH}.npy"
    extra = ""
    if el2n_path.exists():
        el2n = np.load(el2n_path)
        extra = f"; EL2N против нормы входа: ρ = {ru(spearmanr(el2n, norm).statistic)}"
        (RESULTS / "kirsch_correlations.json").write_text(
            json.dumps(
                {
                    "rho_grand_init_vs_input_norm": rho,
                    "rho_el2n_vs_input_norm": spearmanr(el2n, norm).statistic,
                    "rho_el2n_vs_grand_init": spearmanr(el2n, grand).statistic,
                },
                indent=2,
            )
        )
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    hb = ax.hexbin(norm, grand, gridsize=60, cmap="Blues", bins="log", mincnt=1, linewidths=0)
    fig.colorbar(hb, ax=ax, label="Число примеров (лог. шкала)")
    ax.set_xlabel("Норма входной картинки после нормировки")
    ax.set_ylabel("GraNd на инициализации (среднее по 4)")
    ax.set_title(f"Спирмен ρ = {ru(rho)}{extra}", fontsize=10)
    ax.grid(False)
    save(fig, "fig_grand_vs_input_norm.png")


def fig_scores_and_classes(raw: dict | None) -> None:
    path = SCORES / f"el2n_mean_step{20 * STEPS_PER_EPOCH}.npy"
    if not path.exists():
        return skip("fig_el2n_hist.png / fig_class_counts.png / fig_examples.png", path.name)
    scores = np.load(path)
    threshold = np.sort(scores)[N_TRAIN // 2]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(scores, bins=80, color=COLOR["el2n"], edgecolor=SURFACE, linewidth=0.5)
    ax.axvline(threshold, color=INK2, linestyle="--", linewidth=1.2)
    ax.annotate(
        "граница 50%: оставляем правее",
        (threshold, ax.get_ylim()[1] * 0.9),
        xytext=(6, 0),
        textcoords="offset points",
        color=INK2,
        fontsize=9,
    )
    ax.set_xlabel("EL2N на 20-й эпохе (среднее по 4 запускам)")
    ax.set_ylabel("Число примеров")
    ax.set_title("Распределение EL2N на CIFAR-10")
    save(fig, "fig_el2n_hist.png")

    if raw is None:
        return
    labels = raw["y_train"]
    kept = np.argsort(scores, kind="stable")[-N_TRAIN // 2 :]
    counts = np.bincount(labels[kept], minlength=10)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(10), counts, color=COLOR["el2n"], width=0.65, edgecolor=SURFACE, linewidth=2)
    ax.axhline(2500, color=INK2, linestyle="--", linewidth=1.2)
    ax.annotate(
        "поровну: 2500",
        (9.4, 2500),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        color=INK2,
        fontsize=9,
    )
    for i, c in enumerate(counts):
        ax.annotate(
            str(c),
            (i, c),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=8,
        )
    ax.set_xticks(range(10), CLASSES, rotation=30, ha="right")
    ax.set_ylabel("Оставлено примеров")
    ax.set_title("Классовый состав 50%, отобранных по EL2N")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_class_counts.png")
    pd.DataFrame({"class": CLASSES, "kept_by_el2n_p50": counts}).to_csv(
        RESULTS / "class_counts.csv", index=False
    )

    images = raw["x_train"]
    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for c in range(10):
        idx = np.where(labels == c)[0]
        order = idx[np.argsort(scores[idx])]
        for row, i in enumerate((order[0], order[-1])):
            ax = axes[row, c]
            ax.imshow(images[i].transpose(1, 2, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(CLASSES[c], fontsize=9)
    axes[0, 0].set_ylabel("мин. EL2N", fontsize=9)
    axes[1, 0].set_ylabel("макс. EL2N", fontsize=9)
    save(fig, "fig_examples.png")


def write_summary(df: pd.DataFrame) -> None:
    if df.empty:
        print("no finished training runs yet")
        return
    df = df.sort_values(["protocol", "method", "pruned_pct"])
    df.to_csv(RESULTS / "summary.csv", index=False)
    lines = [
        "| Запуск | Протокол | Отбор | Отсечено, % | Оставлено | Шагов | Эпох по подмножеству | Точность, % | Время, мин |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| `{r.run_id}` | {r.protocol} | {LABEL.get(r.method, r.method)} | {r.pruned_pct} | {r.kept} | "
            f"{r.steps} | {r.epochs_over_subset:.0f} | {ru(100 * r.final_test_acc)} | {r.elapsed_min:.0f} |"
        )
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    df = load_runs()
    write_summary(df)
    if not df.empty:
        fig_main_curves(df)
        fig_pruning_curve(df)
        fig_kirsch(df)
        fig_compute(df)
    score_stability()
    fig_grand_vs_input_norm()
    cache = HERE / "data" / "cifar10"
    raw = load_cifar10(cache) if (cache / "cifar10_uint8.npz").exists() else None
    fig_scores_and_classes(raw)


if __name__ == "__main__":
    main()
