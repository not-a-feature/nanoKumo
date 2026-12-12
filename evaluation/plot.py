"""Generate vector PDF figures from TabArena-Lite, TabBench-Bio, and H100 scaling results."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullFormatter, ScalarFormatter
import numpy as np

from analyze import DATA, MODELS, _summarize_model, load_benchmark

TEXT_WIDTH_IN = 6.69

STYLES = {
    "nanotabpfn": {"label": "nanoTabPFN", "color": "#b56810", "marker": "s", "ls": "--"},
    "nanokumo-small": {"label": "nanoKumo-S", "color": "#176184", "marker": "o", "ls": "-"},
    "nanotabicl": {"label": "nanoTabICL", "color": "#822453", "marker": "D", "ls": "-."},
    "nanokumo-medium": {"label": "nanoKumo-M", "color": "#0e8a6d", "marker": "^", "ls": "-"},
    "nanokumo-large": {"label": "nanoKumo-L", "color": "#2b4c7e", "marker": "v", "ls": "-"},
}

BASELINES = (
    ("kumo_tabular_m", "Kumo Tabular M", "#111827", "-"),
    ("rf", "Random forest", "#475569", (0, (4, 2))),
    ("logreg", "Logistic regression", "#6b7280", (0, (1.5, 1.5))),
    ("dummy", "Dummy", "#94a3b8", (0, (1, 2.2))),
)

TBB_BASELINES = (
    ("KUMO-TABULAR-MEDIUM", "Kumo Tabular M", "#111827", "-"),
    ("RF", "Random forest", "#475569", (0, (4, 2))),
    ("LR", "Logistic regression", "#6b7280", (0, (1.5, 1.5))),
    ("DUMMY", "Dummy", "#94a3b8", (0, (1, 2.2))),
)

SHORT_NAMES = {
    "Amazon_employee_access": "Amazon_employee",
    "Bank_Customer_Churn": "Bank_Churn",
    "E-CommereShippingData": "E-CommereShipping",
    "HR_Analytics_Job_Change_of_Data_Scientists": "HR_Analytics",
    "Is-this-a-good-customer": "good-customer",
    "Marketing_Campaign": "Marketing_Camp.",
    "blood-transfusion-service-center": "blood-transfusion",
    "coil2000_insurance_policies": "coil2000_insur.",
    "credit_card_clients_default": "credit_card_default",
    "customer_satisfaction_in_airline": "airline_satisf.",
    "hazelnut-spread-contaminant-detection": "hazelnut-spread",
    "in_vehicle_coupon_recommendation": "in_vehicle_coupon",
    "kddcup09_appetency": "kddcup09_appet.",
    "online_shoppers_intention": "online_shoppers",
    "polish_companies_bankruptcy": "polish_bankruptcy",
    "students_dropout_and_academic_success": "students_dropout",
    "taiwanese_bankruptcy_prediction": "taiwanese_bankr.",
}


def _short_label(name: str) -> str:
    return SHORT_NAMES[name] if name in SHORT_NAMES else name


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 8.0,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.9,
        }
    )


def _save_pdf(figure: plt.Figure, out_dir: Path, stem: str) -> None:
    figure.savefig(out_dir / f"{stem}.pdf")


def _rolling_mean(values: np.ndarray, window: int = 5) -> np.ndarray:
    if len(values) < 2:
        return values
    w = min(window, len(values))
    kernel = np.ones(w, dtype=float)
    return np.convolve(values, kernel, mode="full")[: len(values)] / np.minimum(
        np.arange(1, len(values) + 1), w
    )


def _model_label(model: str, runs: dict) -> str:
    seeds = runs[model]
    params = seeds[min(seeds)]["run"]["params"]
    return f'{STYLES[model]["label"]} ({params / 1e6:.2f}M)'


def _include_y_range(ax: plt.Axes, low: float, high: float) -> None:
    data_low, data_high = ax.get_ylim()
    ax.set_ylim(min(low, data_low), max(high, data_high))


def plot_learning_curves(loaded: dict, out_dir: Path) -> None:
    runs = loaded["runs"]
    binary_ids = loaded["binary_ids"]
    multi_ids = loaded["multi_ids"]
    baselines = loaded["baselines"]
    summaries = {m: _summarize_model(runs[m], binary_ids, multi_ids) for m in MODELS}

    figure = plt.figure(figsize=(TEXT_WIDTH_IN, 5.15), layout="none")
    gs = figure.add_gridspec(
        2, 2, left=0.085, right=0.985, top=0.945, bottom=0.17, wspace=0.24, hspace=0.36
    )
    ax_bin = figure.add_subplot(gs[0, 0])
    ax_multi = figure.add_subplot(gs[0, 1])
    ax_size = figure.add_subplot(gs[1, 0])
    ax_loss = figure.add_subplot(gs[1, 1])

    for model in MODELS:
        info = summaries[model]
        style = STYLES[model]
        steps = sorted(int(s) for s in info["steps"])
        x_steps = np.array(steps, dtype=float)
        bin_means = np.array([info["steps"][str(s)]["binary_auc_mean"] for s in steps])
        bin_sds = np.array([info["steps"][str(s)]["binary_auc_sd"] for s in steps])
        ax_bin.plot(
            x_steps,
            bin_means,
            color=style["color"],
            linestyle=style["ls"],
            marker=style["marker"],
            markersize=3.8,
            linewidth=1.4,
            label=_model_label(model, runs),
        )
        if np.any(bin_sds > 0):
            ax_bin.fill_between(
                x_steps,
                bin_means - bin_sds,
                bin_means + bin_sds,
                color=style["color"],
                alpha=0.14,
            )

        if multi_ids:
            m_means = np.array([info["steps"][str(s)]["multi_nll_mean"] for s in steps])
            m_sds = np.array([info["steps"][str(s)]["multi_nll_sd"] for s in steps])
            ax_multi.plot(
                x_steps,
                m_means,
                color=style["color"],
                linestyle=style["ls"],
                marker=style["marker"],
                markersize=3.8,
                linewidth=1.4,
            )
            if np.any(m_sds > 0):
                ax_multi.fill_between(
                    x_steps,
                    m_means - m_sds,
                    m_means + m_sds,
                    color=style["color"],
                    alpha=0.14,
                )

        seed_keys = sorted(runs[model])
        loss_steps = sorted(runs[model][seed_keys[0]]["losses"])
        mat = np.array(
            [[runs[model][s]["losses"][st] for st in loss_steps] for s in seed_keys],
            dtype=float,
        )
        smooth = np.array([_rolling_mean(row, window=25) for row in mat])
        l_mean = smooth.mean(axis=0)
        l_sd = smooth.std(axis=0, ddof=1) if len(seed_keys) > 1 else np.zeros_like(l_mean)
        ax_loss.plot(
            loss_steps,
            l_mean,
            color=style["color"],
            linestyle=style["ls"],
            linewidth=1.35,
        )
        if np.any(l_sd > 0):
            ax_loss.fill_between(
                loss_steps,
                l_mean - l_sd,
                l_mean + l_sd,
                color=style["color"],
                alpha=0.12,
            )

    for base_name, label, col, ls in BASELINES:
        if base_name in baselines:
            b_val = float(np.mean([baselines[base_name][t]["roc_auc"] for t in binary_ids]))
            ax_bin.axhline(b_val, color=col, linestyle=ls, linewidth=1.1, label=label)
            if multi_ids:
                m_val = float(np.mean([baselines[base_name][t]["log_loss"] for t in multi_ids]))
                ax_multi.axhline(m_val, color=col, linestyle=ls, linewidth=1.1)

    ax_bin.set_title("(a) Binary ROC AUC")
    ax_bin.set_xlabel("Training steps")
    ax_bin.set_ylabel(f"Binary ROC AUC ({len(binary_ids)} tasks)")
    _include_y_range(ax_bin, 0.48, 0.85)
    ax_bin.grid(axis="y", color="#e3e6eb", linewidth=0.65)
    ax_bin.spines[["top", "right"]].set_visible(False)

    ax_multi.set_title("(b) Multiclass log loss")
    ax_multi.set_xlabel("Training steps")
    ax_multi.set_ylabel(f"Multiclass log loss ({len(multi_ids)} tasks)")
    _include_y_range(ax_multi, 0.22, 0.92)
    ax_multi.grid(axis="y", color="#e3e6eb", linewidth=0.65)
    ax_multi.spines[["top", "right"]].set_visible(False)

    final_step = str(max(int(s) for s in next(iter(summaries.values()))["steps"]))
    label_offsets = {
        "nanotabpfn": (6, -2, "left", "center"),
        "nanokumo-small": (6, 2, "left", "center"),
        "nanotabicl": (-6, -2, "right", "center"),
        "nanokumo-medium": (6, 0, "left", "center"),
        "nanokumo-large": (6, 2, "left", "center"),
    }
    for model, info in summaries.items():
        style = STYLES[model]
        entry = info["steps"][final_step]
        params_m = info["params"] / 1e6
        mean = entry["binary_auc_mean"]
        sd = entry["binary_auc_sd"]
        ax_size.errorbar(
            [params_m],
            [mean],
            yerr=[sd] if sd > 0 else None,
            color=style["color"],
            marker=style["marker"],
            markersize=5.4,
            linewidth=1.25,
            capsize=3,
            linestyle="none",
        )
        dx, dy, ha, va = label_offsets[model]
        ax_size.annotate(
            f"{mean:.3f}",
            xy=(params_m, mean),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.0,
            color=style["color"],
            ha=ha,
            va=va,
        )

    ax_size.set_title(f"(c) Final AUC by model size (step {int(final_step):,})")
    ax_size.set_xlabel("Parameters (millions)")
    ax_size.set_ylabel(f"Binary ROC AUC ({len(binary_ids)} tasks)")
    ax_size.set_xlim(0.0, max(7.0, ax_size.get_xlim()[1]))
    _include_y_range(ax_size, 0.630, 0.812)
    ax_size.grid(axis="y", color="#e3e6eb", linewidth=0.65)
    ax_size.spines[["top", "right"]].set_visible(False)

    ax_loss.set_title("(d) Training loss")
    ax_loss.set_xlabel("Training steps")
    ax_loss.set_ylabel("Test-row cross-entropy")
    ax_loss.grid(axis="y", color="#e3e6eb", linewidth=0.65)
    ax_loss.spines[["top", "right"]].set_visible(False)

    handles, labels = ax_bin.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=5,
        frameon=False,
        columnspacing=0.9,
        handlelength=2.1,
    )
    _save_pdf(figure, out_dir, "fig-learning-curves")
    plt.close(figure)


def plot_tabbench_bio_curves(tbb_path: Path, loaded: dict, out_dir: Path) -> None:
    payload = json.loads(tbb_path.read_text(encoding="utf-8"))
    assert "steps" in payload, f"Missing multi-step trajectories in {tbb_path}"
    runs = loaded["runs"]
    binary_ids = loaded["binary_ids"]
    multi_ids = loaded["multi_ids"]
    summaries = {m: _summarize_model(runs[m], binary_ids, multi_ids) for m in MODELS}
    tbb_steps = payload["steps"]
    tbb_baselines = payload["baselines"]
    n_tasks = int(payload["n_datasets"])

    figure = plt.figure(figsize=(TEXT_WIDTH_IN, 5.15), layout="none")
    gs = figure.add_gridspec(
        2, 2, left=0.085, right=0.985, top=0.945, bottom=0.17, wspace=0.24, hspace=0.36
    )
    ax_f1 = figure.add_subplot(gs[0, 0])
    ax_ba = figure.add_subplot(gs[0, 1])
    ax_size = figure.add_subplot(gs[1, 0])
    ax_elo = figure.add_subplot(gs[1, 1])

    for model in MODELS:
        assert model in tbb_steps, f"Missing model {model} in {tbb_path}"
        style = STYLES[model]
        step_keys = sorted(int(s) for s in tbb_steps[model])
        x_steps = np.array(step_keys, dtype=float)

        for ax, metric, add_label in (
            (ax_f1, "f1_macro", True),
            (ax_ba, "balanced_accuracy", False),
            (ax_elo, "elo", False),
        ):
            means = np.array([tbb_steps[model][str(s)][f"{metric}_mean"] for s in step_keys])
            sds = np.array([tbb_steps[model][str(s)][f"{metric}_sd"] for s in step_keys])
            ax.plot(
                x_steps,
                means,
                color=style["color"],
                linestyle=style["ls"],
                marker=style["marker"],
                markersize=3.8,
                linewidth=1.4,
                label=_model_label(model, runs) if add_label else None,
            )
            if np.any(sds > 0):
                ax.fill_between(x_steps, means - sds, means + sds, color=style["color"], alpha=0.14)

    for base_key, label, col, ls in TBB_BASELINES:
        assert base_key in tbb_baselines, f"Missing TabBench-Bio baseline {base_key}"
        ref = tbb_baselines[base_key]
        ax_f1.axhline(ref["f1_macro_mean"], color=col, linestyle=ls, linewidth=1.1, label=label)
        ax_ba.axhline(ref["balanced_accuracy_mean"], color=col, linestyle=ls, linewidth=1.1)
        ax_elo.axhline(ref["elo"], color=col, linestyle=ls, linewidth=1.1)

    ax_f1.set_title("(a) Macro F1")
    ax_f1.set_xlabel("Training steps")
    ax_f1.set_ylabel(f"Macro F1 ({n_tasks} tasks)")
    _include_y_range(ax_f1, 0.28, 0.78)
    ax_f1.grid(axis="y", color="#e3e6eb", linewidth=0.65)
    ax_f1.spines[["top", "right"]].set_visible(False)

    ax_ba.set_title("(b) Balanced accuracy")
    ax_ba.set_xlabel("Training steps")
    ax_ba.set_ylabel(f"Balanced accuracy ({n_tasks} tasks)")
    _include_y_range(ax_ba, 0.38, 0.78)
    ax_ba.grid(axis="y", color="#e3e6eb", linewidth=0.65)
    ax_ba.spines[["top", "right"]].set_visible(False)

    final_step = str(max(int(s) for s in tbb_steps[MODELS[0]]))
    label_offsets = {
        "nanotabpfn": (6, 0, "left", "center"),
        "nanokumo-small": (6, 0, "left", "center"),
        "nanotabicl": (-6, -2, "right", "center"),
        "nanokumo-medium": (6, 0, "left", "center"),
        "nanokumo-large": (6, 2, "left", "center"),
    }
    for model in MODELS:
        style = STYLES[model]
        entry = tbb_steps[model][final_step]
        params_m = summaries[model]["params"] / 1e6
        mean = entry["f1_macro_mean"]
        sd = entry["f1_macro_sd"]
        ax_size.errorbar(
            [params_m],
            [mean],
            yerr=[sd] if sd > 0 else None,
            color=style["color"],
            marker=style["marker"],
            markersize=5.4,
            linewidth=1.25,
            capsize=3,
            linestyle="none",
        )
        dx, dy, ha, va = label_offsets[model]
        ax_size.annotate(
            f"{mean:.3f}",
            xy=(params_m, mean),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.0,
            color=style["color"],
            ha=ha,
            va=va,
        )

    ax_size.set_title(f"(c) Final macro F1 by model size (step {int(final_step):,})")
    ax_size.set_xlabel("Parameters (millions)")
    ax_size.set_ylabel(f"Macro F1 ({n_tasks} tasks)")
    ax_size.set_xlim(0.0, max(7.0, ax_size.get_xlim()[1]))
    _include_y_range(ax_size, 0.38, 0.71)
    ax_size.grid(axis="y", color="#e3e6eb", linewidth=0.65)
    ax_size.spines[["top", "right"]].set_visible(False)

    ax_elo.set_title(f"(d) Elo rating ({payload['baseline_release']} pool)")
    ax_elo.set_xlabel("Training steps")
    ax_elo.set_ylabel(f"Elo ({n_tasks} tasks)")
    _include_y_range(ax_elo, 480, 1400)
    ax_elo.grid(axis="y", color="#e3e6eb", linewidth=0.65)
    ax_elo.spines[["top", "right"]].set_visible(False)

    handles, labels = ax_f1.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=5,
        frameon=False,
        columnspacing=0.9,
        handlelength=2.1,
    )
    _save_pdf(figure, out_dir, "fig-tabbench-bio-curves")
    plt.close(figure)


def plot_scaling(scaling_path: Path, out_dir: Path, runs: dict) -> None:
    payload = json.loads(scaling_path.read_text(encoding="utf-8"))
    records = payload["records"]
    figure = plt.figure(figsize=(TEXT_WIDTH_IN, 2.95), layout="none")
    gs = figure.add_gridspec(
        1, 2, left=0.085, right=0.985, top=0.89, bottom=0.33, wspace=0.20
    )
    ax_rows = figure.add_subplot(gs[0, 0])
    ax_cols = figure.add_subplot(gs[0, 1])

    for axis_name, x_key, ax, title, xlabel, xticks in (
        ("rows", "support", ax_rows, "(a) Train rows ($C=16$)", r"Train rows ($N_{\mathrm{tr}}$)", (128, 512, 2048, 4096)),
        ("cols", "features", ax_cols, r"(b) Features ($N_{\mathrm{tr}}=256$)", "Features ($C$)", (8, 32, 128)),
    ):
        for model in MODELS:
            pts = sorted(
                [r for r in records if r["model"] == model and r["axis"] == axis_name],
                key=lambda r: r[x_key],
            )
            ok = [r for r in pts if r["status"] == "ok"]
            if ok:
                style = STYLES[model]
                ax.plot(
                    [r[x_key] for r in ok],
                    [r["median_ms"] for r in ok],
                    color=style["color"],
                    linestyle=style["ls"],
                    marker=style["marker"],
                    markersize=4.2,
                    linewidth=1.4,
                    label=_model_label(model, runs),
                )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([3, 5, 10, 20, 40, 60])
        _include_y_range(ax, 2.8, 70.0)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(True, which="major", color="#e3e6eb", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)
    ax_rows.set_ylabel("Forward latency (ms)")

    handles, labels = ax_rows.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
        columnspacing=1.1,
    )
    _save_pdf(figure, out_dir, "fig-scaling")
    plt.close(figure)


def _plot_dataset_grid(
    loaded: dict,
    folds: list[dict],
    metric_key: str,
    ylabel: str,
    nrows: int,
    out_dir: Path,
    stem: str,
) -> None:
    runs = loaded["runs"]
    baselines = loaded["baselines"]
    ncols = 5
    panel_h = 0.94
    left_in, right_in = 0.56, 0.08
    top_in, bottom_in, legend_in = 0.34, 0.36, 0.44
    wspace_in, hspace_in = 0.38, 0.44
    panel_w = (TEXT_WIDTH_IN - left_in - right_in - (ncols - 1) * wspace_in) / ncols
    canvas_h = top_in + bottom_in + legend_in + nrows * panel_h + (nrows - 1) * hspace_in

    figure = plt.figure(figsize=(TEXT_WIDTH_IN, canvas_h), layout="none")
    flat_axes = []
    for index in range(len(folds)):
        row, col = divmod(index, ncols)
        x0 = left_in + col * (panel_w + wspace_in)
        y0 = bottom_in + legend_in + (nrows - 1 - row) * (panel_h + hspace_in)
        ax = figure.add_axes(
            [x0 / TEXT_WIDTH_IN, y0 / canvas_h, panel_w / TEXT_WIDTH_IN, panel_h / canvas_h],
            sharex=flat_axes[0] if flat_axes else None,
        )
        flat_axes.append(ax)

    for index, (ax, fold) in enumerate(zip(flat_axes, folds, strict=True)):
        tid = int(fold["task_id"])
        for model in MODELS:
            assert model in runs, f"Missing model {model} in runs"
            style = STYLES[model]
            seed_keys = sorted(runs[model])
            steps = np.array(sorted(runs[model][seed_keys[0]]["evals"]), dtype=float)
            vals = np.array(
                [[runs[model][s]["evals"][int(st)][tid][metric_key] for st in steps] for s in seed_keys],
                dtype=float,
            )
            mean = vals.mean(axis=0)
            sd = vals.std(axis=0, ddof=1) if len(seed_keys) > 1 else np.zeros_like(mean)
            ax.plot(
                steps,
                mean,
                color=style["color"],
                linestyle=style["ls"],
                marker=style["marker"],
                markersize=2.4,
                linewidth=1.05,
                label=_model_label(model, runs),
            )
            if np.any(sd > 0):
                ax.fill_between(steps, mean - sd, mean + sd, color=style["color"], alpha=0.12)

        for base_name, label, col, ls in BASELINES:
            if base_name == "dummy":
                continue
            assert base_name in baselines, f"Missing baseline {base_name}"
            ax.axhline(
                baselines[base_name][tid][metric_key],
                color=col,
                linestyle=ls,
                linewidth=0.9,
                label=label,
            )

        short = _short_label(fold["dataset"])
        feat = f"{fold['features']:,}"
        meta = f"C={feat}" if fold["n_classes"] == 2 else f"K={fold['n_classes']}, C={feat}"
        ax.set_title(f"{short}\n({meta})", fontsize=6.4, pad=2.5)
        ax.set_xticks([1000, 3000, 5000])
        is_bottom_in_col = index + ncols >= len(folds)
        if is_bottom_in_col:
            ax.set_xticklabels(["1k", "3k", "5k"], fontsize=6.4)
        else:
            ax.tick_params(axis="x", labelbottom=False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="y", labelsize=6.2, pad=1.5)
        ax.margins(x=0.05, y=0.09)
        ax.grid(axis="y", color="#e3e6eb", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    figure.text(
        0.015,
        (bottom_in + legend_in + (canvas_h - top_in)) / (2.0 * canvas_h),
        ylabel,
        va="center",
        ha="center",
        rotation="vertical",
        fontsize=7.6,
    )
    figure.text(
        (left_in + TEXT_WIDTH_IN - right_in) / (2.0 * TEXT_WIDTH_IN),
        (legend_in + 0.08) / canvas_h,
        "Training steps",
        va="center",
        ha="center",
        fontsize=7.6,
    )

    handles, labels = flat_axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015 / canvas_h),
        ncol=4,
        frameon=False,
        fontsize=6.8,
        columnspacing=1.1,
        handlelength=2.0,
    )
    _save_pdf(figure, out_dir, stem)
    plt.close(figure)


def plot_per_dataset(loaded: dict, out_dir: Path) -> None:
    folds = sorted(loaded["manifest"]["folds"], key=lambda f: f["dataset"].lower())
    binary_folds = [f for f in folds if int(f["n_classes"]) == 2]
    multi_folds = [f for f in folds if int(f["n_classes"]) > 2]
    assert len(binary_folds) == 30 and len(multi_folds) == 8
    _plot_dataset_grid(
        loaded,
        binary_folds,
        metric_key="roc_auc",
        ylabel="Binary ROC AUC",
        nrows=6,
        out_dir=out_dir,
        stem="fig-per-dataset-binary",
    )
    _plot_dataset_grid(
        loaded,
        multi_folds,
        metric_key="log_loss",
        ylabel="Multiclass log loss",
        nrows=2,
        out_dir=out_dir,
        stem="fig-per-dataset-multiclass",
    )


def plot_cross_prior_loss(cross_prior_path: Path, loaded: dict, out_dir: Path) -> None:
    payload = json.loads(cross_prior_path.read_text(encoding="utf-8"))
    runs = loaded["runs"]
    models_data = payload["models"]
    banks = payload["banks"]
    steps = [int(s) for s in payload["steps"]]
    x_steps = np.array(steps, dtype=float)

    figure = plt.figure(figsize=(TEXT_WIDTH_IN, 2.85), layout="none")
    gs = figure.add_gridspec(
        1, 2, left=0.085, right=0.985, top=0.89, bottom=0.28, wspace=0.20
    )
    panels = (
        (
            figure.add_subplot(gs[0, 0]),
            "kumo-stage1",
            "(a) Held-out kumo-stage1 prior",
        ),
        (
            figure.add_subplot(gs[0, 1]),
            "nanotabicl",
            "(b) Held-out nanoTabICL prior",
        ),
    )

    y_min, y_max = float("inf"), float("-inf")
    for ax, prior_name, title in panels:
        for model in MODELS:
            style = STYLES[model]
            m_steps = models_data[model]["steps"]
            means = np.array([m_steps[str(s)][prior_name]["mean"] for s in steps], dtype=float)
            sds = np.array([m_steps[str(s)][prior_name]["sd"] for s in steps], dtype=float)
            in_prior = models_data[model]["train_prior"] == prior_name
            ax.plot(
                x_steps,
                means,
                color=style["color"],
                linestyle=style["ls"],
                marker=style["marker"],
                markersize=3.8,
                linewidth=1.5 if in_prior else 1.25,
                alpha=1.0 if in_prior else 0.85,
                label=_model_label(model, runs),
            )
            if np.any(sds > 0):
                ax.fill_between(
                    x_steps,
                    means - sds,
                    means + sds,
                    color=style["color"],
                    alpha=0.14 if in_prior else 0.10,
                )
            y_min = min(y_min, float((means - sds).min()))
            y_max = max(y_max, float((means + sds).max()))

        dummy_ce = float(banks[prior_name]["dummy_cross_entropy"])
        ax.axhline(
            dummy_ce,
            color="#94a3b8",
            linestyle=(0, (1, 2.2)),
            linewidth=1.1,
            label="Support class prior",
        )
        y_max = max(y_max, dummy_ce)

        ax.set_title(title)
        ax.set_xlabel("Training steps")
        ax.grid(axis="y", color="#e3e6eb", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)

    pad = 0.06 * (y_max - y_min)
    for ax, _, _ in panels:
        ax.set_ylim(max(0.0, y_min - pad), y_max + pad)
    panels[0][0].set_ylabel("Held-out query cross-entropy")

    handles, labels = panels[0][0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.2,
    )
    _save_pdf(figure, out_dir, "fig-cross-prior-loss")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA.parent / "figures")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    _configure_style()
    loaded = load_benchmark(args.data)
    plot_learning_curves(loaded, args.out)
    plot_per_dataset(loaded, args.out)
    scaling_path = args.data / "scaling.json"
    assert scaling_path.is_file(), f"Missing scaling data: {scaling_path}"
    plot_scaling(scaling_path, args.out, loaded["runs"])
    tbb_path = args.data / "tabbench_bio.json"
    assert tbb_path.is_file(), f"Missing TabBench-Bio data: {tbb_path}"
    plot_tabbench_bio_curves(tbb_path, loaded, args.out)
    cross_prior_path = args.data / "cross_prior_loss.json"
    assert cross_prior_path.is_file(), f"Missing cross-prior loss data: {cross_prior_path}"
    plot_cross_prior_loss(cross_prior_path, loaded, args.out)


if __name__ == "__main__":
    main()
