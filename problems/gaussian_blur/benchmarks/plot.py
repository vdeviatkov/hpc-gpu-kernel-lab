"""Plot the K sweep against the roofline and the size sweep from measured_summary.json.

python -m problems.gaussian_blur.benchmarks.plot artifacts/gaussian_blur

figures/k_sweep.svg: 4096 x 4096, K x K Gaussians, K = 3 to 63. Top row: latency against K
with three model floors: the direct filter's compute floor (2 K^2 FLOP per pixel at the
measured FFMA peak), the separable compute floor (4 K), and the memory floor (image and
output once at 07's cuda_vec copy bandwidth on the same image). Where a separable curve
crosses below the direct ones is the crossover. Bottom row: the roofline, each point at
its own algorithm's intensity (algorithm FLOPs per logical byte), achieved algorithm
TFLOP/s under min(peak, intensity * bandwidth). FP32 and FP16 panels; one y-scale each.

figures/size_sweep.svg: K = 15, effective GB/s against logical traffic per call with the
64 MiB L2 marked: where the two-pass kernels' intermediate falls out of L2.

Seven backends are drawn, one per categorical slot of the lab palette (as in conv1d and
08). cuda_direct_const tracks cuda_direct and cuda_sep_2pass_lowp tracks cuda_sep_2pass
closely; both are in the tables in docs/results.md. Each point is the median of three run
medians.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = (
    ("cuda_direct", "#2a78d6", "o", "-"),
    ("cuda_direct_tile", "#eb6834", "D", "-"),
    ("triton_direct", "#1baf7a", "s", "-"),
    ("pytorch", "#eda100", "^", "-"),
    ("cuda_sep_2pass", "#e87ba4", "v", (0, (4, 1.5))),
    ("cuda_sep_fused", "#008300", "X", (0, (4, 1.5))),
    ("triton_sep", "#6250d6", "P", (0, (4, 1.5))),
)
LABELS = {"pytorch": "pytorch (cuDNN)"}
PANELS = (("fp32", "FP32"), ("fp16", "FP16 (FP32 accumulation)"))
STYLE = {"surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e4e3df"}
L2_BYTES = 64 * 2**20


def style_axis(ax, t):
    ax.set_facecolor(t["surface"])
    ax.grid(True, which="major", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=t["muted"], length=0, labelsize=9)


def points(rows, sweep, backend, dtype, x, y):
    data = sorted(
        (r[x], r[y])
        for r in rows
        if (r["sweep"], r["backend"], r["dtype"]) == (sweep, backend, dtype)
    )
    return [a for a, _ in data], [b for _, b in data]


def mark_kwargs(color, marker, ls, t):
    return dict(color=color, lw=2, ls=ls, marker=marker, ms=6, mec=t["surface"], mew=1.2)


def legend(fig, axes, t, ncol):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8.5,
        bbox_to_anchor=(0.5, 0), handlelength=2.6,
    )  # fmt: skip
    for text in leg.get_texts():
        text.set_color(t["text"])


def k_sweep(summary, root, t):
    rows = summary["benchmarks"]
    peak = summary["fma_peak"]["achieved_tflop_s"]
    side = next(r["side"] for r in rows if r["sweep"] == "ksweep")
    pixels = side * side
    copy = {r["dtype"]: r for r in rows if r["backend"] == "copy_cuda_vec" and r["side"] == side}
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.patch.set_facecolor(t["surface"])
    for col, (dtype, title) in enumerate(PANELS):
        top, bottom = axes[0, col], axes[1, col]
        for ax in (top, bottom):
            style_axis(ax, t)
        bw = copy[dtype]["effective_gb_s"]
        e = 4 if dtype == "fp32" else 2
        ks = sorted({r["k"] for r in rows if r["sweep"] == "ksweep" and r["dtype"] == dtype})
        dense = [ks[0] * (ks[-1] / ks[0]) ** (i / 100) for i in range(101)]
        memory_us = 2 * pixels * e / bw / 1e3
        floors = (
            ("direct compute floor, 2K² FLOP/px", [2 * pixels * k * k / peak / 1e6 for k in dense],
             (0, (5, 2))),
            ("separable compute floor, 4K FLOP/px", [4 * pixels * k / peak / 1e6 for k in dense],
             (0, (1, 1.5))),
        )  # fmt: skip
        for label, values, ls in floors:
            top.plot(dense, values, color=t["muted"], lw=1.3, ls=ls, label=label)
        top.axhline(memory_us, color=t["text"], lw=1.3, ls=(0, (3, 1, 1, 1)),
                    label="memory floor, image + output at copy bandwidth")  # fmt: skip
        for backend, color, marker, ls in SERIES:
            kw = mark_kwargs(color, marker, ls, t)
            top.plot(*points(rows, "ksweep", backend, dtype, "k", "median_us"), **kw,
                     label=LABELS.get(backend, backend))  # fmt: skip
        top.set_xscale("log", base=2)
        top.set_yscale("log")
        top.set_xticks(ks)
        top.set_xticklabels([str(k) for k in ks])
        top.set_xlabel("Kernel side K (K × K, log scale)", color=t["muted"])
        top.set_title(f"{title}, {side} × {side}", loc="left", fontsize=10, color=t["text"])

        # Roofline: each point at its own algorithm's intensity.
        sweep_rows = [
            r
            for r in rows
            if r["sweep"] == "ksweep" and r["dtype"] == dtype and "algorithm_intensity" in r
        ]
        lo = min(r["algorithm_intensity"] for r in sweep_rows) / 2
        hi = max(r["algorithm_intensity"] for r in sweep_rows) * 2
        xs = [lo * (hi / lo) ** (i / 200) for i in range(201)]
        bottom.plot(xs, [min(peak, x * bw / 1e3) for x in xs], color=t["text"], lw=1.6,
                    ls=(0, (5, 2)))  # fmt: skip
        bottom.text(lo * 1.2, peak * 1.15, f"FFMA peak {peak:.1f} TFLOP/s (measured)", fontsize=8,
                    color=t["muted"])  # fmt: skip
        ridge = peak * 1e3 / bw  # FLOP/B where the bandwidth roof meets the peak
        bottom.text(ridge / 9, ridge / 9 * bw / 1e3 * 1.5, f"{bw:.0f} GB/s (copy) →", fontsize=8,
                    color=t["muted"], ha="right")  # fmt: skip
        for backend, color, marker, ls in SERIES:
            data = sorted((r["algorithm_intensity"], r["algorithm_tflop_s"]) for r in sweep_rows
                          if r["backend"] == backend)  # fmt: skip
            if data:
                bottom.plot(
                    [a for a, _ in data], [b for _, b in data], **mark_kwargs(color, marker, ls, t)
                )
        bottom.set_xscale("log")
        bottom.set_yscale("log")
        bottom.set_ylim(peak / 1000, peak * 2)
        bottom.set_xlabel(
            "Algorithm intensity, algorithm FLOPs / logical byte (log)", color=t["muted"]
        )
    axes[0, 0].set_ylabel("Latency µs (log, lower is better)", color=t["muted"])
    axes[1, 0].set_ylabel("Achieved algorithm TFLOP/s (log)", color=t["muted"])
    legend(fig, axes, t, ncol=4)
    fig.suptitle(
        f"Gaussian blur on {summary['environment'][0]['gpu']}: direct (solid) against separable "
        "(dashed) as K grows (median of three runs)",
        fontsize=10, color=t["text"], x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, root, "k_sweep", t)


def size_sweep(summary, root, t):
    rows = summary["benchmarks"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    fig.patch.set_facecolor(t["surface"])
    top = max(r["effective_gb_s"] for r in rows if r["sweep"] in ("nsweep", "copy")) * 1.1
    for ax, (dtype, title) in zip(axes, PANELS, strict=True):
        style_axis(ax, t)
        ax.axvspan(L2_BYTES / 1.5 / 1e6, L2_BYTES / 1e6, color=t["grid"], alpha=0.6, lw=0)
        ax.text(L2_BYTES / 1.22 / 1e6, top * 0.9, "64 MiB L2\nfills", ha="center", va="bottom",
                fontsize=8, color=t["muted"])  # fmt: skip
        sides = {r["side"] for r in rows if r["sweep"] == "nsweep"}
        copy = sorted((r["logical_bytes"], r["effective_gb_s"]) for r in rows
                      if r["sweep"] == "copy" and r["dtype"] == dtype
                      and r["backend"] == "copy_cuda_vec" and r["side"] in sides)  # fmt: skip
        ax.plot([a / 1e6 for a, _ in copy], [b for _, b in copy], color=t["text"], lw=1.6,
                ls=(0, (5, 2)), label="ceiling: copy cuda_vec (07, plain copy)")  # fmt: skip
        for backend, color, marker, ls in SERIES:
            x, y = points(rows, "nsweep", backend, dtype, "logical_bytes", "effective_gb_s")
            if x:
                ax.plot([v / 1e6 for v in x], y, **mark_kwargs(color, marker, ls, t),
                        label=LABELS.get(backend, backend))  # fmt: skip
        ax.set_xscale("log")
        ax.set_title(title, loc="left", fontsize=10, color=t["text"])
        ax.set_xlabel("Logical traffic per call, 2·h·w·e (MB, log scale)", color=t["muted"])
    axes[0].set_ylabel("Effective GB/s at K = 15 (higher is better)", color=t["muted"])
    axes[0].set_ylim(0, top)
    legend(fig, axes, t, ncol=4)
    fig.suptitle(
        f"Gaussian blur on {summary['environment'][0]['gpu']}, K = 15, 1024² to 8192²: inputs "
        "reused, allocation included, median of three runs",
        fontsize=10, color=t["text"], x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, root, "size_sweep", t)


def save(fig, root, name, t):
    target = Path(__file__).parents[1] / "figures" / f"{name}.svg"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, facecolor=t["surface"])
    fig.savefig(root / f"{name}.png", dpi=140, facecolor=t["surface"])


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/gaussian_blur")
    root.mkdir(parents=True, exist_ok=True)
    summary = json.loads((Path(__file__).parent / "measured_summary.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "path"})
    k_sweep(summary, root, STYLE)
    size_sweep(summary, root, STYLE)


if __name__ == "__main__":
    main()
