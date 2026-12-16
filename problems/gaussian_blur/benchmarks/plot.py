"""Render the baseline and cluster sweeps from tracked summaries, without a CUDA device.

python -m problems.gaussian_blur.benchmarks.plot artifacts/gaussian_blur
"""

import json
import sys
from pathlib import Path

import matplotlib

from problems.gaussian_blur.benchmarks.cluster_summary import SIZES, TARGET, bandwidth, medians

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullLocator, StrMethodFormatter  # noqa: E402

BASE = Path(__file__).parents[1]
INK, MUTED, GRID, PAPER = "#15283c", "#516176", "#dde4eb", "#ffffff"
GREEN, BLUE, ORANGE, PURPLE = "#007d68", "#235db5", "#c84c13", "#7643b6"
PANELS = ("fp32", "fp16")
FUSED, TWO, PAIR = "cuda_sep_fused", "cuda_sep_2pass", "cuda_sep_cluster"
# Keys, display names, color, marker and line style. Keep methods consistent across panels.
STYLE = {
    FUSED: ("Fused", GREEN, "o", "-"),
    TWO: ("Two-pass", BLUE, "s", "-"),
    PAIR: ("Cluster pair", "#b42c25", "D", "--"),
    "best_persistent": ("Best persistent", "#6630af", "P", "-."),
    "cuda_sep_persistent": ("Persistent · 2", PURPLE, "o", "-"),
    "cuda_sep_persistent_4": ("Persistent · 4", ORANGE, "^", "--"),
    "cuda_sep_persistent_8": ("Persistent · 8", "#007e9d", "s", "-."),
    "cuda_direct": ("Direct", "#586579", "o", "-"),
    "cuda_direct_const": ("Constant", "#9f436c", "v", "--"),
    "cuda_direct_tile": ("Tiled", ORANGE, "D", "-"),
    "triton_direct": ("Triton direct", "#007e9d", "s", "-."),
    "pytorch": ("cuDNN", "#956111", "^", "-"),
    "cuda_sep_2pass_lowp": ("Two-pass lowp", "#a152a6", "+", ":"),
    "triton_sep": ("Triton separable", "#546973", "x", "--"),
}
ORIGINAL = (
    "cuda_direct",
    "cuda_direct_const",
    "cuda_direct_tile",
    "triton_direct",
    "pytorch",
    FUSED,
    TWO,
    "cuda_sep_2pass_lowp",
    "triton_sep",
)
CLUSTER = (FUSED, TWO, PAIR, *SIZES)


def heading(fig, title, subtitle):
    fig.text(0.048, 0.96, title, fontsize=17, weight="bold", va="top")
    fig.text(0.048, 0.96 - 0.32 / fig.get_figheight(), subtitle, color=MUTED, va="top")


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9, pad=5)
    ax.spines[:].set_visible(False)


def highlights(data, dtype, by_size=False):
    """Compare the independent pair with the pointwise best persistent size."""

    def values(method):
        if by_size:
            return bandwidth(data, dtype, method)
        return medians(data, "blocks", dtype, method)

    # Take the best median, never the fastest individual run or event.
    best = max if by_size else min
    persistent = zip(*(values(m) for m in SIZES), strict=True)
    return {PAIR: values(PAIR), "best_persistent": [best(v) for v in persistent]}


def line(ax, method, x, y):
    label, color, marker, ls = STYLE[method]
    ax.plot(
        x,
        y,
        label=label,
        color=color,
        marker=marker,
        ls=ls,
        lw=1.85,
        ms=5.8,
        mec=PAPER if marker not in ("+", "x") else color,
        mew=1,
    )


def key(fig, ax, y, columns):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, y),
        ncol=columns,
        frameon=False,
        fontsize=8.5 if columns > 6 else 9,
        handlelength=2.1,
        columnspacing=1.15,
        handletextpad=0.55,
    )


def ticks(ax, values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values, [str(v) for v in values])
    ax.xaxis.set_minor_locator(NullLocator())


def original(summary, name, dtype, method):
    return sorted(
        (
            r
            for r in summary["benchmarks"]
            if (r["sweep"], r["backend"], r["dtype"]) == (name, method, dtype)
        ),
        key=lambda r: (r["side"], r["k"]),
    )


def save(fig, root, name):
    svg = BASE / "figures" / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    # Matplotlib leaves trailing spaces after SVG path coordinates.
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(root / f"{name}.png", dpi=140)
    plt.close(fig)


def comparison(base, cluster, root, by_size):
    """Overlay the cluster highlights on the baseline. Keep the full new sweep below."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.6))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.115, top=0.83, wspace=0.18, hspace=0.87)
    if by_size:
        heading(
            fig,
            "Gaussian blur by image size",
            "RTX 5080   /   15 × 15 filter   /   Effective GB/s   /   Higher is better",
        )
    else:
        heading(
            fig,
            "Gaussian blur by filter size",
            "RTX 5080   /   4096 × 4096 image   /   Median latency in µs   /   Lower is better",
        )
    fig.text(
        0.048,
        0.888,
        "01    Baseline (7 Dec 2026) with cluster pair and best persistent (16 Dec)",
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.048,
        0.428,
        "02    CUDA separable kernels     ·     16 Dec 2026",
        weight="bold",
        fontsize=11,
    )

    for i, dtype in enumerate(PANELS):
        top, bottom = axes[:, i]
        for ax in (top, bottom):
            style(ax)
            ax.set_title(dtype.upper(), loc="left", fontsize=10, weight="bold")
            if by_size:
                ticks(ax, [1024, 1448, 2048, 2896, 4096, 5792, 8192])
                ax.set_xlabel("Square image side (pixels, log scale)")
            else:
                ticks(ax, cluster["blocks"]["k"])
                ax.set_xlabel("Filter side K (log scale)")
        if by_size:
            sides = cluster["square"]["side"]
            copies = [
                r for r in original(base, "copy", dtype, "copy_cuda_vec") if r["side"] in sides
            ]
            top.plot(
                [r["side"] for r in copies],
                [r["effective_gb_s"] for r in copies],
                color=INK,
                ls="--",
                label="Copy",
                lw=1.6,
            )
            # L2 transition band for 2 and 3 live image buffers, as in the original figure.
            e = 4 if dtype == "fp32" else 2
            lo, hi = [(64 * 2**20 / (n * e)) ** 0.5 for n in (3, 2)]
            top.axvspan(lo, hi, color=GRID, alpha=0.65, lw=0)
            top.text(
                (lo * hi) ** 0.5,
                0.93,
                "L2",
                transform=top.get_xaxis_transform(),
                ha="center",
                color=MUTED,
                fontsize=9,
            )
            top.set_ylim(0, 2450)
            bottom.set_ylim(0, 900 if not i else 450)
        else:
            top.set_yscale("log")
            top.set_ylim(1, 400000)
            bottom.set_ylim(0, 1000)
            pixels = 4096**2
            peak = base["fma_peak"]["achieved_tflop_s"]
            bw = next(
                r["effective_gb_s"]
                for r in original(base, "copy", dtype, "copy_cuda_vec")
                if r["side"] == 4096
            )
            ks = cluster["blocks"]["k"]
            top.plot(
                ks,
                [2 * pixels * k**2 / peak / 1e6 for k in ks],
                color=MUTED,
                lw=1.25,
                ls="--",
                label="Direct floor",
            )
            top.plot(
                ks,
                [4 * pixels * k / peak / 1e6 for k in ks],
                color=MUTED,
                lw=1.25,
                ls=":",
                label="Separable floor",
            )
            top.axhline(
                2 * pixels * (4 if not i else 2) / bw / 1e3,
                color=INK,
                lw=1.25,
                ls="-.",
                label="Copy floor",
            )
        for m in ORIGINAL:
            rows = original(base, "nsweep" if by_size else "ksweep", dtype, m)
            line(
                top,
                m,
                [r["side" if by_size else "k"] for r in rows],
                [r["effective_gb_s" if by_size else "median_us"] for r in rows],
            )
        for m, values in highlights(cluster, dtype, by_size).items():
            line(top, m, sides if by_size else ks, values)
        for m in CLUSTER:
            if by_size:
                line(bottom, m, sides, bandwidth(cluster, dtype, m))
            else:
                line(bottom, m, ks, medians(cluster, "blocks", dtype, m))
    axes[0, 0].set_ylabel("Effective GB/s" if by_size else "Latency (µs, log scale)")
    axes[1, 0].set_ylabel("Effective GB/s" if by_size else "Latency (µs)")
    key(fig, axes[0, 0], 0.524, 6 if by_size else 7)
    key(fig, axes[1, 0], 0.057, 6)
    save(fig, root, "size_sweep" if by_size else "k_sweep")


def roofline(base, cluster, root):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    fig.subplots_adjust(left=0.085, right=0.965, top=0.76, bottom=0.26, wspace=0.19)
    heading(
        fig,
        "How closely each kernel approaches the roofline",
        "RTX 5080  /  4096² / Baseline 7 Dec 2026  /  Cluster pair and best persistent 16 Dec",
    )
    peak = base["fma_peak"]["achieved_tflop_s"]
    for ax, dtype in zip(axes, PANELS, strict=True):
        style(ax)
        bw = next(
            r["effective_gb_s"]
            for r in original(base, "copy", dtype, "copy_cuda_vec")
            if r["side"] == 4096
        )
        xs = [0.6, peak * 1e3 / bw, 4000]
        ax.plot(xs, [min(peak, x * bw / 1e3) for x in xs], color=INK, lw=1.6, ls="--")
        ax.set_title(
            f"{dtype.upper()}    ·    {bw:.0f} GB/s copy    ·    {peak:.1f} TFLOP/s peak",
            loc="left",
            fontsize=10,
            weight="bold",
        )
        for m in ORIGINAL:
            rows = original(base, "ksweep", dtype, m)
            line(
                ax,
                m,
                [r["algorithm_intensity"] for r in rows],
                [r["algorithm_tflop_s"] for r in rows],
            )
        pixels = 4096**2
        ks = cluster["blocks"]["k"]
        logical = [(2 * pixels + k * k) * (4 if dtype == "fp32" else 2) for k in ks]
        for m, times in highlights(cluster, dtype).items():
            # Each 128-row block in a pair computes one outer radius of extra rows.
            # A persistent strip computes every horizontal result exactly once.
            work = [2 * pixels * (2 * k + (k * (k // 2) / 128 if m == PAIR else 0)) for k in ks]
            line(
                ax,
                m,
                [f / b for f, b in zip(work, logical, strict=True)],
                [f / t / 1e6 for f, t in zip(work, times, strict=True)],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.08, 100)
        ax.set_xlabel("Algorithm FLOPs per logical byte (log scale)")
    axes[0].set_ylabel("Algorithm TFLOP/s (log scale)")
    key(fig, axes[0], 0.15, 6)
    save(fig, root, "roofline")


def cluster_sizes(data, root):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), height_ratios=[3.3, 1])
    fig.subplots_adjust(left=0.10, right=0.975, top=0.79, bottom=0.115, hspace=0.79, wspace=0.22)
    heading(
        fig,
        "Larger clusters help most on narrow images",
        "RTX 5080   /   Height 4096   /   63 × 63 filter   /   32 columns per persistent cluster",
    )
    widths = data["width"]["width"]
    for i, dtype in enumerate(PANELS):
        ax, grid = axes[:, i]
        style(ax)
        ax.set_title(dtype.upper(), loc="left", weight="bold", fontsize=11)
        for m in (TWO, *SIZES):
            line(ax, m, widths, medians(data, "width", dtype, m))
        ticks(ax, widths)
        ax.set_xlim(widths[0] / 2**0.5, widths[-1] * 2**0.5)
        ax.set_yscale("log", base=2)
        ax.set_yticks([64, 128, 256, 512, 1024, 2048])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax.set_xlabel("Image width (pixels)")
        baseline = medians(data, "width", dtype, "cuda_sep_persistent")
        grid.set_title("Speedup over two blocks    ·    higher is better", fontsize=9.5, loc="left")
        grid.set_xlim(0, len(widths))
        grid.set_ylim(0, 2)
        grid.set_xticks([j + 0.5 for j in range(len(widths))], widths)
        grid.set_yticks([1.5, 0.5], ["4 blocks", "8 blocks"])
        grid.tick_params(length=0, labelsize=9)
        grid.spines[:].set_visible(False)
        for row, method in enumerate(list(SIZES)[1:]):
            for j, t in enumerate(medians(data, "width", dtype, method)):
                ratio = baseline[j] / t
                color = GREEN if ratio >= 1.4 else "#d6f0e8" if ratio >= 1 else "#fbe8db"
                grid.add_patch(plt.Rectangle((j, 1 - row), 1, 1, fc=color, ec=PAPER, lw=2))
                grid.text(
                    j + 0.5,
                    1.5 - row,
                    f"{ratio:.2f}×",
                    color=PAPER if color == GREEN else INK,
                    ha="center",
                    va="center",
                    weight="bold",
                    fontsize=10,
                )
    axes[0, 0].set_ylabel("Latency (µs, log scale)")
    key(fig, axes[0, 0], 0.065, 4)
    save(fig, root, "cluster_sizes")


def cost(data, root):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.55))
    fig.subplots_adjust(left=0.173, right=0.96, top=0.71, bottom=0.13, wspace=0.15)
    heading(
        fig,
        "Equal arithmetic, different execution times",
        "RTX 5080   /   4096 × 4096   /   FP32   /   63 × 63 filter   /   16 Dec 2026",
    )
    order = (FUSED, PAIR, *SIZES, TWO)
    profiles = data["fp32_k63_profiles"]["4096"]
    counts = [sum(k["ffma"] for k in profiles[m]) / 4096**2 for m in order]
    times = [medians(data, "blocks", "fp32", m)[data["blocks"]["k"].index(63)] for m in order]
    for ax, title, values in zip(
        axes, ["Executed FMAs per pixel", "Median latency (µs)"], [counts, times], strict=True
    ):
        style(ax)
        ax.grid(False)
        ax.grid(axis="x", color=GRID)
        ax.set_title(title, loc="left", weight="bold", fontsize=10.5)
        bars = ax.barh(range(len(order)), values, height=0.57, color=[STYLE[m][1] for m in order])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.21)
        ax.set_yticks([])
        ax.bar_label(bars, fmt="%.2f" if ax is axes[0] else "%.1f", padding=5, fontsize=9)
    axes[0].set_yticks(range(len(order)), [STYLE[m][0] for m in order])
    save(fig, root, "cluster_cost")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/gaussian_blur")
    root.mkdir(parents=True, exist_ok=True)
    (BASE / "figures").mkdir(exist_ok=True)
    base = json.loads(Path(__file__).with_name("measured_summary.json").read_text())
    data = json.loads(TARGET.read_text())
    if base["environment"][0]["gpu"] != data["gpu"]:
        raise ValueError("Cannot compare measurements from different GPUs")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "path",
            "svg.hashsalt": "gaussian-blur",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.labelsize": 9.5,
            "figure.facecolor": PAPER,
        }
    )
    comparison(base, data, root, False)
    comparison(base, data, root, True)
    roofline(base, data, root)
    cluster_sizes(data, root)
    cost(data, root)


if __name__ == "__main__":
    main()
