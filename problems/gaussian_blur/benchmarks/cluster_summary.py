"""Build the checked-in plot data from three runs of each cluster experiment.

python -m problems.gaussian_blur.benchmarks.cluster_summary artifacts/gaussian_blur/cluster_sizes
"""

import csv
import json
import statistics
import sys
from pathlib import Path

SIZES = {"cuda_sep_persistent": 2, "cuda_sep_persistent_4": 4, "cuda_sep_persistent_8": 8}
METHODS = ["cuda_sep_fused", "cuda_sep_2pass", "cuda_sep_cluster", *SIZES]
DTYPES = ("fp32", "fp16")
SWEEP = {"blocks": "ksweep", "square": "nsweep", "width": "strips"}
TARGET = Path(__file__).with_name("cluster_summary.json")


def runs(root, name, gpu, cases):
    """Keep run medians ordered by the runner's case list. Never pool the two 4096² cases."""
    methods = METHODS if name != "width" else ["cuda_sep_2pass", *SIZES]
    series = {d: {m: [] for m in methods} for d in DTYPES}
    dates = []
    for run in (1, 2, 3):
        path = root / f"{name}_{run}.json"
        data = json.loads(path.read_text())
        env, settings = data["environment"], data["settings"]
        dates.append(env["timestamp_utc"])
        if env["gpu"] != gpu or (settings["scope"], settings["warmup"], settings["samples"]) != (
            "device",
            25,
            100,
        ):
            raise ValueError(f"Inconsistent timing protocol or GPU in {path}")
        values = {}
        for row in data["results"]:
            samples = row["raw_latency_us"]
            key = row["dtype"], row["implementation"], cases.index(row["case"])
            if (
                key in values
                or row["status"] != "ok"
                or not row["correctness"]["passed"]
                or len(samples) != settings["samples"]
                or statistics.median(samples) != row["latency_us"]["median"]
            ):
                raise ValueError(f"Invalid sample set for {key} in {path}")
            values[key] = row["latency_us"]["median"]
        for dtype in DTYPES:
            for method in methods:
                series[dtype][method].append(
                    [values.pop((dtype, method, i)) for i in range(len(cases))]
                )
        if values:
            raise ValueError(f"Unexpected cases in {path}")
    return {"timestamp_utc": dates, "run_medians_us": series}


def profile(root, method, width):
    prefix = "" if width == 4096 else "narrow_"
    with (root / f"{prefix}{method}.csv").open() as f:
        rows = list(csv.DictReader(f))[1:]  # skip the units row
    if len(rows) != (2 if method == "cuda_sep_2pass" else 1):
        raise ValueError(f"Unexpected launch count for {method}")
    kernels = []
    for row in rows:
        blocks = int(row["launch__cluster_size"])
        if blocks != SIZES.get(method, 2 if method == "cuda_sep_cluster" else 0):
            raise ValueError(f"Unexpected cluster size for {method}")
        if method in SIZES and "gaussian_blur_persistent" not in row["Kernel Name"]:
            raise ValueError(f"Persistent kernel missing for {method}")
        kernels.append(
            {
                "blocks": blocks,
                "ffma": int(float(row["smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"])),
                "occupancy_pct": float(row["sm__warps_active.avg.pct_of_peak_sustained_active"]),
                "barrier_ratio": float(
                    row["smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"]
                ),
            }
        )
    return kernels


def medians(summary, name, dtype, method):
    data = summary[name]["run_medians_us"][dtype][method]
    return [statistics.median(v) for v in zip(*data, strict=True)]


def bandwidth(summary, dtype, method, sweep="square"):
    """Logical GB/s including one read of the filter, as in cases.py."""
    size = 4 if dtype == "fp32" else 2
    times = medians(summary, sweep, dtype, method)
    if sweep == "square":
        elements = [2 * n * n + 15 * 15 for n in summary[sweep]["side"]]
    elif sweep == "blocks":
        elements = [2 * 4096**2 + k * k for k in summary[sweep]["k"]]
    else:
        raise ValueError(f"Expected square images, got {sweep}")
    return [size * n / t / 1000 for n, t in zip(elements, times, strict=True)]


def main():
    from problems.gaussian_blur.benchmarks.run import KSWEEP, NSWEEP, SWEEPS

    root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/gaussian_blur/cluster_sizes")
    gpu = json.loads((root / "blocks_1.json").read_text())["environment"]["gpu"]
    data = {"gpu": gpu, **{name: runs(root, name, gpu, SWEEPS[key]) for name, key in SWEEP.items()}}
    data["blocks"]["k"] = KSWEEP
    data["square"]["side"] = NSWEEP
    data["width"]["width"] = [c["w"] for c in SWEEPS["strips"]]
    data["fp32_k63_profiles"] = {
        str(w): {m: profile(root, m, w) for m in methods}
        for w, methods in [(4096, METHODS), (512, SIZES)]
    }
    TARGET.write_text(json.dumps(data, indent=2) + "\n")
    for sweep, columns in [
        ("square", [f"{n}²" for n in NSWEEP]),
        ("blocks", [f"K={k}" for k in KSWEEP]),
    ]:
        for dtype in DTYPES:
            print(f"| {dtype.upper()} GB/s | " + " | ".join(columns) + " |")
            print("|---|" + "---:|" * len(columns))
            for method in METHODS:
                cells = " | ".join(f"{v:.0f}" for v in bandwidth(data, dtype, method, sweep))
                print(f"| `{method}` | {cells} |")
            print()


if __name__ == "__main__":
    main()
