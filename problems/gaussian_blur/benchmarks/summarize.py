"""Keep compact, reviewable evidence alongside the docs; raw captures stay in artifacts.

Usage: python -m problems.gaussian_blur.benchmarks.summarize [artifact_dir]

Reads the three runs of each sweep (ksweep_*, nsweep_*, factor_*, factor_memo_*, copy_* and
fma_peak_* JSON from benchmarks/run.py and conv1d's fma_peak.py), the Nsight Compute
raw-page exports (ncu/*.csv), the Nsight Systems GPU traces (nsys/*_cuda_gpu_trace.csv) and
the extension's SASS and resource usage (sass/); writes benchmarks/measured_summary.json and
prints the Markdown tables used in docs/results.md. Every timing is the median of the three
run medians. conv1d's summarize.py, extended for multi-kernel calls, traffic models and
launch gaps.
"""

import csv
import json
import re
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

DIRECT = ("cuda_direct", "cuda_direct_const", "cuda_direct_tile", "triton_direct", "pytorch")
SEPARABLE = ("cuda_sep_2pass", "cuda_sep_2pass_lowp", "cuda_sep_fused", "triton_sep")
ORDER = (*DIRECT[:-1], *SEPARABLE, "pytorch")
TWO_PASS = ("cuda_sep_2pass", "cuda_sep_2pass_lowp", "triton_sep")
SMEM_OPTIN = 101376  # RTX 5080 per-block opt-in limit; fused falls back to 2-pass above it
SCALE = {
    "byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "ns": 1e-3, "us": 1, "usecond": 1,
    "ms": 1e3, "msecond": 1e3, "Ghz": 1, "Mhz": 1e-3, "%": 1,
}  # fmt: skip
SUMMED = (
    "gpu__time_duration.sum", "dram__bytes_op_read.sum", "dram__bytes_op_write.sum",
    "l1tex__lsuin_requests.sum", "l1tex__data_pipe_lsu_wavefronts.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "smsp__inst_executed_pipe_fma.sum", "smsp__inst_executed.sum",
)  # fmt: skip


def number(text):
    return float(text.replace(",", ""))


def element_size(dtype):
    return 4 if dtype == "fp32" else 2


def fused_rows(k):
    """Output rows of the fused tile: 8 * fused_rows_per_thread(KH) in cuda/kernels.cu."""
    return 8 * (4 if k <= 15 else 8 if k <= 47 else 16)


def fused_falls_back(k):
    return (fused_rows(k) + k) * 64 * 4 > SMEM_OPTIN  # fused_smem_bytes


def algorithm_fmas_per_pixel(backend, k):
    """FMAs per output the algorithm needs: K^2 direct, 2K two-pass. The fused kernel also
    recomputes the row pass on its vertical halo, H + K rows per H output rows."""
    if backend in DIRECT:
        return k * k
    if backend == "cuda_sep_fused" and not fused_falls_back(k):
        return k * (fused_rows(k) + k) / fused_rows(k) + k
    return 2 * k


def model_bytes_per_pixel(backend, dtype, k):
    """DRAM bytes per pixel if only compulsory traffic reaches DRAM: image and output once,
    plus a write and a read of the intermediate for the two-pass kernels (FP32, or the
    input dtype for lowp)."""
    e = element_size(dtype)
    if backend in TWO_PASS or (backend == "cuda_sep_fused" and fused_falls_back(k)):
        return 2 * e + 2 * (e if backend == "cuda_sep_2pass_lowp" else 4)
    return 2 * e


def load(root, pattern):
    """{(backend, dtype, side, k): [run medians]}, logical bytes and environments."""
    medians, nbytes, environments = defaultdict(list), {}, []
    for path in sorted(root.glob(pattern)):
        data = json.loads(path.read_text())
        env = data["environment"]
        environments.append(
            {k: env.get(k) for k in ("timestamp_utc", "gpu", "sm_count", "l2_bytes", "commit")}
            | {"file": path.name, "torch": env["packages"].get("torch")}
            | {"triton": env["packages"].get("triton"), "cuda_runtime": env.get("cuda_runtime")}
        )
        for r in data["results"]:
            if r["status"] == "not_implemented":
                continue
            if r["status"] != "ok":
                raise ValueError(f"Failed benchmark in {path.name}: {r}")
            case = r["case"]
            backend = "memcpy" if r["implementation"] == "copy_reference" else r["implementation"]
            if "m" in case:  # 07 · Matrix Copy on a side x side matrix
                key = (f"copy_{backend}", r["dtype"], case["n"], None)
            else:
                key = (backend, r["dtype"], case["w"], case["kw"])
            medians[key].append(r["latency_us"]["median"])
            nbytes[key] = r["logical_bytes"]
    return medians, nbytes, environments


def rows_for(sweep, medians, nbytes):
    rows = []
    for (backend, dtype, side, k), values in sorted(medians.items(), key=str):
        median = statistics.median(values)
        row = dict(
            sweep=sweep, backend=backend, dtype=dtype, side=side, k=k, run_medians_us=values,
            median_us=median, spread=(max(values) - min(values)) / median,
            logical_bytes=nbytes[(backend, dtype, side, k)],
        )  # fmt: skip
        row["effective_gb_s"] = row["logical_bytes"] / median / 1e3
        if k is not None and not backend.startswith(("memcpy", "copy_")):
            pixels = side * side
            row["direct_flops"] = 2 * pixels * k * k
            row["direct_equivalent_tflop_s"] = row["direct_flops"] / median / 1e6
            row["algorithm_flops"] = 2 * pixels * algorithm_fmas_per_pixel(backend, k)
            row["algorithm_tflop_s"] = row["algorithm_flops"] / median / 1e6
            row["algorithm_intensity"] = row["algorithm_flops"] / row["logical_bytes"]
        rows.append(row)
    return rows


def peaks(root):
    runs = [json.loads(p.read_text()) for p in sorted(root.glob("fma_peak_*.json"))]
    if not runs:
        return None
    return dict(
        runs=runs,
        achieved_tflop_s=statistics.median(r["achieved_tflop_s"] for r in runs),
        sm_clock_mhz=statistics.median(r["sm_clock_mhz_median"] for r in runs),
        theoretical_tflop_s=statistics.median(r["theoretical_tflop_s_at_clock"] for r in runs),
    )


def profiles(directory):
    """Every kernel of each capture, and the capture's totals (time, traffic, requests and
    instructions summed over kernels; occupancy figures from its longest kernel)."""
    result = {}
    for path in sorted(directory.glob("*.csv")):
        rows = list(csv.reader(path.open()))
        if len(rows) < 3 or rows[0][0] != "ID":
            raise ValueError(f"Invalid profiler export: {path}")
        headers, units = rows[:2]
        kernels = []
        for row in rows[2:]:
            values = dict(zip(headers, row, strict=True))
            metrics = {}
            for name, unit in zip(headers, units, strict=True):
                if "__" not in name or values[name] in ("", "n/a"):
                    continue
                if name.endswith((".avg", ".max", ".min")) or name.startswith("profiler__"):
                    continue
                try:
                    metrics[name] = number(values[name]) * SCALE.get(unit, 1)
                except ValueError:
                    continue
            kernels.append(dict(kernel=values["Kernel Name"], metrics=metrics))
        total = {m: sum(k["metrics"].get(m, 0) for k in kernels) for m in SUMMED}
        main = max(kernels, key=lambda k: k["metrics"].get("gpu__time_duration.sum", 0))
        time = total["gpu__time_duration.sum"]
        for m in ("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
                  "lts__t_sector_op_read_hit_rate.pct"):  # fmt: skip
            total[m] = sum(
                k["metrics"].get(m, 0) * k["metrics"].get("gpu__time_duration.sum", 0)
                for k in kernels
            ) / max(time, 1e-9)
        result[path.stem] = dict(kernels=kernels, total=total, main=main["metrics"])
    return result


def gpu_traces(directory, calls=20):
    """Per capture of `calls` calls: GPU operations per call, kernel time and span per call,
    and the idle gaps between consecutive operations."""
    result = {}
    for path in sorted(directory.glob("*_cuda_gpu_trace.csv")):
        ops = []
        for row in csv.DictReader(path.open()):
            start, duration = int(row["Start (ns)"]), int(row["Duration (ns)"])
            ops.append((start, start + duration, row["Name"]))
        ops.sort()
        if not ops:
            continue
        kernels = [o for o in ops if not o[2].startswith("[CUDA")]
        gaps = [b[0] - a[1] for a, b in zip(ops, ops[1:], strict=False)]
        result[path.name.removesuffix("_cuda_gpu_trace.csv")] = dict(
            ops_per_call=len(ops) / calls,
            kernels_per_call=len(kernels) / calls,
            memcpys_per_call=(len(ops) - len(kernels)) / calls,
            kernel_us_per_call=sum(e - s for s, e, _ in kernels) / calls / 1e3,
            span_us_per_call=(ops[-1][1] - ops[0][0]) / calls / 1e3,
            median_gap_us=statistics.median(gaps) / 1e3 if gaps else 0.0,
            max_gap_us=max(gaps) / 1e3 if gaps else 0.0,
        )
    return result


def demangle(names):
    if not names or shutil.which("c++filt") is None:
        return {n: n for n in names}
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True)
    return dict(zip(names, out.stdout.splitlines(), strict=True))


def sass(directory):
    """Per kernel: opcode counts that tell where operands come from (LDCU uniform constant
    loads, LDC per-lane constant loads, LDS shared, LDG global), FFMAs, and the resource
    usage line (registers, stack, local spill, shared, constant)."""
    path = directory / "cuda.sass"
    if not path.exists():
        return {}
    counts, current = {}, None
    for line in path.read_text().splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            current = m.group(1)
            counts[current] = Counter()
            continue
        m = re.search(
            r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)\S*\s+([^;]*);", line
        )
        if current and m:
            op, operands = m.groups()
            counts[current][op] += 1
            if "c[0x3]" in operands:  # bank 3: user __constant__ (c_w); bank 0 holds params
                counts[current][f"{op}.c3"] += 1
    usage, pending = {}, None
    resources = directory / "resources.txt"
    if resources.exists():
        for line in resources.read_text().splitlines():
            m = re.search(r"Function (\S+?):", line)
            if m:
                pending = m.group(1)
            elif pending and "REG:" in line:
                usage[pending] = dict(re.findall(r"(\w+(?:\[\d+\])?):(\d+)", line))
                pending = None
    names = demangle(sorted(set(counts) | set(usage)))
    keep = ("LDCU.c3", "LDC.c3", "LDS", "LDG", "STS", "STG", "FFMA", "BAR")
    return {
        names[f]: dict(
            opcodes={op: counts.get(f, Counter())[op] for op in keep},
            resources={k: int(v) for k, v in usage.get(f, {}).items()},
        )
        for f in sorted(set(counts) | set(usage))
    }


def table(header, align, lines):
    return "\n".join([header, align, *lines])


def lookup(rows, sweep, dtype):
    return {
        (r["backend"], r["side"], r["k"]): r
        for r in rows
        if (r["sweep"], r["dtype"]) == (sweep, dtype)
    }


def ksweep_table(rows, dtype, ks, side):
    data = lookup(rows, "ksweep", dtype)
    out = []
    for backend in ORDER:
        cells = []
        for k in ks:
            r = data.get((backend, side, k))
            cells.append(f"{r['median_us']:,.0f}" if r else "—")
        if any(c != "—" for c in cells):
            out.append(f"| `{backend}` | " + " | ".join(cells) + " |")
    best_direct = [
        min((data[(b, side, k)]["median_us"] for b in DIRECT if (b, side, k) in data), default=None)
        for k in ks
    ]
    best_sep = [
        min(
            (data[(b, side, k)]["median_us"] for b in SEPARABLE if (b, side, k) in data),
            default=None,
        )
        for k in ks
    ]
    ratio = [
        f"**{d / s:.1f}×**" if d and s else "—" for d, s in zip(best_direct, best_sep, strict=True)
    ]
    out.append("| best direct / best separable | " + " | ".join(ratio) + " |")
    header = f"| {dtype.upper()} µs, {side}² | " + " | ".join(f"K={k}" for k in ks) + " |"
    return table(header, "|---|" + "---:|" * len(ks), out)


def crossover_table(rows, ks, side):
    """For each direct/separable pair, the smallest K in the sweep from which the separable
    kernel is faster at every larger K."""
    pairs = [
        ("cuda_direct_tile", "cuda_sep_2pass"), ("cuda_direct_tile", "cuda_sep_fused"),
        ("cuda_direct_const", "cuda_sep_2pass"), ("triton_direct", "triton_sep"),
        ("pytorch", "cuda_sep_fused"),
    ]  # fmt: skip
    out = []
    for dtype in ("fp32", "fp16"):
        data = lookup(rows, "ksweep", dtype)
        for direct, sep in pairs:
            speedups = []
            for k in ks:
                d, s = data.get((direct, side, k)), data.get((sep, side, k))
                speedups.append(d["median_us"] / s["median_us"] if d and s else None)
            wins = [k for k, x in zip(ks, speedups, strict=True) if x and x > 1]
            first = next(
                (k for i, k in enumerate(ks) if all(x and x > 1 for x in speedups[i:])), None
            )
            cells = " | ".join(f"{x:.2f}" if x else "—" for x in speedups)
            out.append(f"| {dtype.upper()} | `{sep}` vs `{direct}` | {cells} | {first or 'none'} |")
            del wins
    header = (
        "| dtype | pair (direct time / separable time) | "
        + " | ".join(f"K={k}" for k in ks)
        + " | separable faster from K |"
    )
    return table(header, "|---|---|" + "---:|" * len(ks) + "---:|", out)


def gb_table(rows, sweep, dtype, k):
    data = lookup(rows, sweep, dtype)
    sides = sorted({s for (_, s, kk) in data if kk == k})
    copies = {
        r["side"]: r
        for r in rows
        if r["sweep"] == "copy" and r["dtype"] == dtype and r["backend"] == "copy_cuda_vec"
    }
    out = [
        "| copy `cuda_vec` (ceiling) | "
        + " | ".join(f"{copies[s]['effective_gb_s']:.0f}" if s in copies else "—" for s in sides)
        + " |"
    ]
    for backend in ORDER:
        cells = [
            f"{data[(backend, s, k)]['effective_gb_s']:.0f}" if (backend, s, k) in data else "—"
            for s in sides
        ]
        if any(c != "—" for c in cells):
            out.append(f"| `{backend}` | " + " | ".join(cells) + " |")
    two, fused = "cuda_sep_2pass", "cuda_sep_fused"
    cells = [
        f"{data[(two, s, k)]['median_us'] / data[(fused, s, k)]['median_us']:.2f}"
        if (two, s, k) in data and (fused, s, k) in data else "—"
        for s in sides
    ]  # fmt: skip
    out.append("| time `cuda_sep_2pass` / `cuda_sep_fused` | " + " | ".join(cells) + " |")
    header = f"| {dtype.upper()} GB/s, K={k} | " + " | ".join(f"{s}²" for s in sides) + " |"
    return table(header, "|---|" + "---:|" * len(sides), out)


def ksweep_gb_table(rows, dtype, ks, side):
    data = lookup(rows, "ksweep", dtype)
    copy = next(
        (
            r
            for r in rows
            if r["sweep"] == "copy"
            and r["dtype"] == dtype
            and r["backend"] == "copy_cuda_vec"
            and r["side"] == side
        ),
        None,
    )
    out = (
        [f"| copy `cuda_vec` (ceiling) | {copy['effective_gb_s']:.0f} |" + " |" * (len(ks) - 1)]
        if copy
        else []
    )
    for backend in ORDER:
        cells = [
            f"{data[(backend, side, k)]['effective_gb_s']:.0f}"
            if (backend, side, k) in data
            else "—"
            for k in ks
        ]
        if any(c != "—" for c in cells):
            out.append(f"| `{backend}` | " + " | ".join(cells) + " |")
    header = f"| {dtype.upper()} GB/s, {side}² | " + " | ".join(f"K={k}" for k in ks) + " |"
    return table(header, "|---|" + "---:|" * len(ks), out)


def factor_table(rows):
    real = {(r["backend"], r["side"]): r for r in rows if r["sweep"] == "factor"}
    memo = {(r["backend"], r["side"]): r for r in rows if r["sweep"] == "factor_memo"}
    out = []
    for (backend, side), r in sorted(real.items(), key=lambda x: (x[0][1], ORDER.index(x[0][0]))):
        m = memo.get((backend, side))
        if not m:
            continue
        out.append(
            f"| `{backend}` | {side}², K={r['k']} | {m['median_us']:,.1f} | {r['median_us']:,.1f} "
            f"| {r['median_us'] - m['median_us']:,.1f} | {r['median_us'] / m['median_us']:.1f}× |"
        )
    header = (
        "| backend | case | kernels only µs | with per-call factorization µs | overhead µs "
        "| slowdown |"
    )
    return table(header, "|---|---|---:|---:|---:|---:|", out)


def ncu_table(profiles_, dtype, k, side):
    pixels = side * side
    out = []
    for backend in ORDER:
        p = profiles_.get(f"{backend}_{dtype}_k{k}")
        if not p:
            continue
        t, m = p["total"], p["main"]
        warp_fmas = pixels * algorithm_fmas_per_pixel(backend, k) / 32
        dram = (t["dram__bytes_op_read.sum"] + t["dram__bytes_op_write.sum"]) / pixels
        model = model_bytes_per_pixel(backend, dtype, k)

        def g(name, m=m):
            return m.get(name, float("nan"))

        out.append(
            f"| `{backend}` | {t['gpu__time_duration.sum']:,.0f} | {len(p['kernels'])} "
            f"| {dram:.2f} | {model} | {dram / model:.2f} "
            f"| {t['lts__t_sector_op_read_hit_rate.pct']:.0f} "
            f"| {t['l1tex__lsuin_requests.sum'] / warp_fmas:.3f} "
            f"| {t['l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum'] / warp_fmas:.3f} "
            f"| {t['sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active']:.0f} "
            f"| {t['smsp__inst_executed.sum'] / max(t['smsp__inst_executed_pipe_fma.sum'], 1):.2f} "
            f"| {g('launch__registers_per_thread'):.0f} "
            f"| {g('sm__maximum_warps_per_active_cycle_pct'):.0f} "
            f"| {g('sm__warps_active.avg.pct_of_peak_sustained_active'):.0f} |"
        )
    header = (
        f"| {dtype.upper()} K={k}, {side}² | µs | kernels | DRAM B/px | model B/px | DRAM / model "
        "| L2 read hit % | LSU req / warp-FMA | shared ld wavefr / warp-FMA | FMA pipe % "
        "| inst / FMA-pipe inst | Regs | Theor. occ. % | Warps active % |"
    )
    return table(header, "|---|" + "---:|" * 13, out)


def short_kernel(name):
    for prefix in ("void ", "<unnamed>::", "(anonymous namespace)::"):
        name = name.replace(prefix, "")
    return re.sub(r"\(.*", "", name).replace("c10::", "")


def l2_table(profiles_):
    out = []
    names = sorted(
        (n for n in profiles_ if n.startswith("l2_")), key=lambda n: (int(n.rsplit("_s", 1)[1]), n)
    )
    for name in names:
        backend, side = name[3:].rsplit("_fp32_s", 1)
        for kern in profiles_[name]["kernels"]:
            m = kern["metrics"]
            out.append(
                f"| {side}² | `{backend}` | `{short_kernel(kern['kernel'])}` "
                f"| {m.get('gpu__time_duration.sum', 0):,.0f} "
                f"| {m.get('dram__bytes_op_read.sum', 0) / 1e6:,.1f} "
                f"| {m.get('dram__bytes_op_write.sum', 0) / 1e6:,.1f} "
                f"| {m.get('lts__t_sector_op_read_hit_rate.pct', float('nan')):.0f} "
                f"| {m.get('lts__t_sector_op_write_hit_rate.pct', float('nan')):.0f} |"
            )
    header = (
        "| image | backend | kernel | µs | DRAM read MB | DRAM write MB | L2 read hit % "
        "| L2 write hit % |"
    )
    return table(header, "|---:|---|---|---:|---:|---:|---:|---:|", out)


def nsys_table(traces):
    out = []
    for name, t in sorted(traces.items()):
        backend, rest = name.split("_fp32_")
        out.append(
            f"| `{backend}` | {rest.replace('_', ', ')} | {t['kernels_per_call']:.0f} "
            f"| {t['memcpys_per_call']:.0f} | {t['kernel_us_per_call']:,.1f} "
            f"| {t['span_us_per_call']:,.1f} | {t['median_gap_us']:.1f} | {t['max_gap_us']:.1f} |"
        )
    header = (
        "| backend | case | kernels / call | memcpys / call | kernel µs / call "
        "| GPU span µs / call | median gap µs | max gap µs |"
    )
    return table(header, "|---|---|---:|---:|---:|---:|---:|---:|", out)


def sass_table(kernels):
    out = []
    for name, info in kernels.items():
        o, r = info["opcodes"], info["resources"]
        out.append(
            f"| `{short_kernel(name)}` | {o['LDCU.c3']} | {o['LDC.c3']} | {o['LDS']} | {o['LDG']} "
            f"| {o['FFMA']} | {r.get('REG', '—')} | {r.get('LOCAL', '—')} "
            f"| {r.get('SHARED', '—')} |"
        )
    header = (
        "| kernel | LDCU c[0x3] (uniform) | LDC c[0x3] (per lane) | LDS | LDG | FFMA | REG "
        "| LOCAL (spill) | SHARED |"
    )
    return table(header, "|---|---:|---:|---:|---:|---:|---:|---:|---:|", out)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/gaussian_blur")
    environments, rows, sweeps = [], [], {}
    for sweep in ("ksweep", "nsweep", "factor", "factor_memo", "copy"):
        medians, nbytes, env = load(root, f"{sweep}_[0-9].json")
        environments += env
        sweeps[sweep] = rows_for(sweep, medians, nbytes)
        rows += sweeps[sweep]
    peak = peaks(root)
    profiles_ = profiles(root / "ncu") if (root / "ncu").exists() else {}
    traces = gpu_traces(root / "nsys") if (root / "nsys").exists() else {}
    kernels = sass(root / "sass")
    target = Path(__file__).parent / "measured_summary.json"
    target.write_text(
        json.dumps(
            dict(
                environment=environments,
                fma_peak=peak,
                benchmarks=rows,
                profiles=profiles_,
                launches=traces,
                sass=kernels,
            ),
            indent=2,
        )  # fmt: skip
        + "\n"
    )
    ks = sorted({r["k"] for r in sweeps["ksweep"]})
    side = sweeps["ksweep"][0]["side"] if sweeps["ksweep"] else 4096
    if peak:
        print(
            f"FMA peak: achieved {peak['achieved_tflop_s']:.2f} TFLOP/s at "
            f"{peak['sm_clock_mhz']:.0f} MHz (theoretical {peak['theoretical_tflop_s']:.2f})"
        )
    for dtype in ("fp32", "fp16"):
        print(f"\n### K sweep {dtype}\n\n{ksweep_table(rows, dtype, ks, side)}")
        print(f"\n{ksweep_gb_table(rows, dtype, ks, side)}")
    print(f"\n### Crossover\n\n{crossover_table(rows, ks, side)}")
    k_n = sweeps["nsweep"][0]["k"] if sweeps["nsweep"] else 15
    for dtype in ("fp32", "fp16"):
        print(f"\n### Size sweep {dtype}\n\n{gb_table(rows, 'nsweep', dtype, k_n)}")
    print(f"\n### Factorization cost\n\n{factor_table(rows)}")
    for dtype in ("fp32", "fp16"):
        for k in (3, 7, 15, 63):
            if any(n.endswith(f"_{dtype}_k{k}") for n in profiles_):
                print(f"\n### ncu {dtype} K={k}\n\n{ncu_table(profiles_, dtype, k, 4096)}")
    if any(n.startswith("l2_") for n in profiles_):
        print(f"\n### Intermediate across L2 (K=15, FP32)\n\n{l2_table(profiles_)}")
    if traces:
        print(f"\n### Launches (nsys, 20 calls)\n\n{nsys_table(traces)}")
    if kernels:
        print(f"\n### SASS\n\n{sass_table(kernels)}")
    spreads = sorted(r["spread"] for r in rows)
    if spreads:
        print(
            f"\nrun-median spread: median {statistics.median(spreads):.1%}, "
            f"max {spreads[-1]:.1%}, {sum(s > 0.05 for s in spreads)} of {len(spreads)} over 5%"
        )


if __name__ == "__main__":
    main()
