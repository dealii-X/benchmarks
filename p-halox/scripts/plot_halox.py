#!/usr/bin/env python3
"""Parse p-halox (deal.II) stdout/Slurm logs or CSVs and plot duration & aggregate BW.

Key capabilities:
- Accepts raw stdout logs, concatenated Slurm outputs (`slurm-*.out`),
  directories, and CSVs (from `./p-halox --csv` or this script), plus
  optional `LABEL=path` custom tags.
- Deduplicates overlapping log + CSV inputs for the same run (preferring CSV
  precision) and recomputes `agg_bw_gbps` from full-precision `comm_bytes` and
  `max_time_s` when parsing logs.
- Pure Python stdlib when running `--csv out.csv --no-plot` (lazy `matplotlib`
  import), so log parsing works on minimal HPC nodes without matplotlib.
- Generates log-log duration and aggregate bandwidth figures (`phalox_duration`,
  `phalox_bandwidth`) using pure SI units (`kB = 1000 B`, `GB/s = 10^9 B/s`),
  with median-of-reps as primary and optional `--rank-band` / `--show-best`.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

CSV_COLUMNS: Tuple[str, ...] = (
    "tag",
    "source",
    "run_index",
    "hostname",
    "mpi_library",
    "kokkos_version",
    "n_ranks",
    "ranks_per_node",
    "ranks_per_gpu",
    "gpu_id",
    "n_threads",
    "degree",
    "components",
    "ghost_set",
    "precision",
    "memory_space",
    "device_mpi",
    "warmup",
    "iters",
    "reps",
    "barrier_each",
    "cycle",
    "cells",
    "dofs",
    "dofs_per_rank",
    "setup_s",
    "owned_avg",
    "ghost_min",
    "ghost_avg",
    "ghost_max",
    "import_min",
    "import_avg",
    "import_max",
    "recv_neigh_min",
    "recv_neigh_avg",
    "recv_neigh_max",
    "send_neigh_min",
    "send_neigh_avg",
    "send_neigh_max",
    "msg_min_kb",
    "msg_avg_kb",
    "msg_max_kb",
    "comm_bytes",
    "op",
    "min_time_s",
    "min_rank",
    "avg_time_s",
    "max_time_s",
    "max_rank",
    "best_max_s",
    "agg_bw_gbps",
)

OP_ORDER: Tuple[str, ...] = ("update", "compress", "roundtrip")

SKIP_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".png",
        ".svg",
        ".eps",
        ".jpg",
        ".jpeg",
        ".gif",
        ".pyc",
        ".pyo",
        ".o",
        ".a",
        ".so",
        ".dylib",
        ".exe",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
    }
)

BINARY_MAGIC_PREFIXES: Tuple[bytes, ...] = (
    b"\x7fELF",
    b"%PDF-",
    b"\x89PNG",
    b"PK\x03\x04",
    b"\x1f\x8b",
    b"\xfd7zXZ",
    b"BZh",
    b"\x89HDF",
)

# Colorblind-safe Okabe-Ito / Paul Tol palette
PALETTE: Tuple[str, ...] = (
    "#0072B2",  # deep blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # amber
    "#56B4E9",  # sky blue
    "#7A5195",  # violet
    "#332288",  # navy
)

OP_STYLES: Dict[str, Tuple[object, str, str]] = {
    "roundtrip": ("-", "o", "roundtrip (update+compress+zero)"),
    "update": ((0, (4.0, 2.0)), "s", "update_ghost_values"),
    "compress": ((0, (1.5, 1.8)), "^", "compress(add)"),
}

FLOAT_RE = r"(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:nan|inf)(?:inity)?)"

RE_MPIRUN_TAG = re.compile(r"^\[[\d,]+\]<(stdout|stderr)>:(.*)$")
RE_SRUN_LABEL = re.compile(r"^\s*(\d+):(?: (.*)|\s*)$")

RE_SETTINGS_START = re.compile(r"^\s*Settings of parameters:\s*$")
RE_BENCHMARK = re.compile(r"^\s*Benchmark:\s*p-halox\b")
RE_KOKKOS_VER = re.compile(r"^\s*Kokkos version:\s*(.+?)\s*$")
RE_MPI_LIB = re.compile(r"^\s*MPI library:\s*(.+?)\s*$")
RE_HOSTNAME = re.compile(r"^\s*Hostname(?:\s*\(rank 0\))?:\s*(.+?)\s*$")
RE_MPI_RANKS = re.compile(r"^\s*Number of MPI ranks:\s*(\d+)\s*$")
RE_RANKS_NODE = re.compile(r"^\s*Max ranks / node:\s*(\d+)\s*$")
RE_RANKS_GPU = re.compile(r"^\s*Max ranks / GPU:\s*(\d+)\s*$")
RE_GPU_DEV = re.compile(r"^\s*GPU device(?:\s*\(rank 0\))?:\s*id=(-?\d+)")
RE_CPU_THREADS = re.compile(r"^\s*CPU threads / rank:\s*(\d+)\s*$")
RE_DEGREE = re.compile(r"^\s*Polynomial degree:\s*(\d+)\s*$")
RE_COMPONENTS = re.compile(r"^\s*FE components:\s*(\d+)\s*$")
RE_GHOST_SET = re.compile(r"^\s*Ghost DoF set:\s*(\S+)\s*$")
RE_PRECISION = re.compile(r"^\s*Precision:\s*(\S+)\s*$")
RE_MEMORY_SPACE = re.compile(r"^\s*Memory space:\s*(\S+)")
RE_DEVICE_MPI = re.compile(r"^\s*deal\.II device MPI:\s*(\S+)")
RE_WARMUP_ITERS_REPS = re.compile(
    r"^\s*Warmup / Iters / Reps:\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\b"
)
RE_BARRIER_EACH = re.compile(
    r"^\s*Barrier each iter:\s*(true|false)\b", re.IGNORECASE
)
RE_RUN_TAG = re.compile(r"^\s*Run tag:\s*(.+?)\s*$")

RE_CYCLE = re.compile(r"^\s*Cycle\s+(\d+)\s*$")
RE_SETUP_S = re.compile(rf"^\s*Setup wall time:\s*({FLOAT_RE})\s*s\s*$")
RE_OWNED = re.compile(
    rf"^\s*Owned DoFs \(min/avg/max\):\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})\s*$"
)
RE_GHOST = re.compile(
    rf"^\s*Ghost DoFs \(min/avg/max\):\s*({FLOAT_RE})(?:\s*\[p\d+\])?\s*/\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})(?:\s*\[p\d+\])?\s*$"
)
RE_IMPORT = re.compile(
    rf"^\s*Import DoFs \(min/avg/max\):\s*({FLOAT_RE})(?:\s*\[p\d+\])?\s*/\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})(?:\s*\[p\d+\])?\s*$"
)
RE_NEIGH = re.compile(
    rf"^\s*Neighbors \(min/avg/max\):\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})\s*\(recv\)\s*\|\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})\s*\(send\)\s*$"
)
RE_MSG_KB = re.compile(
    rf"peer msg \(min/avg/max\):\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})\s*/\s*({FLOAT_RE})\s*kB\s*$",
    re.IGNORECASE,
)
RE_PHALOX_LINE = re.compile(r"^\s*PHALOX\s+(.+)$")


@dataclass
class HaloxRecord:
    op: str
    cycle: int
    cells: int
    dofs: int
    dofs_per_rank: float
    comm_bytes: int
    min_time_s: float
    min_rank: int
    avg_time_s: float
    max_time_s: float
    max_rank: int
    best_max_s: float
    agg_bw_gbps: float
    setup_s: Optional[float] = None
    owned_avg: Optional[float] = None
    ghost_min: Optional[float] = None
    ghost_avg: Optional[float] = None
    ghost_max: Optional[float] = None
    import_min: Optional[float] = None
    import_avg: Optional[float] = None
    import_max: Optional[float] = None
    recv_neigh_min: Optional[float] = None
    recv_neigh_avg: Optional[float] = None
    recv_neigh_max: Optional[float] = None
    send_neigh_min: Optional[float] = None
    send_neigh_avg: Optional[float] = None
    send_neigh_max: Optional[float] = None
    msg_min_kb: Optional[float] = None
    msg_avg_kb: Optional[float] = None
    msg_max_kb: Optional[float] = None


@dataclass
class RunSeries:
    source: str
    from_csv: bool = False
    run_index: int = 1
    tag: Optional[str] = None
    hostname: str = ""
    mpi_library: str = ""
    kokkos_version: str = ""
    n_ranks: int = 1
    ranks_per_node: Optional[int] = None
    ranks_per_gpu: Optional[int] = None
    gpu_id: Optional[int] = None
    n_threads: Optional[int] = None
    degree: Optional[int] = None
    components: int = 1
    ghost_set: str = "active"
    precision: str = "fp64"
    memory_space: str = "device"
    device_mpi: str = ""
    warmup: Optional[int] = None
    iters: Optional[int] = None
    reps: Optional[int] = None
    barrier_each: Optional[bool] = None
    records: List[HaloxRecord] = field(default_factory=list)


def _strip_mpi_prefix(line: str) -> Optional[str]:
    m = RE_MPIRUN_TAG.match(line)
    if m:
        if m.group(1) != "stdout":
            return None
        return m.group(2)
    m = RE_SRUN_LABEL.match(line)
    if m:
        if int(m.group(1)) != 0:
            return None
        return m.group(2) or ""
    return line


def _is_probably_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(4096)
    except OSError:
        return True
    if not chunk:
        return False
    for magic in BINARY_MAGIC_PREFIXES:
        if chunk.startswith(magic):
            return True
    return b"\x00" in chunk


def _opt_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _opt_int(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _opt_bool(raw: Optional[str]) -> Optional[bool]:
    if raw is None:
        return None
    s = raw.strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _fmt(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return f"{val:.10g}"
    return str(val)


def _compute_bw_gbps(comm_bytes: int, max_time_s: float) -> float:
    if comm_bytes > 0 and max_time_s > 0.0:
        return float(comm_bytes) / (max_time_s * 1e9)
    return 0.0


def parse_log_file(path: Path, tag: Optional[str] = None) -> List[RunSeries]:
    """Parse one raw stdout/Slurm log file, supporting multiple concatenated runs."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"Warning: could not read {path}: {exc}", file=sys.stderr)
        return []

    runs: List[RunSeries] = []
    run_counter = 0
    current: Optional[RunSeries] = None
    cycle_meta: Dict[str, Optional[float]] = {}

    def flush_current() -> None:
        nonlocal current
        if current is not None and current.records:
            current.records.sort(
                key=lambda r: (
                    OP_ORDER.index(r.op) if r.op in OP_ORDER else 99,
                    r.dofs,
                    r.cycle,
                )
            )
            runs.append(current)
        current = None

    def start_new_run() -> RunSeries:
        nonlocal run_counter, current, cycle_meta
        flush_current()
        run_counter += 1
        cycle_meta = {}
        current = RunSeries(
            source=str(path), from_csv=False, run_index=run_counter, tag=tag
        )
        return current

    for raw_line in text.splitlines():
        stripped = _strip_mpi_prefix(raw_line.rstrip("\r\n"))
        if stripped is None:
            continue
        line = stripped

        if RE_SETTINGS_START.match(line):
            start_new_run()
            continue

        m_phalox = RE_PHALOX_LINE.match(line)
        if m_phalox:
            if current is None:
                start_new_run()
            assert current is not None
            kv: Dict[str, str] = {}
            for token in m_phalox.group(1).split():
                if "=" in token:
                    k, v = token.split("=", 1)
                    kv[k] = v

            op = kv.get("op", "").strip().lower()
            p_val = _opt_int(kv.get("P"))
            cycle = _opt_int(kv.get("cycle"))
            cells = _opt_int(kv.get("cells"))
            dofs = _opt_int(kv.get("dofs"))
            dofs_pr = _opt_float(kv.get("dofs_per_rank"))
            comm_bytes = _opt_int(kv.get("comm_bytes"))
            min_t = _opt_float(kv.get("min_time_s"))
            min_r = _opt_int(kv.get("min_rank")) or 0
            avg_t = _opt_float(kv.get("avg_time_s"))
            max_t = _opt_float(kv.get("max_time_s"))
            max_r = _opt_int(kv.get("max_rank")) or 0
            best_t = _opt_float(kv.get("best_max_s"))
            recv_n = _opt_float(kv.get("recv_neigh_avg"))
            send_n = _opt_float(kv.get("send_neigh_avg"))

            if (
                not op
                or cycle is None
                or cells is None
                or dofs is None
                or comm_bytes is None
                or min_t is None
                or avg_t is None
                or max_t is None
            ):
                continue

            if p_val and p_val > 0:
                current.n_ranks = p_val
            if dofs_pr is None:
                dofs_pr = dofs / float(max(1, current.n_ranks))
            if best_t is None:
                best_t = max_t

            # Recompute BW from full-precision bytes & max_time_s (no 4-decimal log drift)
            bw = _compute_bw_gbps(comm_bytes, max_t)

            rec = HaloxRecord(
                op=op,
                cycle=cycle,
                cells=cells,
                dofs=dofs,
                dofs_per_rank=dofs_pr,
                comm_bytes=comm_bytes,
                min_time_s=min_t,
                min_rank=min_r,
                avg_time_s=avg_t,
                max_time_s=max_t,
                max_rank=max_r,
                best_max_s=best_t,
                agg_bw_gbps=bw,
                setup_s=cycle_meta.get("setup_s"),
                owned_avg=cycle_meta.get("owned_avg"),
                ghost_min=cycle_meta.get("ghost_min"),
                ghost_avg=cycle_meta.get("ghost_avg"),
                ghost_max=cycle_meta.get("ghost_max"),
                import_min=cycle_meta.get("import_min"),
                import_avg=cycle_meta.get("import_avg"),
                import_max=cycle_meta.get("import_max"),
                recv_neigh_min=cycle_meta.get("recv_neigh_min"),
                recv_neigh_avg=cycle_meta.get("recv_neigh_avg", recv_n),
                recv_neigh_max=cycle_meta.get("recv_neigh_max"),
                send_neigh_min=cycle_meta.get("send_neigh_min"),
                send_neigh_avg=cycle_meta.get("send_neigh_avg", send_n),
                send_neigh_max=cycle_meta.get("send_neigh_max"),
                msg_min_kb=cycle_meta.get("msg_min_kb"),
                msg_avg_kb=cycle_meta.get("msg_avg_kb"),
                msg_max_kb=cycle_meta.get("msg_max_kb"),
            )
            current.records.append(rec)
            continue

        if current is None:
            continue

        if RE_BENCHMARK.match(line):
            continue

        m = RE_KOKKOS_VER.match(line)
        if m:
            current.kokkos_version = m.group(1)
            continue

        m = RE_MPI_LIB.match(line)
        if m:
            current.mpi_library = m.group(1)
            continue

        m = RE_HOSTNAME.match(line)
        if m:
            current.hostname = m.group(1)
            continue

        m = RE_MPI_RANKS.match(line)
        if m:
            current.n_ranks = int(m.group(1))
            continue

        m = RE_RANKS_NODE.match(line)
        if m:
            current.ranks_per_node = int(m.group(1))
            continue

        m = RE_RANKS_GPU.match(line)
        if m:
            current.ranks_per_gpu = int(m.group(1))
            continue

        m = RE_GPU_DEV.match(line)
        if m:
            current.gpu_id = int(m.group(1))
            continue

        m = RE_CPU_THREADS.match(line)
        if m:
            current.n_threads = int(m.group(1))
            continue

        m = RE_DEGREE.match(line)
        if m:
            current.degree = int(m.group(1))
            continue

        m = RE_COMPONENTS.match(line)
        if m:
            current.components = int(m.group(1))
            continue

        m = RE_GHOST_SET.match(line)
        if m:
            current.ghost_set = m.group(1).lower()
            continue

        m = RE_PRECISION.match(line)
        if m:
            current.precision = m.group(1).lower()
            continue

        m = RE_MEMORY_SPACE.match(line)
        if m:
            current.memory_space = m.group(1).lower()
            continue

        m = RE_DEVICE_MPI.match(line)
        if m:
            current.device_mpi = m.group(1).lower()
            continue

        m = RE_WARMUP_ITERS_REPS.match(line)
        if m:
            current.warmup = int(m.group(1))
            current.iters = int(m.group(2))
            current.reps = int(m.group(3))
            continue

        m = RE_BARRIER_EACH.match(line)
        if m:
            current.barrier_each = m.group(1).lower() == "true"
            continue

        m = RE_RUN_TAG.match(line)
        if m:
            if not current.tag:
                current.tag = m.group(1)
            continue

        if RE_CYCLE.match(line):
            cycle_meta = {}
            continue

        m = RE_SETUP_S.match(line)
        if m:
            cycle_meta["setup_s"] = _opt_float(m.group(1))
            continue

        m = RE_OWNED.match(line)
        if m:
            cycle_meta["owned_avg"] = _opt_float(m.group(2))
            continue

        m = RE_GHOST.match(line)
        if m:
            cycle_meta["ghost_min"] = _opt_float(m.group(1))
            cycle_meta["ghost_avg"] = _opt_float(m.group(2))
            cycle_meta["ghost_max"] = _opt_float(m.group(3))
            continue

        m = RE_IMPORT.match(line)
        if m:
            cycle_meta["import_min"] = _opt_float(m.group(1))
            cycle_meta["import_avg"] = _opt_float(m.group(2))
            cycle_meta["import_max"] = _opt_float(m.group(3))
            continue

        m = RE_NEIGH.match(line)
        if m:
            cycle_meta["recv_neigh_min"] = _opt_float(m.group(1))
            cycle_meta["recv_neigh_avg"] = _opt_float(m.group(2))
            cycle_meta["recv_neigh_max"] = _opt_float(m.group(3))
            cycle_meta["send_neigh_min"] = _opt_float(m.group(4))
            cycle_meta["send_neigh_avg"] = _opt_float(m.group(5))
            cycle_meta["send_neigh_max"] = _opt_float(m.group(6))
            continue

        m = RE_MSG_KB.search(line)
        if m:
            cycle_meta["msg_min_kb"] = _opt_float(m.group(1))
            cycle_meta["msg_avg_kb"] = _opt_float(m.group(2))
            cycle_meta["msg_max_kb"] = _opt_float(m.group(3))
            continue

    flush_current()
    return runs


def parse_csv_file(path: Path, override_tag: Optional[str] = None) -> List[RunSeries]:
    """Read back a tidy CSV written by `./p-halox --csv` or this script."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if (
                not reader.fieldnames
                or "op" not in reader.fieldnames
                or "max_time_s" not in reader.fieldnames
            ):
                return []

            grouped: Dict[Tuple[object, ...], RunSeries] = {}
            for row in reader:
                op = (row.get("op") or "").strip().lower()
                dofs = _opt_int(row.get("dofs"))
                cells = _opt_int(row.get("cells"))
                cycle = _opt_int(row.get("cycle"))
                comm_bytes = _opt_int(row.get("comm_bytes"))
                min_t = _opt_float(row.get("min_time_s"))
                avg_t = _opt_float(row.get("avg_time_s"))
                max_t = _opt_float(row.get("max_time_s"))
                if (
                    not op
                    or dofs is None
                    or cells is None
                    or cycle is None
                    or comm_bytes is None
                    or min_t is None
                    or avg_t is None
                    or max_t is None
                ):
                    continue

                hostname = (row.get("hostname") or "").strip()
                mpi_library = (row.get("mpi_library") or "").strip()
                kokkos_version = (row.get("kokkos_version") or "").strip()
                n_ranks = _opt_int(row.get("n_ranks")) or 1
                ranks_per_node = _opt_int(row.get("ranks_per_node"))
                ranks_per_gpu = _opt_int(row.get("ranks_per_gpu"))
                gpu_id = _opt_int(row.get("gpu_id"))
                n_threads = _opt_int(row.get("n_threads"))
                degree = _opt_int(row.get("degree"))
                components = _opt_int(row.get("components")) or 1
                ghost_set = (row.get("ghost_set") or "active").strip().lower()
                precision = (row.get("precision") or "fp64").strip().lower()
                memory_space = (row.get("memory_space") or "device").strip().lower()
                device_mpi = (row.get("device_mpi") or "").strip().lower()
                warmup = _opt_int(row.get("warmup"))
                iters = _opt_int(row.get("iters"))
                reps = _opt_int(row.get("reps"))
                barrier_each = _opt_bool(row.get("barrier_each"))

                row_tag = (row.get("tag") or "").strip() or None
                if override_tag:
                    eff_tag = (
                        f"{override_tag} · {row_tag}"
                        if (row_tag and row_tag != override_tag)
                        else override_tag
                    )
                else:
                    eff_tag = row_tag

                source = (row.get("source") or str(path)).strip()
                run_index = _opt_int(row.get("run_index")) or 1

                key = (
                    eff_tag,
                    source,
                    run_index,
                    n_ranks,
                    degree,
                    components,
                    ghost_set,
                    precision,
                    memory_space,
                    device_mpi,
                    barrier_each,
                )
                series = grouped.get(key)
                if series is None:
                    series = RunSeries(
                        source=source,
                        from_csv=True,
                        run_index=run_index,
                        tag=eff_tag,
                        hostname=hostname,
                        mpi_library=mpi_library,
                        kokkos_version=kokkos_version,
                        n_ranks=n_ranks,
                        ranks_per_node=ranks_per_node,
                        ranks_per_gpu=ranks_per_gpu,
                        gpu_id=gpu_id,
                        n_threads=n_threads,
                        degree=degree,
                        components=components,
                        ghost_set=ghost_set,
                        precision=precision,
                        memory_space=memory_space,
                        device_mpi=device_mpi,
                        warmup=warmup,
                        iters=iters,
                        reps=reps,
                        barrier_each=barrier_each,
                    )
                    grouped[key] = series

                dofs_pr = _opt_float(row.get("dofs_per_rank"))
                if dofs_pr is None:
                    dofs_pr = dofs / float(max(1, n_ranks))

                best_t = _opt_float(row.get("best_max_s"))
                if best_t is None:
                    best_t = max_t

                bw = _compute_bw_gbps(comm_bytes, max_t)

                rec = HaloxRecord(
                    op=op,
                    cycle=cycle,
                    cells=cells,
                    dofs=dofs,
                    dofs_per_rank=dofs_pr,
                    comm_bytes=comm_bytes,
                    min_time_s=min_t,
                    min_rank=_opt_int(row.get("min_rank")) or 0,
                    avg_time_s=avg_t,
                    max_time_s=max_t,
                    max_rank=_opt_int(row.get("max_rank")) or 0,
                    best_max_s=best_t,
                    agg_bw_gbps=bw,
                    setup_s=_opt_float(row.get("setup_s")),
                    owned_avg=_opt_float(row.get("owned_avg")),
                    ghost_min=_opt_float(row.get("ghost_min")),
                    ghost_avg=_opt_float(row.get("ghost_avg")),
                    ghost_max=_opt_float(row.get("ghost_max")),
                    import_min=_opt_float(row.get("import_min")),
                    import_avg=_opt_float(row.get("import_avg")),
                    import_max=_opt_float(row.get("import_max")),
                    recv_neigh_min=_opt_float(row.get("recv_neigh_min")),
                    recv_neigh_avg=_opt_float(row.get("recv_neigh_avg")),
                    recv_neigh_max=_opt_float(row.get("recv_neigh_max")),
                    send_neigh_min=_opt_float(row.get("send_neigh_min")),
                    send_neigh_avg=_opt_float(row.get("send_neigh_avg")),
                    send_neigh_max=_opt_float(row.get("send_neigh_max")),
                    msg_min_kb=_opt_float(row.get("msg_min_kb")),
                    msg_avg_kb=_opt_float(row.get("msg_avg_kb")),
                    msg_max_kb=_opt_float(row.get("msg_max_kb")),
                )
                series.records.append(rec)

            for series in grouped.values():
                series.records.sort(
                    key=lambda r: (
                        OP_ORDER.index(r.op) if r.op in OP_ORDER else 99,
                        r.dofs,
                        r.cycle,
                    )
                )
            return list(grouped.values())
    except OSError as exc:
        print(f"Warning: could not read CSV {path}: {exc}", file=sys.stderr)
        return []


def _runs_are_same_measurement(a: RunSeries, b: RunSeries) -> bool:
    if (
        a.tag != b.tag
        or a.n_ranks != b.n_ranks
        or a.degree != b.degree
        or a.components != b.components
        or a.ghost_set != b.ghost_set
        or a.precision != b.precision
        or a.memory_space != b.memory_space
        or a.barrier_each != b.barrier_each
        or len(a.records) != len(b.records)
    ):
        return False
    for ra, rb in zip(a.records, b.records):
        if (
            ra.op != rb.op
            or ra.cycle != rb.cycle
            or ra.dofs != rb.dofs
            or ra.comm_bytes != rb.comm_bytes
        ):
            return False
        if not math.isclose(ra.max_time_s, rb.max_time_s, rel_tol=1e-4, abs_tol=1e-12):
            return False
    return True


def deduplicate_runs(runs: Sequence[RunSeries]) -> Tuple[List[RunSeries], int]:
    """Drop duplicate runs (e.g. raw log + its exported CSV), preferring CSV."""
    deduped: List[RunSeries] = []
    dropped = 0
    for candidate in runs:
        replaced = False
        duplicate = False
        for idx, existing in enumerate(deduped):
            if _runs_are_same_measurement(existing, candidate):
                duplicate = True
                # Prefer full-precision CSV over formatted stdout log
                if candidate.from_csv and not existing.from_csv:
                    deduped[idx] = candidate
                    replaced = True
                break
        if not duplicate:
            deduped.append(candidate)
        else:
            dropped += 1
            _ = replaced
    return deduped, dropped


def write_csv(runs: Sequence[RunSeries], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for run in runs:
            for rec in run.records:
                writer.writerow(
                    [
                        _fmt(run.tag),
                        _fmt(run.source),
                        _fmt(run.run_index),
                        _fmt(run.hostname),
                        _fmt(run.mpi_library),
                        _fmt(run.kokkos_version),
                        _fmt(run.n_ranks),
                        _fmt(run.ranks_per_node),
                        _fmt(run.ranks_per_gpu),
                        _fmt(run.gpu_id),
                        _fmt(run.n_threads),
                        _fmt(run.degree),
                        _fmt(run.components),
                        _fmt(run.ghost_set),
                        _fmt(run.precision),
                        _fmt(run.memory_space),
                        _fmt(run.device_mpi),
                        _fmt(run.warmup),
                        _fmt(run.iters),
                        _fmt(run.reps),
                        _fmt(run.barrier_each),
                        _fmt(rec.cycle),
                        _fmt(rec.cells),
                        _fmt(rec.dofs),
                        _fmt(rec.dofs_per_rank),
                        _fmt(rec.setup_s),
                        _fmt(rec.owned_avg),
                        _fmt(rec.ghost_min),
                        _fmt(rec.ghost_avg),
                        _fmt(rec.ghost_max),
                        _fmt(rec.import_min),
                        _fmt(rec.import_avg),
                        _fmt(rec.import_max),
                        _fmt(rec.recv_neigh_min),
                        _fmt(rec.recv_neigh_avg),
                        _fmt(rec.recv_neigh_max),
                        _fmt(rec.send_neigh_min),
                        _fmt(rec.send_neigh_avg),
                        _fmt(rec.send_neigh_max),
                        _fmt(rec.msg_min_kb),
                        _fmt(rec.msg_avg_kb),
                        _fmt(rec.msg_max_kb),
                        _fmt(rec.comm_bytes),
                        _fmt(rec.op),
                        _fmt(rec.min_time_s),
                        _fmt(rec.min_rank),
                        _fmt(rec.avg_time_s),
                        _fmt(rec.max_time_s),
                        _fmt(rec.max_rank),
                        _fmt(rec.best_max_s),
                        _fmt(rec.agg_bw_gbps),
                    ]
                )
                count += 1
    return count


def parse_input_spec(spec: str) -> Tuple[Optional[str], Path]:
    direct = Path(spec).expanduser()
    if direct.exists():
        return None, direct
    if "=" in spec:
        tag_part, path_part = spec.split("=", 1)
        tag = tag_part.strip()
        if tag and path_part.strip():
            return tag, Path(path_part.strip()).expanduser()
    return None, direct


def load_inputs(specs: Sequence[str]) -> Tuple[List[RunSeries], int]:
    runs: List[RunSeries] = []
    for spec in specs:
        tag, path = parse_input_spec(spec)
        if not path.exists():
            print(f"Warning: path not found: {path}", file=sys.stderr)
            continue

        files: List[Path] = []
        if path.is_dir():
            for p in sorted(path.rglob("*")):
                if (
                    p.is_file()
                    and not any(part.startswith(".") for part in p.relative_to(path).parts)
                    and p.suffix.lower() not in SKIP_EXTENSIONS
                    and not _is_probably_binary(p)
                ):
                    files.append(p)
        else:
            files = [path]

        for f in files:
            if f.suffix.lower() == ".csv":
                parsed = parse_csv_file(f, override_tag=tag)
                if parsed:
                    runs.extend(parsed)
                    continue
            runs.extend(parse_log_file(f, tag=tag))
    return deduplicate_runs(runs)


def build_series_label(run: RunSeries, all_runs: Sequence[RunSeries]) -> str:
    parts: List[str] = []
    tag_lower = (run.tag or "").lower()
    if run.tag:
        parts.append(run.tag)

    def differs(getter) -> bool:
        vals = {getter(r) for r in all_runs}
        return len(vals) > 1

    def add_if_new(token: str) -> None:
        if token.lower() not in tag_lower and token not in parts:
            parts.append(token)

    if differs(lambda r: r.n_ranks) or not parts:
        add_if_new(f"P={run.n_ranks}")
    if run.degree is not None and (differs(lambda r: r.degree) or not parts):
        add_if_new(f"p={run.degree}")
    if differs(lambda r: r.components):
        add_if_new(f"c={run.components}")
    if differs(lambda r: r.ghost_set):
        add_if_new(run.ghost_set)
    if differs(lambda r: r.memory_space):
        add_if_new(run.memory_space)
    if differs(lambda r: r.precision):
        add_if_new(run.precision)
    if differs(lambda r: r.barrier_each) and run.barrier_each:
        add_if_new("barrier-each")

    return " | ".join(parts)


def build_shared_subtitle(runs: Sequence[RunSeries]) -> str:
    if not runs:
        return ""
    shared: List[str] = []

    def common(getter):
        vals = {getter(r) for r in runs}
        return next(iter(vals)) if len(vals) == 1 else None

    p_ranks = common(lambda r: r.n_ranks)
    if p_ranks is not None:
        shared.append(f"P={p_ranks}")
    deg = common(lambda r: r.degree)
    if deg is not None:
        shared.append(f"p={deg}")
    comp = common(lambda r: r.components)
    if comp is not None:
        shared.append(f"c={comp}")
    gset = common(lambda r: r.ghost_set)
    if gset is not None:
        shared.append(gset)
    mspace = common(lambda r: r.memory_space)
    if mspace is not None:
        shared.append(mspace)
    prec = common(lambda r: r.precision)
    if prec is not None:
        shared.append(prec)

    return f" ({', '.join(shared)})" if shared else ""


def get_x_value(rec: HaloxRecord, run: RunSeries, x_axis: str) -> Optional[float]:
    if x_axis == "dofs_per_rank":
        return rec.dofs_per_rank if rec.dofs_per_rank > 0 else None
    if x_axis == "dofs":
        return float(rec.dofs) if rec.dofs > 0 else None
    if x_axis == "comm_kb":
        # Pure SI kB (1000 B): average one-way halo volume per rank
        oneway_bytes = (
            rec.comm_bytes / 2.0 if rec.op == "roundtrip" else float(rec.comm_bytes)
        )
        per_rank_kb = (oneway_bytes / float(max(1, run.n_ranks))) / 1000.0
        return per_rank_kb if per_rank_kb > 0 else None
    return None


def x_axis_label(x_axis: str) -> str:
    if x_axis == "dofs_per_rank":
        return "DoFs per MPI rank"
    if x_axis == "dofs":
        return "Global DoFs"
    return "Average halo volume per rank (SI kB, one-way)"


def make_plots(
    runs: Sequence[RunSeries],
    ops: Sequence[str],
    out_dir: Path,
    fmt: str,
    x_axis: str,
    units: str,
    rank_band: bool,
    show_best: bool,
    split_ops: bool,
    title_prefix: Optional[str],
) -> List[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for plotting. Install it or pass --no-plot with --csv."
        ) from exc

    unit_scale = {"s": 1.0, "ms": 1e3, "us": 1e6}[units]
    unit_lbl = {"s": "s", "ms": "ms", "us": "µs"}[units]

    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    single_run = len(runs) == 1
    op_colors = {op: PALETTE[i % len(PALETTE)] for i, op in enumerate(ops)}

    def plot_metric(metric: str) -> Optional[Path]:
        n_panels = len(ops) if split_ops else 1
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=(6.8 * n_panels, 4.6),
            squeeze=False,
            sharey=split_ops,
        )
        axes_flat = axes[0]
        any_plotted = False

        for panel_idx, panel_ops in enumerate(
            [[op] for op in ops] if split_ops else [list(ops)]
        ):
            ax = axes_flat[panel_idx]
            for run_idx, run in enumerate(runs):
                base_label = build_series_label(run, runs)
                for op in panel_ops:
                    recs = [r for r in run.records if r.op == op]
                    xs: List[float] = []
                    ys: List[float] = []
                    y_min: List[float] = []
                    y_max: List[float] = []
                    y_best: List[float] = []

                    for rec in recs:
                        xv = get_x_value(rec, run, x_axis)
                        if xv is None or xv <= 0.0:
                            continue
                        if metric == "duration":
                            yv = rec.max_time_s * unit_scale
                            if yv <= 0.0:
                                continue
                            xs.append(xv)
                            ys.append(yv)
                            y_min.append(rec.min_time_s * unit_scale)
                            y_max.append(rec.max_time_s * unit_scale)
                            y_best.append(rec.best_max_s * unit_scale)
                        else:
                            yv = rec.agg_bw_gbps
                            if yv <= 0.0:
                                continue
                            xs.append(xv)
                            ys.append(yv)

                    if not xs:
                        continue

                    any_plotted = True
                    linestyle, marker, op_pretty = OP_STYLES.get(op, ("-", "o", op))
                    color = (
                        op_colors[op]
                        if (single_run and not split_ops)
                        else PALETTE[run_idx % len(PALETTE)]
                    )
                    if split_ops:
                        linestyle = "-"
                        label = base_label
                    elif single_run:
                        label = op_pretty
                    else:
                        label = f"{base_label} · {op}"

                    ax.plot(
                        xs,
                        ys,
                        color=color,
                        linestyle=linestyle,
                        marker=marker,
                        markersize=5.2,
                        linewidth=1.8,
                        label=label,
                    )

                    if metric == "duration" and rank_band:
                        ax.fill_between(
                            xs,
                            y_min,
                            y_max,
                            color=color,
                            alpha=0.14,
                            linewidth=0.0,
                        )
                    if metric == "duration" and show_best:
                        ax.plot(
                            xs,
                            y_best,
                            color=color,
                            linestyle=":",
                            linewidth=1.1,
                            alpha=0.75,
                        )

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(x_axis_label(x_axis))
            if panel_idx == 0:
                if metric == "duration":
                    ax.set_ylabel(f"Per-exchange duration ({unit_lbl}, median rep max rank)")
                else:
                    ax.set_ylabel("Aggregate effective bandwidth (SI GB/s)")

            if split_ops:
                _, _, op_pretty = OP_STYLES.get(panel_ops[0], ("-", "o", panel_ops[0]))
                ax.set_title(op_pretty)
            ax.legend(frameon=True, framealpha=0.92, loc="best")

        if not any_plotted:
            plt.close(fig)
            return None

        subtitle = build_shared_subtitle(runs)
        prefix = f"{title_prefix} — " if title_prefix else "p-halox (deal.II) — "
        if metric == "duration":
            fig.suptitle(f"{prefix}Halo-Exchange Duration{subtitle}", y=0.99)
        else:
            fig.suptitle(f"{prefix}Aggregate Effective Bandwidth{subtitle}", y=0.99)

        fig.tight_layout()
        out_path = out_dir / f"phalox_{metric}.{fmt}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return out_path

    for metric in ("duration", "bandwidth"):
        p = plot_metric(metric)
        if p is not None:
            written.append(p)
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Parse p-halox (deal.II) logs/CSVs and render duration & bandwidth plots."
    )
    p.add_argument(
        "inputs",
        nargs="+",
        help="Input log files, CSV files, directories, or LABEL=PATH specs.",
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to export combined tidy CSV.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("plots"),
        help="Output directory for figures (default: plots).",
    )
    p.add_argument(
        "--format",
        choices=("pdf", "png", "svg"),
        default="pdf",
        help="Output image format (default: pdf).",
    )
    p.add_argument(
        "--ops",
        default="update,compress,roundtrip",
        help="Comma-separated operations to plot (default: update,compress,roundtrip).",
    )
    p.add_argument(
        "--x-axis",
        choices=("dofs_per_rank", "dofs", "comm_kb"),
        default="dofs_per_rank",
        help="Horizontal axis quantity (default: dofs_per_rank).",
    )
    p.add_argument(
        "--units",
        choices=("us", "ms", "s"),
        default="us",
        help="Time units for duration plot (default: us).",
    )
    p.add_argument(
        "--rank-band",
        action="store_true",
        help="Shade [min_time, max_time] across ranks on duration plot.",
    )
    p.add_argument(
        "--show-best",
        action="store_true",
        help="Overlay dotted best_max_s across repetitions on duration plot.",
    )
    p.add_argument(
        "--split-ops",
        action="store_true",
        help="Plot each operation in its own side-by-side subplot.",
    )
    p.add_argument(
        "--title",
        default=None,
        help="Optional title prefix for plots.",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Parse/export CSV only without importing matplotlib or generating plots.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    ops = [o.strip().lower() for o in args.ops.split(",") if o.strip()]
    invalid_ops = [o for o in ops if o not in OP_ORDER]
    if invalid_ops or not ops:
        print(
            f"Error: invalid --ops '{args.ops}' (valid: {', '.join(OP_ORDER)})",
            file=sys.stderr,
        )
        return 1

    runs, dropped = load_inputs(args.inputs)
    if not runs:
        print("Error: no valid p-halox runs found in inputs.", file=sys.stderr)
        return 1

    total_rows = sum(len(r.records) for r in runs)
    dedup_note = f" (deduplicated {dropped} duplicate run(s))" if dropped else ""
    print(f"Loaded {len(runs)} run(s), {total_rows} operation record(s){dedup_note}.")

    if args.csv is not None:
        written_rows = write_csv(runs, args.csv)
        print(f"Wrote {written_rows} CSV row(s) to {args.csv}")

    if not args.no_plot:
        plots = make_plots(
            runs=runs,
            ops=ops,
            out_dir=args.out_dir,
            fmt=args.format,
            x_axis=args.x_axis,
            units=args.units,
            rank_band=args.rank_band,
            show_best=args.show_best,
            split_ops=args.split_ops,
            title_prefix=args.title,
        )
        for p in plots:
            print(f"Saved plot: {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
