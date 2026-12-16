#!/usr/bin/env python3
"""Parse p-halox (deal.II) stdout/Slurm logs or CSVs and render publication plots.

Key capabilities:
- Accepts raw single-run logs, concatenated Slurm outputs (`slurm-*.out`),
  directories, and tidy CSVs (from `./p-halox --csv` or this script), plus
  optional `LABEL=path` custom tags.
- Resilient to Open MPI trailing NUL bytes in stdout logs and deduplicates
  overlapping log + CSV inputs (preferring full-precision CSV).
- Pure Python stdlib when running `--csv out.csv --no-plot` (lazy `matplotlib`
  import), so log parsing works on minimal HPC nodes without matplotlib.
- Publication-ready styling matching `plot_bp.py`: 12-color colorblind-safe
  palette, 8 distinct marker shapes with crisp white edges, 50%-opacity
  connecting lines, minimal-diff left-aligned bold titles + metadata subtitles
  (`--note`, `--title-prefix`, `--caption`), smart sub-decade log ticks, and
  outside-right legends.
- Smart default layout (`--layout auto`): combines operations on one panel for
  a single run and splits into clean per-operation figures for multi-run
  comparisons (overridable via `--layout combined|per-op|split-ops`).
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

OP_DISPLAY: Dict[str, str] = {
    "update": "update_ghost_values",
    "compress": "compress(add)",
    "roundtrip": "roundtrip (update+compress+zero)",
}

OP_SHORT: Dict[str, str] = {
    "update": "update_ghost_values",
    "compress": "compress(add)",
    "roundtrip": "roundtrip",
}

METRIC_ORDER: Tuple[str, ...] = ("duration", "bandwidth", "bw_per_rank")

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

# High-contrast, colorblind-safe 12-color palette (matching plot_bp.py)
PALETTE: Tuple[str, ...] = (
    "#0072B2",  # deep blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # amber orange
    "#56B4E9",  # sky blue
    "#7A5195",  # indigo violet
    "#332288",  # dark navy
    "#882255",  # wine
    "#117733",  # forest green
    "#AA4499",  # magenta-purple
    "#44AA99",  # teal
)

MARKERS: Tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")

# Solid first (default connecting line), then compact dash, dotted, dash-dot for overlays
LINESTYLES: Tuple[object, ...] = (
    "-",
    (0, (3.2, 2.2)),
    (0, (1.2, 1.8)),
    (0, (4.5, 1.8, 1.2, 1.8)),
)

OP_COLOR_INDEX: Dict[str, int] = {"update": 0, "compress": 1, "roundtrip": 2}
OP_MARKER: Dict[str, str] = {"update": "o", "compress": "s", "roundtrip": "^"}
OP_LINESTYLE: Dict[str, object] = {
    "update": LINESTYLES[0],
    "compress": LINESTYLES[1],
    "roundtrip": LINESTYLES[2],
}

DEFAULT_LINE_ALPHA = 0.50
DEFAULT_MARKER_SIZE = 4.8
DEFAULT_FIGSIZE: Tuple[float, float] = (7.4, 4.8)

FLOAT_RE = r"(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:nan|inf)(?:inity)?)"

# Optional rank/output prefixes from `mpirun --tag-output` and `srun -l`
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
    source_group: Optional[str] = None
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
    """Strip rank-0 prefixes from `mpirun --tag-output` or `srun -l`; skip stderr/non-root."""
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
    """Skip ELF binaries, PDFs, archives, etc., while tolerating stray NULs in MPI logs."""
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
    # Open MPI's MPI_Get_library_version can include a trailing '\0' byte inside
    # otherwise plain UTF-8 stdout logs. Reject only true binary NUL/control density.
    nul_count = chunk.count(b"\x00")
    if nul_count > 8 or (nul_count / len(chunk)) > 0.01:
        return True
    ctrl_count = sum(1 for b in chunk if b < 32 and b not in (0, 9, 10, 13))
    return (ctrl_count / len(chunk)) > 0.05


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
    return str(val).replace("\x00", "")


def _compute_bw_gbps(comm_bytes: int, time_s: float) -> float:
    if comm_bytes > 0 and time_s > 0.0:
        return float(comm_bytes) / (time_s * 1e9)
    return 0.0


def _first_non_none(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def _record_sort_key(rec: HaloxRecord) -> Tuple[int, int, int]:
    return (
        OP_ORDER.index(rec.op) if rec.op in OP_ORDER else 99,
        rec.dofs,
        rec.cycle,
    )


def parse_log_file(path: Path, tag: Optional[str] = None) -> List[RunSeries]:
    """Parse one raw stdout/Slurm log file, supporting multiple concatenated runs."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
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
            current.records.sort(key=_record_sort_key)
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
            if best_t is None or best_t <= 0.0:
                best_t = max_t

            # Recompute BW from full-precision comm_bytes & max_time_s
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
                recv_neigh_avg=_first_non_none(cycle_meta.get("recv_neigh_avg"), recv_n),
                recv_neigh_max=cycle_meta.get("recv_neigh_max"),
                send_neigh_min=cycle_meta.get("send_neigh_min"),
                send_neigh_avg=_first_non_none(cycle_meta.get("send_neigh_avg"), send_n),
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
            sanitized_lines = (line.replace("\x00", "") for line in fh)
            reader = csv.DictReader(sanitized_lines)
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
                parsed_ranks = _opt_int(row.get("n_ranks"))
                n_ranks = parsed_ranks if (parsed_ranks and parsed_ranks > 0) else 1
                ranks_per_node = _opt_int(row.get("ranks_per_node"))
                ranks_per_gpu = _opt_int(row.get("ranks_per_gpu"))
                gpu_id = _opt_int(row.get("gpu_id"))
                n_threads = _opt_int(row.get("n_threads"))
                degree = _opt_int(row.get("degree"))
                parsed_comp = _opt_int(row.get("components"))
                components = parsed_comp if (parsed_comp and parsed_comp > 0) else 1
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
                parsed_run_idx = _opt_int(row.get("run_index"))
                run_index = parsed_run_idx if (parsed_run_idx and parsed_run_idx > 0) else 1

                key = (
                    eff_tag,
                    source,
                    run_index,
                    hostname,
                    n_ranks,
                    ranks_per_node,
                    ranks_per_gpu,
                    degree,
                    components,
                    ghost_set,
                    precision,
                    memory_space,
                    device_mpi,
                    warmup,
                    iters,
                    reps,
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
                if best_t is None or best_t <= 0.0:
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
                series.records.sort(key=_record_sort_key)
            return list(grouped.values())
    except (OSError, csv.Error) as exc:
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
        duplicate = False
        for idx, existing in enumerate(deduped):
            if _runs_are_same_measurement(existing, candidate):
                duplicate = True
                if candidate.from_csv and not existing.from_csv:
                    if not candidate.source_group and existing.source_group:
                        candidate.source_group = existing.source_group
                    deduped[idx] = candidate
                break
        if not duplicate:
            deduped.append(candidate)
        else:
            dropped += 1
    return deduped, dropped


def write_csv(runs: Sequence[RunSeries], out_path: Path) -> int:
    """Export all parsed runs and operation records to a clean tidy CSV."""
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
    """Parse either `PATH` or `LABEL=PATH` (preferring an existing literal path)."""
    direct = Path(spec).expanduser()
    if direct.exists():
        return None, direct
    if "=" in spec:
        tag_part, path_part = spec.split("=", 1)
        tag = tag_part.strip()
        if tag and path_part.strip():
            return tag, Path(path_part.strip()).expanduser()
    return None, direct


def _iter_directory_files(root: Path) -> List[Path]:
    found: List[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if p.suffix.lower() in SKIP_EXTENSIONS:
            continue
        if _is_probably_binary(p):
            continue
        found.append(p)
    return found


def load_inputs(specs: Sequence[str]) -> Tuple[List[RunSeries], int]:
    """Load all RunSeries from file, directory, and LABEL=path input specs."""
    runs: List[RunSeries] = []
    for spec in specs:
        tag, path = parse_input_spec(spec)
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")

        if path.is_dir():
            files = _iter_directory_files(path)
            group_name = path.resolve().name or path.name
            before = len(runs)
            for f in files:
                parsed: List[RunSeries] = []
                if f.suffix.lower() == ".csv":
                    parsed = parse_csv_file(f, override_tag=tag)
                if not parsed:
                    parsed = parse_log_file(f, tag=tag)
                for r in parsed:
                    r.source_group = group_name
                runs.extend(parsed)
            if len(runs) == before:
                print(
                    f"Warning: no p-halox runs found inside directory {path}",
                    file=sys.stderr,
                )
        else:
            group_name = path.stem or path.name
            parsed = []
            if path.suffix.lower() == ".csv":
                parsed = parse_csv_file(path, override_tag=tag)
            if not parsed:
                parsed = parse_log_file(path, tag=tag)
            for r in parsed:
                r.source_group = group_name
            if not parsed:
                print(
                    f"Warning: no valid p-halox records found in {path}",
                    file=sys.stderr,
                )
            runs.extend(parsed)
    return deduplicate_runs(runs)


def parse_ops_filter(values: Sequence[str]) -> List[str]:
    ops: List[str] = []
    for raw in values:
        for tok in raw.split(","):
            op = tok.strip().lower()
            if not op:
                continue
            if op not in OP_ORDER:
                raise ValueError(
                    f"Invalid operation '{tok}' in --ops (valid: {', '.join(OP_ORDER)})."
                )
            if op not in ops:
                ops.append(op)
    if not ops:
        raise ValueError(
            f"Empty --ops list (valid: {', '.join(OP_ORDER)})."
        )
    return ops


def parse_int_filter(values: Optional[Sequence[str]], flag_name: str) -> Optional[set]:
    if not values:
        return None
    allowed = set()
    for raw in values:
        for token in raw.split(","):
            tok = token.strip()
            if not tok:
                continue
            if "-" in tok:
                parts = tok.split("-", 1)
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    lo, hi = int(parts[0]), int(parts[1])
                    if lo > hi:
                        lo, hi = hi, lo
                    allowed.update(range(lo, hi + 1))
                    continue
            if not tok.isdigit():
                raise ValueError(f"Invalid integer '{tok}' for {flag_name}.")
            allowed.add(int(tok))
    if not allowed:
        raise ValueError(f"Empty integer filter for {flag_name}.")
    return allowed


def filter_runs(
    runs: Sequence[RunSeries],
    degrees: Optional[set] = None,
    ranks: Optional[set] = None,
    components: Optional[set] = None,
    ghost_set: Optional[str] = None,
    precision: Optional[str] = None,
    memory_space: Optional[str] = None,
    barrier_each: Optional[bool] = None,
) -> List[RunSeries]:
    out: List[RunSeries] = []
    for run in runs:
        if degrees is not None and run.degree not in degrees:
            continue
        if ranks is not None and run.n_ranks not in ranks:
            continue
        if components is not None and run.components not in components:
            continue
        if ghost_set is not None and run.ghost_set != ghost_set.lower():
            continue
        if precision is not None and run.precision != precision.lower():
            continue
        if memory_space is not None and run.memory_space != memory_space.lower():
            continue
        if barrier_each is not None and run.barrier_each is not barrier_each:
            continue
        out.append(run)
    return out


def _is_gpu_oversubscribed(run: RunSeries) -> bool:
    return (
        run.memory_space == "device"
        and run.ranks_per_gpu is not None
        and run.ranks_per_gpu > 1
    )


def _is_host_staged_device(run: RunSeries) -> bool:
    return run.memory_space == "device" and run.device_mpi == "disabled"


def warn_runtime_caveats(runs: Sequence[RunSeries]) -> None:
    """Emit concise stderr warnings when loaded runs exhibit measurement caveats."""
    oversub = [r for r in runs if _is_gpu_oversubscribed(r)]
    if oversub:
        max_rpg = max(r.ranks_per_gpu or 0 for r in oversub)
        print(
            f"Warning: {len(oversub)} device run(s) had GPU oversubscription "
            f"(up to {max_rpg} MPI ranks/GPU); device timings include GPU contention.",
            file=sys.stderr,
        )
    host_staged = [r for r in runs if _is_host_staged_device(r)]
    if host_staged:
        print(
            f"Warning: {len(host_staged)} device run(s) ran without device-aware MPI "
            f"(host-staged full-vector fallback).",
            file=sys.stderr,
        )


def _format_procs(n_ranks: int, short: bool = True) -> str:
    if short:
        return "1 proc" if n_ranks == 1 else f"{n_ranks} procs"
    return "1 process" if n_ranks == 1 else f"{n_ranks} processes"


def _format_device_mpi(val: str) -> str:
    if val == "enabled":
        return "device MPI"
    if val == "disabled":
        return "host-staged MPI"
    return val


def _disambiguator_for_collision(colliding: Sequence[RunSeries]) -> List[str]:
    """Compute the shortest clean disambiguator for runs sharing identical params."""
    paths = [Path(r.source) for r in colliding]
    distinct_sources = {r.source for r in colliding}
    src_counts: Dict[str, int] = {}
    for r in colliding:
        src_counts[r.source] = src_counts.get(r.source, 0) + 1

    def _with_run_suffix(names: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen_out: Dict[str, int] = {}
        for r, name in zip(colliding, names):
            lbl = f"{name} #{r.run_index}" if src_counts[r.source] > 1 else name
            seen_out[lbl] = seen_out.get(lbl, 0) + 1
            if seen_out[lbl] > 1:
                lbl = f"{lbl} ({seen_out[lbl]})"
            out.append(lbl)
        return out

    if len(distinct_sources) > 1:
        # 1. Immediate parent directory name (e.g. h100/run.log vs a100/run.log)
        parents = [p.parent.name for p in paths]
        if all(parents) and len(set(parents)) == len(distinct_sources):
            return _with_run_suffix(parents)

        # 2. File stem (e.g. run1.log vs run2.log in same directory)
        stems = [p.stem for p in paths]
        if all(stems) and len(set(stems)) == len(distinct_sources):
            return _with_run_suffix(stems)

        # 3. parent/stem
        parent_stems = [
            f"{p.parent.name}/{p.stem}" if p.parent.name else p.stem for p in paths
        ]
        if len(set(parent_stems)) == len(distinct_sources):
            return _with_run_suffix(parent_stems)

        # 4. Walk path components for deeply nested identical filenames
        parts_list = [p.parts for p in paths]
        min_len = min(len(ps) for ps in parts_list)
        common_prefix = 0
        while (
            common_prefix < min_len
            and len({ps[common_prefix] for ps in parts_list}) == 1
        ):
            common_prefix += 1
        rel_parts = [ps[common_prefix:] for ps in parts_list]
        if all(rel_parts):
            first_diff = [rp[0] for rp in rel_parts]
            if len(set(first_diff)) == len(distinct_sources):
                return _with_run_suffix(first_diff)
            min_rem = min(len(rp) for rp in rel_parts)
            common_suffix = 0
            while (
                common_suffix < min_rem - 1
                and len({rp[-(common_suffix + 1)] for rp in rel_parts}) == 1
            ):
                common_suffix += 1
            trimmed = [
                "/".join(rp[: len(rp) - common_suffix])
                if common_suffix
                else "/".join(rp)
                for rp in rel_parts
            ]
            if len(set(trimmed)) == len(distinct_sources):
                return _with_run_suffix(trimmed)

    # 5. Same file repeated: fallback to run index (guaranteed unique)
    base = [f"run #{r.run_index}" for r in colliding]
    if len(set(base)) == len(base):
        return base
    return [f"run #{i + 1}" for i in range(len(colliding))]


def build_labels_and_subtitle(
    runs: Sequence[RunSeries],
    note: Optional[str] = None,
) -> Tuple[List[str], str, Dict[str, bool]]:
    """Minimal-diff labeling matching plot_bp.py: constants -> subtitle, varying -> legend."""
    tags = {r.tag for r in runs}
    degrees = {r.degree for r in runs if r.degree is not None}
    all_degrees_known = all(r.degree is not None for r in runs)
    ranks = {r.n_ranks for r in runs}
    comps = {r.components for r in runs}
    ghosts = {r.ghost_set for r in runs}
    mspaces = {r.memory_space for r in runs}
    precs = {r.precision for r in runs}
    barriers = {r.barrier_each for r in runs if r.barrier_each is not None}
    all_barriers_known = all(r.barrier_each is not None for r in runs)

    device_runs = [r for r in runs if r.memory_space == "device"]
    device_mpis = {r.device_mpi for r in device_runs if r.device_mpi}
    oversub_vals = {
        r.ranks_per_gpu
        for r in device_runs
        if r.ranks_per_gpu is not None and r.ranks_per_gpu > 0
    }
    any_oversub = any(_is_gpu_oversubscribed(r) for r in runs)

    varies = {
        "tag": len(tags) > 1,
        "degree": len(degrees) > 1,
        "n_ranks": len(ranks) > 1,
        "components": len(comps) > 1,
        "ghost_set": len(ghosts) > 1,
        "memory_space": len(mspaces) > 1,
        "precision": len(precs) > 1,
        "barrier_each": len(barriers) > 1,
        "device_mpi": len(device_mpis) > 1,
        "gpu_oversub": any_oversub
        and (len(oversub_vals) > 1 or len(device_runs) < len(runs)),
    }

    # Subtitle collects everything constant across all curves in this figure
    subtitle_parts: List[str] = []
    if note:
        subtitle_parts.append(note)
    if not varies["degree"] and len(degrees) == 1 and all_degrees_known:
        subtitle_parts.append(f"p = {next(iter(degrees))}")
    if not varies["n_ranks"]:
        subtitle_parts.append(_format_procs(next(iter(ranks)), short=False))
    if not varies["components"]:
        only_c = next(iter(comps))
        if only_c > 1:
            subtitle_parts.append(f"c = {only_c}")
    if not varies["ghost_set"]:
        subtitle_parts.append(next(iter(ghosts)))
    if not varies["memory_space"]:
        subtitle_parts.append(next(iter(mspaces)))
    if not varies["precision"]:
        subtitle_parts.append(next(iter(precs)))
    if not varies["barrier_each"] and all_barriers_known and barriers == {True}:
        subtitle_parts.append("barrier-each")
    if (
        not varies["device_mpi"]
        and device_runs
        and len(device_runs) == len(runs)
        and device_mpis == {"disabled"}
        and all(r.device_mpi == "disabled" for r in device_runs)
    ):
        subtitle_parts.append("host-staged MPI")
    if (
        not varies["gpu_oversub"]
        and any_oversub
        and len(device_runs) == len(runs)
        and len(oversub_vals) == 1
    ):
        rpg = next(iter(oversub_vals))
        subtitle_parts.append(f"GPU oversub ({rpg} ranks/GPU)")
    if not varies["tag"]:
        only_tag = next(iter(tags))
        if only_tag:
            subtitle_parts.append(only_tag)

    subtitle = "  ·  ".join(subtitle_parts)

    # Legend collects only dimensions that vary
    labels: List[str] = []
    for r in runs:
        parts: List[str] = []
        if varies["tag"]:
            parts.append(r.tag or r.source_group or Path(r.source).stem)
        if varies["degree"] and r.degree is not None:
            parts.append(f"p = {r.degree}")
        if varies["n_ranks"]:
            parts.append(_format_procs(r.n_ranks, short=True))
        if varies["components"]:
            parts.append(f"c = {r.components}")
        if varies["ghost_set"]:
            parts.append(r.ghost_set)
        if varies["memory_space"]:
            parts.append(r.memory_space)
        if varies["precision"]:
            parts.append(r.precision)
        if varies["barrier_each"] and r.barrier_each is not None:
            parts.append("barrier-each" if r.barrier_each else "no-barrier")
        if varies["device_mpi"] and r.memory_space == "device" and r.device_mpi:
            parts.append(_format_device_mpi(r.device_mpi))
        if varies["gpu_oversub"] and _is_gpu_oversubscribed(r):
            parts.append(f"{r.ranks_per_gpu} ranks/GPU")

        if not parts:
            if r.tag:
                parts.append(r.tag)
            elif r.degree is not None:
                parts.append(f"p = {r.degree}")
            else:
                parts.append(_format_procs(r.n_ranks, short=True))

        if varies["tag"] and len(parts) > 1:
            labels.append(f"{parts[0]} · {', '.join(parts[1:])}")
        else:
            labels.append(", ".join(parts))

    # Disambiguate collisions when multiple runs share identical metadata
    label_groups: Dict[str, List[int]] = {}
    for idx, lbl in enumerate(labels):
        label_groups.setdefault(lbl, []).append(idx)

    has_collision = any(len(indices) > 1 for indices in label_groups.values())
    if has_collision and not varies["tag"]:
        groups = [r.source_group for r in runs]
        distinct_groups = {g for g in groups if g}
        if all(groups) and len(distinct_groups) > 1:
            group_helps = any(
                len({runs[i].source_group for i in idxs}) > 1
                for idxs in label_groups.values()
                if len(idxs) > 1
            )
            if group_helps:
                all_constant = not any(varies.values())
                for idx, r in enumerate(runs):
                    assert r.source_group is not None
                    if all_constant:
                        labels[idx] = r.source_group
                    else:
                        labels[idx] = f"{r.source_group} · {labels[idx]}"
                label_groups = {}
                for idx, lbl in enumerate(labels):
                    label_groups.setdefault(lbl, []).append(idx)

    for lbl, indices in label_groups.items():
        if len(indices) <= 1:
            continue
        colliding_runs = [runs[i] for i in indices]
        disambigs = _disambiguator_for_collision(colliding_runs)
        all_constant = not any(varies.values())
        for idx, dis in zip(indices, disambigs):
            if all_constant:
                labels[idx] = dis
            else:
                labels[idx] = f"{lbl} ({dis})"

    return labels, subtitle, varies


def _assign_run_styles(
    runs: Sequence[RunSeries],
    labels: Sequence[str],
    varies: Dict[str, bool],
) -> List[Tuple[str, str, object]]:
    """Return (color, marker, linestyle) per run matching plot_bp.py conventions."""
    styles: List[Tuple[str, str, object]] = []
    all_degrees_known = all(r.degree is not None for r in runs)

    if (varies["degree"] or len(runs) == 1) and all_degrees_known:
        per_deg_counts: Dict[int, int] = {}
        for r in runs:
            assert r.degree is not None
            per_deg_counts[r.degree] = per_deg_counts.get(r.degree, 0) + 1
        multi_series_per_deg = any(c > 1 for c in per_deg_counts.values())

        secondary_map: Dict[Tuple[object, ...], int] = {}
        for idx, r in enumerate(runs):
            assert r.degree is not None
            deg_idx = max(0, r.degree - 1)
            color = PALETTE[deg_idx % len(PALETTE)]
            marker = MARKERS[deg_idx % len(MARKERS)]
            if multi_series_per_deg:
                sec_key = (
                    r.tag,
                    r.n_ranks,
                    r.components,
                    r.ghost_set,
                    r.memory_space,
                    r.precision,
                    r.barrier_each,
                    r.device_mpi,
                    labels[idx].replace(f"p = {r.degree}", ""),
                )
                if sec_key not in secondary_map:
                    secondary_map[sec_key] = len(secondary_map)
                ls = LINESTYLES[secondary_map[sec_key] % len(LINESTYLES)]
            else:
                ls = LINESTYLES[0]
            styles.append((color, marker, ls))
    else:
        for idx in range(len(runs)):
            color = PALETTE[idx % len(PALETTE)]
            marker = MARKERS[idx % len(MARKERS)]
            ls = (
                LINESTYLES[0]
                if idx < len(PALETTE)
                else LINESTYLES[(idx // len(PALETTE)) % len(LINESTYLES)]
            )
            styles.append((color, marker, ls))

    return styles


def _run_sort_key(run: RunSeries) -> Tuple[object, ...]:
    return (
        run.tag or "",
        run.degree if run.degree is not None else 999,
        run.n_ranks,
        run.components,
        run.ghost_set,
        run.memory_space,
        run.precision,
        run.barrier_each is True,
        run.device_mpi,
        run.source,
        run.run_index,
    )


def get_x_value(rec: HaloxRecord, run: RunSeries, x_axis: str) -> Optional[float]:
    if x_axis == "dofs_per_rank":
        return rec.dofs_per_rank if rec.dofs_per_rank > 0.0 else None
    if x_axis == "dofs":
        return float(rec.dofs) if rec.dofs > 0 else None
    if x_axis == "comm_kb":
        # Pure SI kB (1000 B): average one-way halo volume per rank
        oneway_bytes = (
            rec.comm_bytes / 2.0 if rec.op == "roundtrip" else float(rec.comm_bytes)
        )
        per_rank_kb = (oneway_bytes / float(max(1, run.n_ranks))) / 1000.0
        return per_rank_kb if per_rank_kb > 0.0 else None
    if x_axis == "peer_msg_kb":
        if rec.msg_avg_kb is not None and rec.msg_avg_kb > 0.0:
            return rec.msg_avg_kb
        if rec.recv_neigh_avg is not None and rec.recv_neigh_avg > 0.0:
            oneway_bytes = (
                rec.comm_bytes / 2.0 if rec.op == "roundtrip" else float(rec.comm_bytes)
            )
            msg_count = float(max(1, run.n_ranks)) * rec.recv_neigh_avg
            kb = (oneway_bytes / msg_count) / 1000.0
            return kb if kb > 0.0 else None
        return None
    return None


def x_axis_label(x_axis: str) -> str:
    if x_axis == "dofs_per_rank":
        return "DoFs / MPI rank"
    if x_axis == "dofs":
        return "Global DoFs"
    if x_axis == "comm_kb":
        return "Avg. one-way halo volume / rank  [SI kB]"
    return "Avg. peer-to-peer message size  [SI kB]"


def _metric_info(metric: str, unit_lbl: str) -> Tuple[str, str]:
    if metric == "duration":
        return (
            "Halo-Exchange Duration",
            f"Per-exchange duration  [{unit_lbl}, max rank]",
        )
    if metric == "bandwidth":
        return (
            "Aggregate Effective Bandwidth",
            "Aggregate bandwidth  [SI GB/s]",
        )
    return (
        "Per-Rank Effective Bandwidth",
        "Bandwidth / rank  [SI GB/s / rank]",
    )


def _extract_series_points(
    run: RunSeries,
    op: str,
    metric: str,
    x_axis: str,
    unit_scale: float,
) -> Tuple[List[float], List[float], List[float], List[float], List[float]]:
    """Extract sorted (xs, ys, y_min, y_max, y_best) for one (run, op, metric)."""
    rows: List[Tuple[float, int, int, float, float, float, float]] = []
    ranks = float(max(1, run.n_ranks))

    for rec in run.records:
        if rec.op != op:
            continue
        xv = get_x_value(rec, run, x_axis)
        if xv is None or xv <= 0.0:
            continue

        if metric == "duration":
            yv = rec.max_time_s * unit_scale
            if yv <= 0.0:
                continue
            ymin = rec.min_time_s * unit_scale if rec.min_time_s > 0.0 else yv
            ymax = yv
            ybest = (
                rec.best_max_s * unit_scale
                if rec.best_max_s > 0.0
                else yv
            )
        elif metric == "bandwidth":
            yv = rec.agg_bw_gbps
            if yv <= 0.0:
                continue
            ymin = yv
            ymax = yv
            ybest = (
                _compute_bw_gbps(rec.comm_bytes, rec.best_max_s)
                if rec.best_max_s > 0.0
                else yv
            )
            if ybest <= 0.0:
                ybest = yv
        else:  # bw_per_rank
            yv = rec.agg_bw_gbps / ranks
            if yv <= 0.0:
                continue
            ymin = yv
            ymax = yv
            best_agg = (
                _compute_bw_gbps(rec.comm_bytes, rec.best_max_s)
                if rec.best_max_s > 0.0
                else rec.agg_bw_gbps
            )
            ybest = best_agg / ranks if best_agg > 0.0 else yv

        rows.append((xv, rec.dofs, rec.cycle, yv, ymin, ymax, ybest))

    # Sort monotonically by active x-axis so connecting lines never jump backwards
    rows.sort(key=lambda item: (item[0], item[1], item[2]))

    xs = [r[0] for r in rows]
    ys = [r[3] for r in rows]
    y_min = [r[4] for r in rows]
    y_max = [r[5] for r in rows]
    y_best = [r[6] for r in rows]
    return xs, ys, y_min, y_max, y_best


def _import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.colors import to_rgba
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        import matplotlib.pyplot as plt
        from matplotlib.ticker import (
            FixedFormatter,
            FixedLocator,
            MaxNLocator,
            NullFormatter,
        )

        return (
            plt,
            FixedLocator,
            FixedFormatter,
            MaxNLocator,
            NullFormatter,
            to_rgba,
            Line2D,
            Patch,
        )
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for plotting. "
            "Install it or pass `--csv FILE --no-plot` to parse logs without matplotlib."
        ) from exc


_LOG_LADDERS: Tuple[Tuple[str, Tuple[float, ...]], ...] = (
    ("L0", (1.0,)),
    ("L1", (1.0, 2.0, 5.0)),
    ("L2", (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)),
    ("L3", (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)),
)


def _format_plain_number(val: float) -> str:
    """Format a nice tick value without trailing zeros or clunky notation."""
    if val == 0.0:
        return "0"
    if abs(val) < 1e-4 or abs(val) >= 1e6:
        return _format_sci_tick(abs(val)) if val > 0.0 else f"-{_format_sci_tick(abs(val))}"
    rounded = round(val)
    if abs(val - rounded) <= 1e-9 * max(1.0, abs(val)):
        return str(int(rounded))
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s


def _format_sci_tick(val: float) -> str:
    exp = int(math.floor(math.log10(val) + 1e-12))
    mant = val / (10.0**exp)
    if abs(mant - 1.0) < 1e-6:
        return rf"$10^{{{exp}}}$"
    if abs(mant - 10.0) < 1e-6:
        return rf"$10^{{{exp + 1}}}$"
    return rf"${mant:.2g}\times 10^{{{exp}}}$"


def _compute_log_axis_spec(
    d_min: float,
    d_max: float,
    max_ticks: int = 8,
) -> Tuple[float, float, List[float], List[float], List[str]]:
    """Compute clean snapped log bounds [lo, hi], major ticks, minor ticks, and labels.

    Guarantees both axis endpoints land directly on labeled major ticks while keeping
    comfortable breathing room around all data points.
    """
    if d_min <= 0.0 or d_max <= 0.0:
        return 1.0, 10.0, [1.0, 10.0], [], [r"$10^{0}$", r"$10^{1}$"]

    if math.isclose(d_min, d_max, rel_tol=1e-9):
        d_min, d_max = d_min / 1.5, d_max * 1.5

    raw_dec = math.log10(d_max / d_min)
    pad = 10.0 ** min(0.045, max(0.015, 0.03 * raw_dec))
    t_lo = d_min / pad
    t_hi = d_max * pad

    e_min = int(math.floor(math.log10(t_lo))) - 1
    e_max = int(math.ceil(math.log10(t_hi))) + 1

    def _ladder_vals(subs: Tuple[float, ...]) -> List[float]:
        out: List[float] = []
        for e in range(e_min, e_max + 1):
            scale = 10.0**e
            for s in subs:
                out.append(s * scale)
        return out

    candidates: List[Tuple[str, float, float, List[float], float]] = []
    for name, subs in _LOG_LADDERS:
        vals = _ladder_vals(subs)
        lo = max(v for v in vals if v <= t_lo * (1.0 + 1e-12))
        hi = min(v for v in vals if v >= t_hi * (1.0 - 1e-12))
        majors = [v for v in vals if lo * (1.0 - 1e-12) <= v <= hi * (1.0 + 1e-12)]
        fill = raw_dec / math.log10(hi / lo)
        candidates.append((name, lo, hi, majors, fill))

    min_fills = {"L0": 0.58, "L1": 0.62, "L2": 0.50, "L3": 0.45}
    chosen: Optional[Tuple[str, float, float, List[float], float]] = None
    decade_step = 1

    for cand in candidates:
        name, lo, hi, majors, fill = cand
        if 4 <= len(majors) <= max_ticks and fill >= min_fills[name]:
            chosen = cand
            break

    if chosen is None:
        name, lo, hi, majors, fill = candidates[0]
        if len(majors) > max_ticks:
            decade_step = int(math.ceil((len(majors) - 1) / float(max(1, max_ticks - 1))))
            e_lo = int(round(math.log10(lo)))
            e_hi = int(round(math.log10(hi)))
            rem = (e_hi - e_lo) % decade_step
            if rem:
                e_hi += decade_step - rem
            majors = [10.0**e for e in range(e_lo, e_hi + 1, decade_step)]
            lo, hi = majors[0], majors[-1]
            fill = raw_dec / math.log10(hi / lo)
            chosen = (name, lo, hi, majors, fill)
        else:
            def _score(c: Tuple[str, float, float, List[float], float]) -> Tuple[int, float]:
                _, _, _, m, f = c
                in_range = 1 if (3 <= len(m) <= max_ticks) else 0
                return (in_range, f - abs(len(m) - 6) * 0.05)

            chosen = max(candidates, key=_score)

    name, lo, hi, majors, _ = chosen

    # Build clean, consistent minor ticks strictly inside (lo, hi)
    minors: List[float] = []
    if name == "L0":
        e_lo = int(round(math.log10(lo)))
        e_hi = int(round(math.log10(hi)))
        if decade_step == 1:
            for e in range(e_lo, e_hi):
                scale = 10.0**e
                for sub in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0):
                    minors.append(sub * scale)
        else:
            major_exps = {int(round(math.log10(v))) for v in majors}
            for e in range(e_lo, e_hi + 1):
                if e not in major_exps:
                    minors.append(10.0**e)
    elif name == "L1":
        e_lo = int(math.floor(math.log10(lo)))
        e_hi = int(math.ceil(math.log10(hi)))
        for e in range(e_lo, e_hi + 1):
            scale = 10.0**e
            for sub in (1.5, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0):
                v = sub * scale
                if lo * (1.0 + 1e-9) < v < hi * (1.0 - 1e-9):
                    minors.append(v)
    else:
        for a, b in zip(majors[:-1], majors[1:]):
            minors.append(0.5 * (a + b))

    # Format major tick labels cleanly
    if name == "L0":
        labels = [_format_sci_tick(v) for v in majors]
    elif lo >= 0.01 - 1e-12 and hi <= 5000.0 + 1e-9:
        labels = [_format_plain_number(v) for v in majors]
    else:
        labels = [_format_sci_tick(v) for v in majors]

    return lo, hi, majors, minors, labels


def _compute_linear_y_spec(
    max_y: float,
    MaxNLocator,
) -> Tuple[float, float, List[float], List[float], List[str]]:
    """Compute clean snapped linear Y bounds [0, hi] ending on a labeled major tick."""
    if max_y <= 0.0 or not math.isfinite(max_y):
        return 0.0, 1.0, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], [], ["0", "0.2", "0.4", "0.6", "0.8", "1"]

    target_hi = max_y * 1.05
    locator = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
    ticks = [float(t) for t in locator.tick_values(0.0, target_hi) if t >= -1e-12]
    ticks = [0.0 if abs(t) < 1e-12 else t for t in ticks]
    if not ticks or ticks[0] > 0.0:
        ticks.insert(0, 0.0)
    if ticks[-1] < target_hi - 1e-12:
        step = ticks[-1] - ticks[-2] if len(ticks) >= 2 else target_hi
        ticks.append(ticks[-1] + step)

    hi = ticks[-1]
    minors = [0.5 * (a + b) for a, b in zip(ticks[:-1], ticks[1:])]
    labels = [_format_plain_number(v) for v in ticks]
    return 0.0, hi, ticks, minors, labels


def _resolve_use_log_y(
    metric: str,
    yscale: str,
    linear_bw: bool,
    min_y: float,
    max_y: float,
) -> bool:
    if linear_bw and metric != "duration":
        return False
    if yscale == "log":
        return True
    if yscale == "linear":
        return False
    # auto
    if metric == "duration":
        return True
    if min_y > 0.0 and (max_y / min_y) >= 20.0:
        return True
    return False


def _build_title(
    metric: str,
    metric_title: str,
    op: Optional[str],
    caption: Optional[str],
    title_prefix: Optional[str],
) -> str:
    op_key = op if op is not None else "all"
    op_lbl = OP_SHORT.get(op, op) if op is not None else "all ops"

    if caption is not None:
        return (
            caption.replace("{metric}", metric)
            .replace("{metric_title}", metric_title)
            .replace("{op}", op_key)
            .replace("{op_label}", op_lbl)
        )

    base = f"{metric_title} ({op_lbl})" if op is not None else metric_title
    if title_prefix:
        return f"{title_prefix} — {base}"
    return base


def _style_axes(
    ax,
    x_spec: Tuple[float, float, List[float], List[float], List[str]],
    y_spec: Tuple[float, float, List[float], List[float], List[str]],
    use_log_y: bool,
    FixedLocator,
    FixedFormatter,
    NullFormatter,
) -> None:
    x_lo, x_hi, x_majors, x_minors, x_labels = x_spec
    y_lo, y_hi, y_majors, y_minors, y_labels = y_spec

    ax.set_xscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.xaxis.set_major_locator(FixedLocator(x_majors))
    ax.xaxis.set_major_formatter(FixedFormatter(x_labels))
    ax.xaxis.set_minor_locator(FixedLocator(x_minors))
    ax.xaxis.set_minor_formatter(NullFormatter())

    ax.set_yscale("log" if use_log_y else "linear")
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_locator(FixedLocator(y_majors))
    ax.yaxis.set_major_formatter(FixedFormatter(y_labels))
    ax.yaxis.set_minor_locator(FixedLocator(y_minors))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#D8D8D8", linewidth=0.75, linestyle="-")
    ax.grid(
        True,
        which="minor",
        axis="both" if use_log_y else "x",
        color="#EEEEEE",
        linewidth=0.45,
        linestyle="-",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(axis="both", which="major", labelsize=9.5, colors="#222222", length=4.5)
    ax.tick_params(axis="both", which="minor", length=2.5, colors="#666666")


def _render_figure(
    runs: Sequence[RunSeries],
    panel_ops_list: Sequence[Sequence[str]],
    metric: str,
    out_path: Path,
    fmt: str,
    x_axis: str,
    unit_scale: float,
    unit_lbl: str,
    yscale: str,
    linear_bw: bool,
    rank_band: bool,
    show_best: bool,
    caption: Optional[str],
    title_prefix: Optional[str],
    note: Optional[str],
    line_alpha: float,
    marker_size: float,
    figsize: Optional[Tuple[float, float]],
    dpi: int,
    single_op_for_title: Optional[str],
) -> bool:
    (
        plt,
        FixedLocator,
        FixedFormatter,
        MaxNLocator,
        NullFormatter,
        to_rgba,
        Line2D,
        Patch,
    ) = _import_matplotlib()

    sorted_runs = sorted(runs, key=_run_sort_key)
    all_panel_ops = [op for p_ops in panel_ops_list for op in p_ops]

    # Pre-extract points for all (run, op) combinations and drop empty runs
    extracted: Dict[Tuple[int, str], Tuple[List[float], List[float], List[float], List[float], List[float]]] = {}
    valid_run_indices: List[int] = []
    for r_idx, run in enumerate(sorted_runs):
        has_any = False
        for op in set(all_panel_ops):
            pts = _extract_series_points(run, op, metric, x_axis, unit_scale)
            if pts[0]:
                extracted[(r_idx, op)] = pts
                has_any = True
        if has_any:
            valid_run_indices.append(r_idx)

    if not valid_run_indices:
        return False

    valid_runs = [sorted_runs[i] for i in valid_run_indices]
    remapped_extracted: Dict[Tuple[int, str], Tuple[List[float], List[float], List[float], List[float], List[float]]] = {}
    for new_idx, old_idx in enumerate(valid_run_indices):
        for op in set(all_panel_ops):
            if (old_idx, op) in extracted:
                remapped_extracted[(new_idx, op)] = extracted[(old_idx, op)]

    labels, subtitle, varies = build_labels_and_subtitle(valid_runs, note=note)
    run_styles = _assign_run_styles(valid_runs, labels, varies)

    n_panels = len(panel_ops_list)
    is_split = n_panels > 1
    single_run = len(valid_runs) == 1

    # Compute global x and y ranges across all panels for clean, snapped axis specs
    global_min_x = math.inf
    global_max_x = 0.0
    global_min_y = math.inf
    global_max_y = 0.0
    for pts in remapped_extracted.values():
        xs, ys, y_min, y_max, y_best = pts
        global_min_x = min(global_min_x, min(xs))
        global_max_x = max(global_max_x, max(xs))
        global_min_y = min(global_min_y, min(ys))
        global_max_y = max(global_max_y, max(ys))
        if metric == "duration" and rank_band:
            global_min_y = min(global_min_y, min(y_min))
            global_max_y = max(global_max_y, max(y_max))
        if show_best:
            global_min_y = min(global_min_y, min(y_best))
            global_max_y = max(global_max_y, max(y_best))

    if (
        not math.isfinite(global_min_x)
        or global_max_x <= 0.0
        or not math.isfinite(global_min_y)
        or global_max_y <= 0.0
    ):
        return False

    use_log_y = _resolve_use_log_y(metric, yscale, linear_bw, global_min_y, global_max_y)
    x_spec = _compute_log_axis_spec(
        global_min_x, global_max_x, max_ticks=6 if is_split else 8
    )
    if use_log_y:
        y_spec = _compute_log_axis_spec(global_min_y, global_max_y, max_ticks=8)
    else:
        y_spec = _compute_linear_y_spec(global_max_y, MaxNLocator)

    if figsize is not None:
        eff_figsize = figsize
    elif is_split:
        eff_figsize = (4.8 * n_panels, 4.6)
    else:
        eff_figsize = DEFAULT_FIGSIZE

    rc = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.linewidth": 0.9,
    }

    metric_title, y_label = _metric_info(metric, unit_lbl)
    title = _build_title(
        metric=metric,
        metric_title=metric_title,
        op=single_op_for_title,
        caption=caption,
        title_prefix=title_prefix,
    )

    with plt.rc_context(rc):
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=eff_figsize,
            squeeze=False,
            sharey=is_split,
        )
        axes_flat = axes[0]

        legend_handles: List[object] = []
        legend_labels: List[str] = []
        seen_legend_labels = set()
        drew_rank_band = False
        drew_best = False

        for panel_idx, panel_ops in enumerate(panel_ops_list):
            ax = axes_flat[panel_idx]
            multi_ops_in_panel = len(panel_ops) > 1

            for r_idx, (run, base_label, (r_color, r_marker, r_ls)) in enumerate(
                zip(valid_runs, labels, run_styles)
            ):
                for op in panel_ops:
                    pts = remapped_extracted.get((r_idx, op))
                    if pts is None:
                        continue
                    xs, ys, y_min, y_max, y_best = pts

                    if single_run and multi_ops_in_panel:
                        color = PALETTE[OP_COLOR_INDEX.get(op, 0) % len(PALETTE)]
                        marker = OP_MARKER.get(op, "o")
                        ls: object = LINESTYLES[0]
                        curve_label = OP_DISPLAY.get(op, op)
                    elif multi_ops_in_panel:
                        # Multiple runs AND multiple ops in one panel:
                        # color identifies run, marker + linestyle identify op
                        color = r_color
                        marker = OP_MARKER.get(op, r_marker)
                        ls = OP_LINESTYLE.get(op, r_ls)
                        curve_label = f"{base_label} · {OP_SHORT.get(op, op)}"
                    else:
                        # Single op per panel (per-op or split-ops): exact plot_bp.py styling
                        color = r_color
                        marker = r_marker
                        ls = r_ls
                        curve_label = base_label

                    ms = marker_size * (6.5 / 4.8) if marker == "*" else marker_size

                    (line_handle,) = ax.plot(
                        xs,
                        ys,
                        label=curve_label,
                        color=to_rgba(color, line_alpha),
                        marker=marker,
                        linestyle=ls,
                        linewidth=1.05,
                        markersize=ms,
                        markerfacecolor=color,
                        markeredgecolor="white",
                        markeredgewidth=0.45,
                        zorder=3,
                    )

                    if curve_label not in seen_legend_labels:
                        seen_legend_labels.add(curve_label)
                        legend_handles.append(line_handle)
                        legend_labels.append(curve_label)

                    if metric == "duration" and rank_band:
                        ax.fill_between(
                            xs,
                            y_min,
                            y_max,
                            color=color,
                            alpha=0.14,
                            linewidth=0.0,
                            zorder=1,
                        )
                        drew_rank_band = True

                    if show_best:
                        ax.plot(
                            xs,
                            y_best,
                            color=to_rgba(color, 0.72),
                            linestyle=":",
                            linewidth=1.0,
                            zorder=2,
                        )
                        drew_best = True

            ax.set_xlabel(
                x_axis_label(x_axis), fontsize=10.5, labelpad=6, color="#1A1A1A"
            )
            if panel_idx == 0:
                ax.set_ylabel(y_label, fontsize=10.5, labelpad=7, color="#1A1A1A")

            if is_split:
                ax.set_title(
                    OP_SHORT.get(panel_ops[0], panel_ops[0]),
                    fontsize=10.5,
                    fontweight="semibold",
                    loc="left",
                    pad=8,
                    color="#222222",
                )

            _style_axes(
                ax=ax,
                x_spec=x_spec,
                y_spec=y_spec,
                use_log_y=use_log_y,
                FixedLocator=FixedLocator,
                FixedFormatter=FixedFormatter,
                NullFormatter=NullFormatter,
            )

        if is_split:
            fig.subplots_adjust(wspace=0.14)

        # Clean left-aligned bold title + muted subtitle (exact plot_bp.py typography)
        if not is_split:
            ax0 = axes_flat[0]
            if title:
                ax0.set_title(
                    title,
                    fontsize=12.0,
                    fontweight="bold",
                    loc="left",
                    pad=22 if subtitle else 10,
                    color="#111111",
                )
            if subtitle:
                ax0.annotate(
                    subtitle,
                    xy=(0.0, 1.0),
                    xycoords="axes fraction",
                    xytext=(0, 6),
                    textcoords="offset points",
                    fontsize=9.2,
                    color="#4A4A4A",
                    ha="left",
                    va="bottom",
                )
        else:
            ax0 = axes_flat[0]
            if subtitle:
                ax0.annotate(
                    subtitle,
                    xy=(0.0, 1.0),
                    xycoords="axes fraction",
                    xytext=(0, 26),
                    textcoords="offset points",
                    fontsize=9.2,
                    color="#4A4A4A",
                    ha="left",
                    va="bottom",
                )
            if title:
                ax0.annotate(
                    title,
                    xy=(0.0, 1.0),
                    xycoords="axes fraction",
                    xytext=(0, 42 if subtitle else 26),
                    textcoords="offset points",
                    fontsize=12.0,
                    fontweight="bold",
                    color="#111111",
                    ha="left",
                    va="bottom",
                )

        # Neutral explanatory handles for optional overlays
        if drew_rank_band:
            legend_handles.append(
                Patch(
                    facecolor="#666666",
                    edgecolor="none",
                    alpha=0.22,
                    label="Rank spread [min, max]",
                )
            )
            legend_labels.append("Rank spread [min, max]")
        if drew_best:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color="#555555",
                    linestyle=":",
                    linewidth=1.1,
                    label="Best-of-reps",
                )
            )
            legend_labels.append("Best-of-reps")

        # Single-column legend outside on the right so it never covers curves
        n_entries = len(legend_labels)
        axes_flat[-1].legend(
            legend_handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            ncol=1,
            fontsize=8.8 if n_entries <= 10 else 8.2,
            labelspacing=0.35 if n_entries > 12 else 0.5,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="#CCCCCC",
            borderpad=0.5,
            handlelength=2.2,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs = {"format": fmt, "bbox_inches": "tight"}
        if fmt == "png":
            save_kwargs["dpi"] = dpi
        fig.savefig(out_path, **save_kwargs)
        plt.close(fig)

    return True


def make_plots(
    runs: Sequence[RunSeries],
    ops: Sequence[str],
    metrics: Sequence[str],
    out_dir: Path,
    fmt: str,
    prefix: str,
    layout: str,
    x_axis: str,
    units: str,
    yscale: str,
    linear_bw: bool,
    rank_band: bool,
    show_best: bool,
    caption: Optional[str],
    title_prefix: Optional[str],
    note: Optional[str],
    line_alpha: float,
    marker_size: float,
    figsize: Optional[Tuple[float, float]],
    dpi: int,
) -> List[Path]:
    unit_scale = {"s": 1.0, "ms": 1e3, "us": 1e6}[units]
    unit_lbl = {"s": "s", "ms": "ms", "us": "µs"}[units]

    if layout == "auto":
        eff_layout = "combined" if len(runs) == 1 else "per-op"
    else:
        eff_layout = layout

    written: List[Path] = []
    for metric in metrics:
        if eff_layout == "per-op":
            for op in ops:
                out_path = out_dir / f"{prefix}phalox_{op}_{metric}.{fmt}"
                ok = _render_figure(
                    runs=runs,
                    panel_ops_list=[[op]],
                    metric=metric,
                    out_path=out_path,
                    fmt=fmt,
                    x_axis=x_axis,
                    unit_scale=unit_scale,
                    unit_lbl=unit_lbl,
                    yscale=yscale,
                    linear_bw=linear_bw,
                    rank_band=rank_band,
                    show_best=show_best,
                    caption=caption,
                    title_prefix=title_prefix,
                    note=note,
                    line_alpha=line_alpha,
                    marker_size=marker_size,
                    figsize=figsize,
                    dpi=dpi,
                    single_op_for_title=op,
                )
                if ok:
                    written.append(out_path)
        elif eff_layout == "split-ops":
            panel_ops_list = [[op] for op in ops]
            single_op = ops[0] if len(ops) == 1 else None
            out_path = out_dir / f"{prefix}phalox_{metric}.{fmt}"
            ok = _render_figure(
                runs=runs,
                panel_ops_list=panel_ops_list,
                metric=metric,
                out_path=out_path,
                fmt=fmt,
                x_axis=x_axis,
                unit_scale=unit_scale,
                unit_lbl=unit_lbl,
                yscale=yscale,
                linear_bw=linear_bw,
                rank_band=rank_band,
                show_best=show_best,
                caption=caption,
                title_prefix=title_prefix,
                note=note,
                line_alpha=line_alpha,
                marker_size=marker_size,
                figsize=figsize,
                dpi=dpi,
                single_op_for_title=single_op,
            )
            if ok:
                written.append(out_path)
        else:  # combined
            single_op = ops[0] if len(ops) == 1 else None
            out_path = out_dir / f"{prefix}phalox_{metric}.{fmt}"
            ok = _render_figure(
                runs=runs,
                panel_ops_list=[list(ops)],
                metric=metric,
                out_path=out_path,
                fmt=fmt,
                x_axis=x_axis,
                unit_scale=unit_scale,
                unit_lbl=unit_lbl,
                yscale=yscale,
                linear_bw=linear_bw,
                rank_band=rank_band,
                show_best=show_best,
                caption=caption,
                title_prefix=title_prefix,
                note=note,
                line_alpha=line_alpha,
                marker_size=marker_size,
                figsize=figsize,
                dpi=dpi,
                single_op_for_title=single_op,
            )
            if ok:
                written.append(out_path)

    return written


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="plot_halox.py",
        description=(
            "Parse p-halox (deal.II) stdout/Slurm logs or CSVs and render "
            "publication-ready halo-exchange duration & bandwidth plots."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Single run (auto combined panel for update, compress, roundtrip)\n"
            "  python3 scripts/plot_halox.py slurm-12345.out --note '4x H100'\n\n"
            "  # Multi-run comparison (auto clean per-op figures, p=1..4 consistent styles)\n"
            "  python3 scripts/plot_halox.py active=act/ relevant=rel/ --out-dir figs --note '4x H100'\n\n"
            "  # Side-by-side panels with shared legend and rank spread + best-of-reps overlay\n"
            "  python3 scripts/plot_halox.py act.csv rel.csv --layout split-ops --rank-band --show-best\n\n"
            "  # Plot against per-rank halo volume or peer message size with linear bandwidth\n"
            "  python3 scripts/plot_halox.py results/ --x-axis comm_kb --linear-bw --metric all\n\n"
            "  # Pure-stdlib log-to-CSV extraction on HPC nodes (no matplotlib needed)\n"
            "  python3 scripts/plot_halox.py slurm-*.out --csv summary.csv --no-plot\n"
        ),
    )

    p.add_argument(
        "inputs",
        nargs="+",
        metavar="[LABEL=]PATH",
        help=(
            "One or more log files, directories, or CSV files. "
            "Prefix with LABEL= (e.g. H100=dir/) to attach a custom legend tag."
        ),
    )

    # Metrics, layout & axes
    p.add_argument(
        "--metric",
        choices=("duration", "bandwidth", "bw_per_rank", "both", "all"),
        default="both",
        help="Metric(s) to plot: both = duration + bandwidth (default), all adds bw_per_rank.",
    )
    p.add_argument(
        "--ops",
        nargs="+",
        default=["update,compress,roundtrip"],
        metavar="OP",
        help="Operations to plot, comma- or space-separated (default: update,compress,roundtrip).",
    )
    p.add_argument(
        "--layout",
        choices=("auto", "combined", "per-op", "split-ops"),
        default="auto",
        help=(
            "Figure layout across ops: auto (default: combined for 1 run, per-op for >1 run), "
            "combined, per-op, or split-ops."
        ),
    )
    p.add_argument(
        "--split-ops",
        action="store_true",
        help="Shorthand alias for --layout split-ops.",
    )
    p.add_argument(
        "--x-axis",
        choices=("dofs_per_rank", "dofs", "comm_kb", "peer_msg_kb"),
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
        "--yscale",
        choices=("log", "linear", "auto"),
        default="log",
        help="Vertical axis scale (default: log).",
    )
    p.add_argument(
        "--linear-bw",
        action="store_true",
        help="Use linear y-axis starting at 0 for bandwidth plots while keeping duration log.",
    )
    p.add_argument(
        "--rank-band",
        action="store_true",
        help="Shade [min_time, max_time] across ranks on duration plot.",
    )
    p.add_argument(
        "--show-best",
        action="store_true",
        help="Overlay dotted best-of-reps curve on duration and bandwidth plots.",
    )

    # Filters (matching plot_bp.py + p-halox dimensions)
    p.add_argument(
        "--p",
        "--degree",
        dest="degrees",
        nargs="+",
        metavar="DEG",
        help="Filter by polynomial degree(s), e.g. --p 1 4 or --p 1-4.",
    )
    p.add_argument(
        "--ranks",
        nargs="+",
        metavar="N",
        help="Filter by MPI rank count(s), e.g. --ranks 2 4 8.",
    )
    p.add_argument(
        "--components",
        nargs="+",
        metavar="C",
        help="Filter by FE component count(s), e.g. --components 1 3.",
    )
    p.add_argument(
        "--ghost-set",
        choices=("active", "relevant"),
        help="Filter by ghost DoF set.",
    )
    p.add_argument(
        "--memory-space",
        choices=("device", "host"),
        help="Filter by vector memory space.",
    )
    p.add_argument(
        "--precision",
        choices=("fp64", "fp32"),
        help="Filter by floating-point precision.",
    )
    bar_group = p.add_mutually_exclusive_group()
    bar_group.add_argument(
        "--barrier-each",
        dest="barrier_each",
        action="store_true",
        default=None,
        help="Keep only runs with --barrier-each enabled.",
    )
    bar_group.add_argument(
        "--no-barrier-each",
        dest="barrier_each",
        action="store_false",
        help="Keep only runs with --barrier-each disabled.",
    )

    # Styling & titles (matching plot_bp.py + prepending controls)
    p.add_argument(
        "--caption",
        "--title",
        dest="caption",
        default=None,
        help=(
            "Override the bold top title (supports {metric}, {metric_title}, {op}, {op_label}, "
            "or '' to hide the title)."
        ),
    )
    p.add_argument(
        "--title-prefix",
        default=None,
        help="Optional prefix prepended to the default bold top title (e.g. '4x H100').",
    )
    p.add_argument(
        "--note",
        default=None,
        help="Optional note prepended to each figure's metadata subtitle (e.g. '4x H100').",
    )
    p.add_argument(
        "--line-alpha",
        type=float,
        default=DEFAULT_LINE_ALPHA,
        help=f"Opacity of connecting lines in (0, 1] (default: {DEFAULT_LINE_ALPHA:.2f}).",
    )
    p.add_argument(
        "--marker-size",
        type=float,
        default=DEFAULT_MARKER_SIZE,
        help=f"Base marker size in points (default: {DEFAULT_MARKER_SIZE:.1f}).",
    )
    p.add_argument(
        "--figsize",
        nargs=2,
        type=float,
        metavar=("W", "H"),
        default=None,
        help="Figure size in inches: width height (default: 7.4 4.8 single-panel).",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="DPI for raster output formats such as PNG (default: 220).",
    )

    # Outputs
    p.add_argument(
        "--csv",
        type=Path,
        metavar="FILE",
        default=None,
        help="Export filtered parsed data to a tidy CSV file.",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Parse/export CSV only without importing matplotlib or generating plots.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("plots"),
        metavar="DIR",
        help="Output directory for figures (default: plots).",
    )
    p.add_argument(
        "--format",
        choices=("pdf", "png", "svg"),
        default="pdf",
        help="Output image format (default: pdf).",
    )
    p.add_argument(
        "--prefix",
        default="",
        help="Optional filename prefix for generated figures (e.g. 'h100_').",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (math.isfinite(args.line_alpha) and 0.0 < args.line_alpha <= 1.0):
        print("Error: --line-alpha must be a finite number in (0, 1].", file=sys.stderr)
        return 1
    if not (math.isfinite(args.marker_size) and args.marker_size > 0.0):
        print("Error: --marker-size must be a positive finite number.", file=sys.stderr)
        return 1
    if args.dpi <= 0:
        print("Error: --dpi must be a positive integer.", file=sys.stderr)
        return 1
    if args.figsize is not None and not (
        math.isfinite(args.figsize[0])
        and math.isfinite(args.figsize[1])
        and args.figsize[0] > 0.0
        and args.figsize[1] > 0.0
    ):
        print(
            "Error: --figsize width and height must be positive finite numbers.",
            file=sys.stderr,
        )
        return 1

    try:
        ops = parse_ops_filter(args.ops)
        deg_filter = parse_int_filter(args.degrees, "--p")
        rank_filter = parse_int_filter(args.ranks, "--ranks")
        comp_filter = parse_int_filter(args.components, "--components")
        runs, dropped = load_inputs(args.inputs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    runs = filter_runs(
        runs,
        degrees=deg_filter,
        ranks=rank_filter,
        components=comp_filter,
        ghost_set=args.ghost_set,
        precision=args.precision,
        memory_space=args.memory_space,
        barrier_each=args.barrier_each,
    )

    if not runs:
        print("Error: no matching p-halox runs found after loading/filtering.", file=sys.stderr)
        return 1

    warn_runtime_caveats(runs)

    total_rows = sum(len(r.records) for r in runs)
    dedup_note = f" (deduplicated {dropped} duplicate run(s))" if dropped else ""
    print(f"Loaded {len(runs)} run(s), {total_rows} operation record(s){dedup_note}.")

    if args.csv is not None:
        written_rows = write_csv(runs, args.csv)
        print(f"Wrote {written_rows} CSV row(s) to {args.csv}")

    if args.no_plot:
        return 0

    if args.metric == "both":
        metrics: Tuple[str, ...] = ("duration", "bandwidth")
    elif args.metric == "all":
        metrics = METRIC_ORDER
    else:
        metrics = (args.metric,)

    layout = "split-ops" if args.split_ops else args.layout
    figsize = tuple(args.figsize) if args.figsize is not None else None

    try:
        plots = make_plots(
            runs=runs,
            ops=ops,
            metrics=metrics,
            out_dir=args.out_dir,
            fmt=args.format,
            prefix=args.prefix,
            layout=layout,
            x_axis=args.x_axis,
            units=args.units,
            yscale=args.yscale,
            linear_bw=args.linear_bw,
            rank_band=args.rank_band,
            show_best=args.show_best,
            caption=args.caption,
            title_prefix=args.title_prefix,
            note=args.note,
            line_alpha=args.line_alpha,
            marker_size=args.marker_size,
            figsize=figsize,
            dpi=args.dpi,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not plots:
        print("Error: no plots were generated (no valid data for requested x-axis/ops).", file=sys.stderr)
        return 1

    for p in plots:
        print(f"Saved plot: {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
