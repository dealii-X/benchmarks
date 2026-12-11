#!/usr/bin/env python3
"""Parse CEED BP1-BP6 raw stdout/Slurm logs (or exported CSVs) and plot per-BP PDFs.

Zero changes to main C++/CMake code required: every `bp1`-`bp6` execution already
prints a self-describing `Settings of parameters:` header and per-cycle timings.

Key capabilities:
- Accepts raw single-run logs, multi-run concatenated Slurm outputs (`slurm-*.out`),
  directories, and previously exported CSVs—plus optional `LABEL=path` custom tags.
- Splits results cleanly by benchmark (BP1-BP6), writing one vector `.pdf` per BP.
- Plots per-process throughput (`GDoF/s / iter / process`) vs. per-process DoFs
  (`DoFs / process`), with `--metric cg|matvec|both`.
- Pure Python stdlib when running `--csv <file> --no-plot` (lazy `matplotlib` import),
  making it effortless to parse logs on HPC/Slurm nodes and plot locally from CSV.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


BP_ORDER: Tuple[str, ...] = ("BP1", "BP2", "BP3", "BP4", "BP5", "BP6")

BP_DEFAULT_DESCRIPTIONS: Dict[str, str] = {
    "BP1": "Scalar 3D Mass (QGauss, natural BCs)",
    "BP2": "Vector 3D Mass (QGauss, natural BCs)",
    "BP3": "Scalar 3D Poisson (QGauss, Dirichlet u=0)",
    "BP4": "Vector 3D Poisson (QGauss, Dirichlet u=0)",
    "BP5": "Scalar 3D Collocated GLL Poisson (Dirichlet u=0)",
    "BP6": "Vector 3D Collocated GLL Poisson (Dirichlet u=0)",
}

CSV_COLUMNS: Tuple[str, ...] = (
    "tag",
    "source",
    "run_index",
    "bp",
    "degree",
    "n_ranks",
    "n_threads",
    "precision",
    "overlap",
    "device_mpi",
    "cycle",
    "cells",
    "dofs",
    "dofs_per_proc",
    "best_mv_s",
    "cg_tot_s",
    "cg_per_iter_s",
    "cg_its",
    "cg_reduction",
    "explicit_res",
    "cg_converged",
    "gpu_views_mb",
    "cg_gdofs_s_proc",
    "mv_gdofs_s_proc",
)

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

# High-contrast, colorblind-safe 8-color palette (Okabe-Ito / Paul Tol inspired)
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

FLOAT_RE = r"(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:nan|inf)(?:inity)?)"

# Optional rank/output prefixes from `srun -l` ("0: ...") and `mpirun --tag-output` ("[1,0]<stdout>:...")
RE_MPIRUN_TAG = re.compile(r"^\[[\d,]+\]<(stdout|stderr)>:(.*)$")
RE_SRUN_LABEL = re.compile(r"^\s*(\d+):(?: (.*)|\s*)$")

RE_SETTINGS_START = re.compile(r"^\s*Settings of parameters:\s*$")
RE_BENCHMARK = re.compile(r"^\s*Benchmark:\s*(BP[1-6])(?:\s*\((.*)\))?\s*$")
RE_MPI_RANKS = re.compile(r"^\s*Number of MPI ranks:\s*(\d+)\s*$")
RE_CPU_THREADS = re.compile(r"^\s*CPU threads / rank:\s*(\d+)\s*$")
RE_DEGREE = re.compile(r"^\s*Polynomial degree:\s*(\d+)\s*$")
RE_PRECISION = re.compile(r"^\s*Precision:\s*(\S+)\s*$")
RE_OVERLAP = re.compile(r"^\s*Overlap comm/comp:\s*(true|false)\b", re.IGNORECASE)
RE_DEVICE_MPI = re.compile(r"^\s*deal\.II device MPI:\s*(\S+)")

RE_TESTING = re.compile(
    r"^\s*Testing\s+(BP[1-6])\b.*?FE_Q<3>\((\d+)\).*?\((fp\d+)\)\s*$",
    re.IGNORECASE,
)
RE_NUM_GPUS = re.compile(r"^\s*No\.\s*of GPUs:\s*(\d+)\s*$")

RE_CYCLE = re.compile(r"^\s*Cycle\s+(\d+)\s*$")
RE_CELLS_DOFS = re.compile(
    r"^\s*Number of cells:\s*(\d+)\s*\|\s*Number of DoFs:\s*(\d+)\s*$"
)
RE_GPU_VIEWS = re.compile(
    rf"^\s*Operator GPU views \[MB\]:\s*({FLOAT_RE})\s*$", re.IGNORECASE
)
RE_TIME_CG = re.compile(rf"^\s*Time solve CG\s+({FLOAT_RE})(.*)$", re.IGNORECASE)
RE_EXPLICIT_RES = re.compile(
    rf"^\s*Explicit relative residual.*?:\s*({FLOAT_RE})\s*$", re.IGNORECASE
)
RE_BEST_TIMINGS = re.compile(
    rf"^\s*Best timings for ndof\s*=\s*(\d+)\s+"
    rf"mv\s+({FLOAT_RE})\s+"
    rf"CG total\s+({FLOAT_RE})\s+"
    rf"CG per iter\.\s+({FLOAT_RE})\s*$",
    re.IGNORECASE,
)
RE_TABLE_HEADER = re.compile(
    r"^\s*cells\s+dofs\s+matvec\s+CG_tot_time\s+CG_time/iters\s+"
    r"cg_its\s+cg_reduction\s+explicit_res\s*$"
)
RE_TABLE_ROW = re.compile(
    rf"^\s*(\d+)\s+(\d+)\s+({FLOAT_RE})\s+({FLOAT_RE})\s+({FLOAT_RE})\s+"
    rf"(\d+)\s+({FLOAT_RE})\s+({FLOAT_RE})\s*$",
    re.IGNORECASE,
)

# Magic byte prefixes for fast binary skipping during directory scans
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

# Sentinel threshold matching uninitialized timers (1e10) in ceed_bp_driver.h
UNSET_TIME_SENTINEL = 1e9


@dataclass
class CycleRecord:
    dofs: int
    dofs_per_proc: float
    cycle: Optional[int] = None
    cells: Optional[int] = None
    best_mv_s: Optional[float] = None
    cg_tot_s: Optional[float] = None
    cg_per_iter_s: Optional[float] = None
    cg_its: Optional[int] = None
    cg_reduction: Optional[float] = None
    explicit_res: Optional[float] = None
    cg_converged: Optional[bool] = None
    gpu_views_mb: Optional[float] = None
    cg_gdofs_s_proc: Optional[float] = None
    mv_gdofs_s_proc: Optional[float] = None

    def recompute_derived(self, n_ranks: int) -> None:
        ranks = max(1, n_ranks)
        self.dofs_per_proc = self.dofs / float(ranks)
        if self.cg_per_iter_s is not None and self.cg_per_iter_s > 0.0:
            self.cg_gdofs_s_proc = self.dofs / (self.cg_per_iter_s * ranks * 1e9)
        else:
            self.cg_gdofs_s_proc = None
        if self.best_mv_s is not None and self.best_mv_s > 0.0:
            self.mv_gdofs_s_proc = self.dofs / (self.best_mv_s * ranks * 1e9)
        else:
            self.mv_gdofs_s_proc = None


@dataclass
class RunSeries:
    bp: str
    degree: int
    n_ranks: int = 1
    description: str = ""
    n_threads: Optional[int] = None
    precision: str = "fp64"
    overlap: Optional[bool] = None
    device_mpi: str = ""
    tag: Optional[str] = None
    source: str = ""
    run_index: int = 1
    source_group: Optional[str] = None
    cycles: List[CycleRecord] = field(default_factory=list)


def _finite_or_none(value: Optional[float]) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return value


def _clean_positive_time(value: Optional[float]) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    if value <= 0.0 or value >= UNSET_TIME_SENTINEL:
        return None
    return value


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    raw = raw.strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_optional_int(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    raw = raw.strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_optional_bool(raw: Optional[str]) -> Optional[bool]:
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no"):
        return False
    return None


def _strip_mpi_prefix(line: str) -> Optional[str]:
    """Strip rank-0 prefixes from `mpirun --tag-output` or `srun -l`; skip non-rank-0/stderr."""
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
    """Fast check to skip ELF binaries, PDFs, archives, etc. when scanning directories."""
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


def _format_value(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return f"{val:.10g}"
    return str(val)


@dataclass
class _ActiveRunBuilder:
    source: str
    run_index: int
    tag: Optional[str]
    bp: Optional[str] = None
    description: str = ""
    degree: Optional[int] = None
    n_ranks: Optional[int] = None
    n_threads: Optional[int] = None
    precision: Optional[str] = None
    overlap: Optional[bool] = None
    device_mpi: str = ""
    saw_testing: bool = False
    in_table: bool = False

    # Per-cycle scratch state
    cur_cycle: Optional[int] = None
    cur_cells: Optional[int] = None
    cur_dofs: Optional[int] = None
    cur_vram: Optional[float] = None
    cur_res: Optional[float] = None
    cur_cg_seen: bool = False
    cur_cg_converged: bool = True

    cycles_by_dofs: Dict[int, CycleRecord] = field(default_factory=dict)

    def reset_cycle_scratch(self, cycle_num: int) -> None:
        self.cur_cycle = cycle_num
        self.cur_cells = None
        self.cur_dofs = None
        self.cur_vram = None
        self.cur_res = None
        self.cur_cg_seen = False
        self.cur_cg_converged = True
        self.in_table = False

    def finalize(self) -> Optional[RunSeries]:
        if not self.bp or self.degree is None or not self.cycles_by_dofs:
            return None
        n_ranks = self.n_ranks if (self.n_ranks and self.n_ranks > 0) else 1
        desc = self.description or BP_DEFAULT_DESCRIPTIONS.get(self.bp, "")
        cycles = [self.cycles_by_dofs[d] for d in sorted(self.cycles_by_dofs)]
        for rec in cycles:
            rec.recompute_derived(n_ranks)
        return RunSeries(
            bp=self.bp,
            degree=self.degree,
            n_ranks=n_ranks,
            description=desc,
            n_threads=self.n_threads,
            precision=self.precision or "fp64",
            overlap=self.overlap,
            device_mpi=self.device_mpi,
            tag=self.tag,
            source=self.source,
            run_index=self.run_index,
            cycles=cycles,
        )


def parse_log_file(path: Path, tag: Optional[str] = None) -> List[RunSeries]:
    """Parse one raw stdout/Slurm log file, supporting multiple concatenated runs."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"Warning: could not read {path}: {exc}", file=sys.stderr)
        return []

    runs: List[RunSeries] = []
    run_counter = 0
    current: Optional[_ActiveRunBuilder] = None

    def flush_current() -> None:
        nonlocal current
        if current is not None:
            finished = current.finalize()
            if finished is not None:
                runs.append(finished)
            current = None

    def start_new_run() -> _ActiveRunBuilder:
        nonlocal run_counter, current
        flush_current()
        run_counter += 1
        current = _ActiveRunBuilder(source=str(path), run_index=run_counter, tag=tag)
        return current

    for raw_line in text.splitlines():
        stripped = _strip_mpi_prefix(raw_line.rstrip("\r\n"))
        if stripped is None:
            continue
        line = stripped

        if RE_SETTINGS_START.match(line):
            start_new_run()
            continue

        m_test = RE_TESTING.match(line)
        if m_test:
            test_bp = m_test.group(1).upper()
            test_deg = int(m_test.group(2))
            test_prec = m_test.group(3).lower()
            mismatch = current is not None and (
                (current.bp is not None and current.bp != test_bp)
                or (current.degree is not None and current.degree != test_deg)
                or (current.precision is not None and current.precision != test_prec)
            )
            if current is None or current.saw_testing or current.cycles_by_dofs or mismatch:
                start_new_run()
            assert current is not None
            current.saw_testing = True
            current.in_table = False
            if current.bp is None:
                current.bp = test_bp
            if current.degree is None:
                current.degree = test_deg
            if current.precision is None:
                current.precision = test_prec
            continue

        if current is None:
            continue

        # Table rows (cumulative ConvergenceTable printed after each cycle)
        if RE_TABLE_HEADER.match(line):
            current.in_table = True
            continue

        if current.in_table:
            m_row = RE_TABLE_ROW.match(line)
            if m_row:
                cells = int(m_row.group(1))
                dofs = int(m_row.group(2))
                mv_val = _clean_positive_time(float(m_row.group(3)))
                cg_tot_val = _clean_positive_time(float(m_row.group(4)))
                cg_iter_val = _clean_positive_time(float(m_row.group(5)))
                cg_its_val = int(m_row.group(6))
                cg_red_val = _finite_or_none(float(m_row.group(7)))
                exp_res_val = _finite_or_none(float(m_row.group(8)))

                rec = current.cycles_by_dofs.get(dofs)
                if rec is None:
                    ranks_guess = current.n_ranks or 1
                    rec = CycleRecord(
                        dofs=dofs,
                        dofs_per_proc=dofs / float(ranks_guess),
                        cells=cells,
                        best_mv_s=mv_val,
                        cg_tot_s=cg_tot_val if cg_iter_val is not None else None,
                        cg_per_iter_s=cg_iter_val,
                        cg_its=cg_its_val if cg_iter_val is not None else None,
                        cg_reduction=cg_red_val if cg_iter_val is not None else None,
                        explicit_res=exp_res_val,
                    )
                    current.cycles_by_dofs[dofs] = rec
                else:
                    if rec.cells is None:
                        rec.cells = cells
                    if rec.best_mv_s is None and mv_val is not None:
                        rec.best_mv_s = mv_val
                    if rec.cg_per_iter_s is None and cg_iter_val is not None:
                        rec.cg_per_iter_s = cg_iter_val
                        rec.cg_tot_s = cg_tot_val
                    if rec.cg_per_iter_s is not None:
                        rec.cg_its = cg_its_val
                        rec.cg_reduction = cg_red_val
                    if rec.explicit_res is None:
                        rec.explicit_res = exp_res_val
                continue
            elif line.strip() == "":
                current.in_table = False
                continue
            else:
                current.in_table = False

        # Header metadata lines
        m = RE_BENCHMARK.match(line)
        if m:
            current.bp = m.group(1).upper()
            if m.group(2):
                current.description = m.group(2).strip()
            continue

        m = RE_MPI_RANKS.match(line)
        if m:
            current.n_ranks = int(m.group(1))
            continue

        m = RE_CPU_THREADS.match(line)
        if m:
            current.n_threads = int(m.group(1))
            continue

        m = RE_DEGREE.match(line)
        if m:
            current.degree = int(m.group(1))
            continue

        m = RE_PRECISION.match(line)
        if m:
            current.precision = m.group(1).lower()
            continue

        m = RE_OVERLAP.match(line)
        if m:
            current.overlap = m.group(1).lower() == "true"
            continue

        m = RE_DEVICE_MPI.match(line)
        if m:
            current.device_mpi = m.group(1).lower()
            continue

        m = RE_NUM_GPUS.match(line)
        if m:
            if current.n_ranks is None:
                current.n_ranks = int(m.group(1))
            continue

        # Cycle body lines
        m = RE_CYCLE.match(line)
        if m:
            current.reset_cycle_scratch(int(m.group(1)))
            continue

        m = RE_CELLS_DOFS.match(line)
        if m:
            current.cur_cells = int(m.group(1))
            current.cur_dofs = int(m.group(2))
            continue

        m = RE_GPU_VIEWS.match(line)
        if m:
            current.cur_vram = _finite_or_none(float(m.group(1)))
            continue

        m = RE_TIME_CG.match(line)
        if m:
            current.cur_cg_seen = True
            if "NoConvergence" in m.group(2):
                current.cur_cg_converged = False
            continue

        m = RE_EXPLICIT_RES.match(line)
        if m:
            current.cur_res = _finite_or_none(float(m.group(1)))
            continue

        m = RE_BEST_TIMINGS.match(line)
        if m:
            dofs = int(m.group(1))
            mv_val = _clean_positive_time(float(m.group(2)))
            cg_tot_raw = float(m.group(3))
            cg_iter_val = _clean_positive_time(float(m.group(4)))
            cg_tot_val = (
                _clean_positive_time(cg_tot_raw) if cg_iter_val is not None else None
            )

            ranks_guess = current.n_ranks or 1
            existing = current.cycles_by_dofs.get(dofs)
            rec = CycleRecord(
                dofs=dofs,
                dofs_per_proc=dofs / float(ranks_guess),
                cycle=current.cur_cycle,
                cells=current.cur_cells
                if current.cur_dofs == dofs
                else (existing.cells if existing else None),
                best_mv_s=mv_val,
                cg_tot_s=cg_tot_val,
                cg_per_iter_s=cg_iter_val,
                cg_its=existing.cg_its if existing else None,
                cg_reduction=existing.cg_reduction if existing else None,
                explicit_res=current.cur_res,
                cg_converged=current.cur_cg_converged if current.cur_cg_seen else None,
                gpu_views_mb=current.cur_vram,
            )
            current.cycles_by_dofs[dofs] = rec
            continue

    flush_current()
    return runs


def parse_csv_file(path: Path, override_tag: Optional[str] = None) -> List[RunSeries]:
    """Read back a tidy CSV previously exported by this script."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "bp" not in reader.fieldnames or "dofs" not in reader.fieldnames:
                return []

            grouped: Dict[Tuple[object, ...], RunSeries] = {}
            grouped_cycles: Dict[Tuple[object, ...], Dict[int, CycleRecord]] = {}
            for row in reader:
                bp_raw = (row.get("bp") or "").strip().upper()
                if bp_raw.isdigit() and 1 <= int(bp_raw) <= 6:
                    bp_raw = f"BP{bp_raw}"
                bp = bp_raw
                degree = _parse_optional_int(row.get("degree"))
                dofs = _parse_optional_int(row.get("dofs"))
                if bp not in BP_ORDER or degree is None or degree < 1 or dofs is None or dofs <= 0:
                    continue

                parsed_ranks = _parse_optional_int(row.get("n_ranks"))
                n_ranks = parsed_ranks if (parsed_ranks and parsed_ranks > 0) else 1
                n_threads = _parse_optional_int(row.get("n_threads"))
                precision = (row.get("precision") or "fp64").strip().lower()
                overlap = _parse_optional_bool(row.get("overlap"))
                device_mpi = (row.get("device_mpi") or "").strip().lower()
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
                parsed_run_idx = _parse_optional_int(row.get("run_index"))
                run_index = parsed_run_idx if (parsed_run_idx and parsed_run_idx > 0) else 1

                key = (
                    eff_tag,
                    source,
                    run_index,
                    bp,
                    degree,
                    n_ranks,
                    n_threads,
                    precision,
                    overlap,
                    device_mpi,
                )
                series = grouped.get(key)
                if series is None:
                    series = RunSeries(
                        bp=bp,
                        degree=degree,
                        n_ranks=n_ranks,
                        description=BP_DEFAULT_DESCRIPTIONS.get(bp, ""),
                        n_threads=n_threads,
                        precision=precision,
                        overlap=overlap,
                        device_mpi=device_mpi,
                        tag=eff_tag,
                        source=source,
                        run_index=run_index,
                    )
                    grouped[key] = series
                    grouped_cycles[key] = {}

                rec = CycleRecord(
                    dofs=dofs,
                    dofs_per_proc=dofs / float(n_ranks),
                    cycle=_parse_optional_int(row.get("cycle")),
                    cells=_parse_optional_int(row.get("cells")),
                    best_mv_s=_clean_positive_time(
                        _parse_optional_float(row.get("best_mv_s"))
                    ),
                    cg_tot_s=_clean_positive_time(
                        _parse_optional_float(row.get("cg_tot_s"))
                    ),
                    cg_per_iter_s=_clean_positive_time(
                        _parse_optional_float(row.get("cg_per_iter_s"))
                    ),
                    cg_its=_parse_optional_int(row.get("cg_its")),
                    cg_reduction=_parse_optional_float(row.get("cg_reduction")),
                    explicit_res=_parse_optional_float(row.get("explicit_res")),
                    cg_converged=_parse_optional_bool(row.get("cg_converged")),
                    gpu_views_mb=_parse_optional_float(row.get("gpu_views_mb")),
                )
                rec.recompute_derived(n_ranks)
                grouped_cycles[key][dofs] = rec

            for key, series in grouped.items():
                cmap = grouped_cycles[key]
                series.cycles = [cmap[d] for d in sorted(cmap)]
            return list(grouped.values())
    except OSError as exc:
        print(f"Warning: could not read CSV {path}: {exc}", file=sys.stderr)
        return []


def write_csv(runs: Sequence[RunSeries], out_path: Path) -> int:
    """Export all parsed runs and cycles to a tidy CSV file. Returns row count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for run in runs:
            for rec in run.cycles:
                writer.writerow(
                    [
                        _format_value(run.tag),
                        _format_value(run.source),
                        _format_value(run.run_index),
                        _format_value(run.bp),
                        _format_value(run.degree),
                        _format_value(run.n_ranks),
                        _format_value(run.n_threads),
                        _format_value(run.precision),
                        _format_value(run.overlap),
                        _format_value(run.device_mpi),
                        _format_value(rec.cycle),
                        _format_value(rec.cells),
                        _format_value(rec.dofs),
                        _format_value(rec.dofs_per_proc),
                        _format_value(rec.best_mv_s),
                        _format_value(rec.cg_tot_s),
                        _format_value(rec.cg_per_iter_s),
                        _format_value(rec.cg_its),
                        _format_value(rec.cg_reduction),
                        _format_value(rec.explicit_res),
                        _format_value(rec.cg_converged),
                        _format_value(rec.gpu_views_mb),
                        _format_value(rec.cg_gdofs_s_proc),
                        _format_value(rec.mv_gdofs_s_proc),
                    ]
                )
                row_count += 1
    return row_count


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


def _norm_source_path(source: str) -> str:
    p = Path(source)
    try:
        if p.exists():
            return str(p.resolve())
    except OSError:
        pass
    return source


def _deduplicate_runs(runs: Sequence[RunSeries]) -> List[RunSeries]:
    """Remove accidental exact duplicates (e.g. overlapping globs or raw logs + CSV in same dir)."""
    deduped: List[RunSeries] = []
    seen_exact = set()
    # Also track (tag, run_index, bp, degree, n_ranks, precision, overlap, dofs_tuple) -> resolved paths
    # so a CSV exported from a different cwd still deduplicates against the matching raw log.
    seen_meta: Dict[Tuple[object, ...], List[str]] = {}
    skipped = 0

    for run in runs:
        norm_src = _norm_source_path(run.source)
        exact_key = (
            run.tag,
            norm_src,
            run.run_index,
            run.bp,
            run.degree,
            run.n_ranks,
            run.precision,
            run.overlap,
        )
        if exact_key in seen_exact:
            skipped += 1
            continue

        dofs_sig = tuple(c.dofs for c in run.cycles)
        meta_key = (
            run.tag,
            run.run_index,
            run.bp,
            run.degree,
            run.n_ranks,
            run.precision,
            run.overlap,
            dofs_sig,
        )
        src_posix = Path(run.source).as_posix().lstrip("./")
        norm_posix = Path(norm_src).as_posix()
        is_suffix_dup = False
        for prev_norm in seen_meta.get(meta_key, ()):
            prev_posix = Path(prev_norm).as_posix()
            if (
                prev_posix.endswith("/" + src_posix)
                or norm_posix.endswith("/" + prev_posix.lstrip("./"))
            ):
                is_suffix_dup = True
                break
        if is_suffix_dup:
            skipped += 1
            continue

        seen_exact.add(exact_key)
        seen_meta.setdefault(meta_key, []).append(norm_src)
        deduped.append(run)

    if skipped > 0:
        print(
            f"Note: skipped {skipped} duplicate run(s) already loaded from the same source.",
            file=sys.stderr,
        )
    return deduped


def load_inputs(specs: Sequence[str]) -> List[RunSeries]:
    """Load all RunSeries from file, directory, and LABEL=path input specs."""
    all_runs: List[RunSeries] = []
    for spec in specs:
        tag, path = parse_input_spec(spec)
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")

        if path.is_dir():
            files = _iter_directory_files(path)
            # Parse raw logs before CSVs so raw logs take priority on deduplication
            raw_files = [f for f in files if f.suffix.lower() != ".csv"]
            csv_files = [f for f in files if f.suffix.lower() == ".csv"]
            group_name = path.resolve().name or path.name
            before = len(all_runs)
            for fpath in raw_files:
                parsed = parse_log_file(fpath, tag=tag)
                for r in parsed:
                    r.source_group = group_name
                all_runs.extend(parsed)
            for fpath in csv_files:
                parsed = parse_csv_file(fpath, override_tag=tag)
                for r in parsed:
                    r.source_group = group_name
                all_runs.extend(parsed)
            if len(all_runs) == before:
                print(
                    f"Warning: no benchmark runs found inside directory {path}",
                    file=sys.stderr,
                )
        else:
            group_name = path.stem or path.name
            if path.suffix.lower() == ".csv":
                parsed = parse_csv_file(path, override_tag=tag)
            else:
                parsed = parse_log_file(path, tag=tag)
            for r in parsed:
                r.source_group = group_name
            if not parsed:
                print(
                    f"Warning: no completed benchmark cycles found in {path}",
                    file=sys.stderr,
                )
            all_runs.extend(parsed)

    return _deduplicate_runs(all_runs)


def parse_bp_filter(values: Optional[Sequence[str]]) -> Optional[set]:
    if not values:
        return None
    allowed = set()
    for raw in values:
        for token in raw.split(","):
            tok = token.strip().upper()
            if not tok:
                continue
            if tok.isdigit() and 1 <= int(tok) <= 6:
                tok = f"BP{tok}"
            if tok not in BP_ORDER:
                raise ValueError(
                    f"Invalid --bp filter '{token}'. Expected BP1..BP6 (or 1..6)."
                )
            allowed.add(tok)
    if not allowed:
        raise ValueError("Empty --bp filter. Expected BP1..BP6 (or 1..6).")
    return allowed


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
    bps: Optional[set] = None,
    degrees: Optional[set] = None,
    ranks: Optional[set] = None,
    precision: Optional[str] = None,
    overlap: Optional[bool] = None,
) -> List[RunSeries]:
    out: List[RunSeries] = []
    for run in runs:
        if bps is not None and run.bp not in bps:
            continue
        if degrees is not None and run.degree not in degrees:
            continue
        if ranks is not None and run.n_ranks not in ranks:
            continue
        if precision is not None and run.precision != precision.lower():
            continue
        if overlap is not None and run.overlap is not overlap:
            continue
        out.append(run)
    return out


def _format_procs(n_ranks: int, short: bool = True) -> str:
    if short:
        return "1 proc" if n_ranks == 1 else f"{n_ranks} procs"
    return "1 process" if n_ranks == 1 else f"{n_ranks} processes"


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
        # 1. Try immediate parent directory name (ideal for e.g. h100/bp3.log vs a100/bp3.log)
        parents = [p.parent.name for p in paths]
        if all(parents) and len(set(parents)) == len(distinct_sources):
            return _with_run_suffix(parents)

        # 2. Try file stem (ideal for run1.log vs run2.log in the same directory)
        stems = [p.stem for p in paths]
        if all(stems) and len(set(stems)) == len(distinct_sources):
            return _with_run_suffix(stems)

        # 3. Try parent/stem
        parent_stems = [
            f"{p.parent.name}/{p.stem}" if p.parent.name else p.stem for p in paths
        ]
        if len(set(parent_stems)) == len(distinct_sources):
            return _with_run_suffix(parent_stems)

        # 4. Walk path components to handle deeply nested identical names (e.g. a/logs/bp3 vs b/logs/bp3)
        parts_list = [p.parts for p in paths]
        min_len = min(len(ps) for ps in parts_list)
        common_prefix = 0
        while common_prefix < min_len and len({ps[common_prefix] for ps in parts_list}) == 1:
            common_prefix += 1
        rel_parts = [ps[common_prefix:] for ps in parts_list]
        if all(rel_parts):
            first_diff = [rp[0] for rp in rel_parts]
            if len(set(first_diff)) == len(distinct_sources):
                return _with_run_suffix(first_diff)
            # Trim common trailing parts (e.g. identical filename/subdir) for brevity
            min_rem = min(len(rp) for rp in rel_parts)
            common_suffix = 0
            while (
                common_suffix < min_rem - 1
                and len({rp[-(common_suffix + 1)] for rp in rel_parts}) == 1
            ):
                common_suffix += 1
            trimmed = [
                "/".join(rp[: len(rp) - common_suffix]) if common_suffix else "/".join(rp)
                for rp in rel_parts
            ]
            if len(set(trimmed)) == len(distinct_sources):
                return _with_run_suffix(trimmed)

    # 5. Same file repeated: fallback to run index (guaranteed unique)
    base = [f"run #{r.run_index}" for r in colliding]
    if len(set(base)) == len(base):
        return base
    return [f"run #{i + 1}" for i in range(len(colliding))]


def _format_device_mpi(val: str) -> str:
    if val == "enabled":
        return "device MPI"
    if val == "disabled":
        return "host MPI"
    return val


def build_labels_and_subtitle(
    runs: Sequence[RunSeries],
    note: Optional[str] = None,
) -> Tuple[List[str], str, Dict[str, bool]]:
    """Apply minimal-diff labeling: constants -> subtitle, varying -> legend."""
    tags = {r.tag for r in runs}
    degrees = {r.degree for r in runs}
    ranks = {r.n_ranks for r in runs}
    precs = {r.precision for r in runs}
    overlaps = {r.overlap for r in runs if r.overlap is not None}
    device_mpis = {r.device_mpi for r in runs if r.device_mpi}
    all_overlaps_known = all(r.overlap is not None for r in runs)

    # Overlap only affects multi-rank runs (ceed_bp_driver.h defaults 1-rank to false
    # and >1-rank to true). Avoid redundant overlap tags in standard 1..N proc scaling
    # when 1-rank runs have overlap=False and all multi-rank runs share one setting.
    multi_rank_overlaps = {
        r.overlap for r in runs if r.n_ranks > 1 and r.overlap is not None
    }
    single_rank_overlaps = {
        r.overlap for r in runs if r.n_ranks == 1 and r.overlap is not None
    }
    if multi_rank_overlaps and single_rank_overlaps:
        if (
            single_rank_overlaps == {False}
            and len(multi_rank_overlaps) == 1
            and all_overlaps_known
        ):
            overlap_varies = False
        else:
            overlap_varies = len(overlaps) > 1
    else:
        overlap_varies = len(overlaps) > 1

    varies = {
        "tag": len(tags) > 1,
        "degree": len(degrees) > 1,
        "n_ranks": len(ranks) > 1,
        "precision": len(precs) > 1,
        "overlap": overlap_varies,
        "device_mpi": len(device_mpis) > 1,
    }

    # Subtitle collects everything constant across all curves in this BP figure
    subtitle_parts: List[str] = []
    if note:
        subtitle_parts.append(note)
    if not varies["degree"]:
        subtitle_parts.append(f"p = {next(iter(degrees))}")
    if not varies["n_ranks"]:
        subtitle_parts.append(_format_procs(next(iter(ranks)), short=False))
    if not varies["precision"]:
        subtitle_parts.append(next(iter(precs)))
    if not varies["overlap"] and all_overlaps_known:
        if len(overlaps) == 1:
            ov = next(iter(overlaps))
            subtitle_parts.append("overlap on" if ov else "overlap off")
        elif len(multi_rank_overlaps) == 1 and single_rank_overlaps == {False}:
            ov = next(iter(multi_rank_overlaps))
            subtitle_parts.append(
                "overlap on (>1 proc)" if ov else "overlap off (>1 proc)"
            )
    if not varies["device_mpi"] and device_mpis == {"disabled"} and all(
        r.device_mpi == "disabled" for r in runs
    ):
        subtitle_parts.append("host MPI")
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
        if varies["degree"]:
            parts.append(f"p = {r.degree}")
        if varies["n_ranks"]:
            parts.append(_format_procs(r.n_ranks, short=True))
        if varies["precision"]:
            parts.append(r.precision)
        if varies["overlap"] and r.overlap is not None:
            parts.append("overlap" if r.overlap else "no-overlap")
        if varies["device_mpi"] and r.device_mpi:
            parts.append(_format_device_mpi(r.device_mpi))

        if not parts:
            # Single curve (or identical-param duplicates to be disambiguated below)
            parts.append(f"p = {r.degree}")

        if varies["tag"] and len(parts) > 1:
            labels.append(f"{parts[0]} · {', '.join(parts[1:])}")
        else:
            labels.append(", ".join(parts))

    # Disambiguate collisions when multiple runs share identical metadata
    label_groups: Dict[str, List[int]] = {}
    for idx, lbl in enumerate(labels):
        label_groups.setdefault(lbl, []).append(idx)

    # If multiple untagged input groups (e.g. dirA/ with p=1..4 and dirB/ with p=1..2)
    # collide on at least one label, promote source_group uniformly across all runs so
    # non-colliding degrees still carry their group label and share a consistent linestyle.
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


def _assign_curve_styles(
    runs: Sequence[RunSeries],
    labels: Sequence[str],
    varies: Dict[str, bool],
) -> List[Tuple[str, str, object]]:
    """Return (color, marker, linestyle) per curve with consistent p=1..8 styling."""
    styles: List[Tuple[str, str, object]] = []

    if varies["degree"] or len(runs) == 1:
        # Count how many series share the same polynomial degree
        per_deg_counts: Dict[int, int] = {}
        for r in runs:
            per_deg_counts[r.degree] = per_deg_counts.get(r.degree, 0) + 1
        multi_series_per_deg = any(c > 1 for c in per_deg_counts.values())

        # Track secondary group keys so identical configs share a linestyle across p
        secondary_map: Dict[Tuple[object, ...], int] = {}
        for idx, r in enumerate(runs):
            deg_idx = max(0, r.degree - 1)
            color = PALETTE[deg_idx % len(PALETTE)]
            marker = MARKERS[deg_idx % len(MARKERS)]
            if multi_series_per_deg:
                sec_key = (
                    r.tag,
                    r.n_ranks,
                    r.precision,
                    r.overlap,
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


def _import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.colors import to_rgba
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

        return plt, LogLocator, NullFormatter, FuncFormatter, to_rgba
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to generate PDF plots. "
            "Use `--csv <file> --no-plot` to parse logs without matplotlib."
        ) from exc


def _configure_log_axis(
    axis,
    limits: Tuple[float, float],
    LogLocator,
    NullFormatter,
    FuncFormatter,
) -> None:
    """Keep clean 10^k ticks for multi-decade axes; add labeled sub-decade ticks when narrow."""
    lo, hi = limits
    if lo <= 0.0 or hi <= lo:
        return

    k_min = math.ceil(math.log10(lo) - 1e-12)
    k_max = math.floor(math.log10(hi) + 1e-12)
    n_powers = max(0, k_max - k_min + 1)

    if n_powers >= 2:
        axis.set_major_locator(LogLocator(base=10.0, numticks=14))
        axis.set_minor_locator(
            LogLocator(
                base=10.0, subs=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), numticks=14
            )
        )
        axis.set_minor_formatter(NullFormatter())
        return

    ratio = hi / lo
    if ratio <= 2.5:
        subs = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
    elif ratio <= 6.0:
        subs = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
    else:
        subs = (1.0, 2.0, 3.0, 5.0)

    def _fmt_tick(val: float, _pos: int) -> str:
        if val <= 0.0 or not math.isfinite(val):
            return ""
        exp = int(math.floor(math.log10(val) + 1e-12))
        mant = val / (10.0 ** exp)
        if abs(mant - 1.0) < 1e-6:
            return rf"$10^{{{exp}}}$"
        if abs(mant - 10.0) < 1e-6:
            return rf"$10^{{{exp + 1}}}$"
        return rf"${mant:.2g}\times 10^{{{exp}}}$"

    axis.set_major_locator(LogLocator(base=10.0, subs=subs, numticks=12))
    axis.set_major_formatter(FuncFormatter(_fmt_tick))
    axis.set_minor_locator(
        LogLocator(base=10.0, subs=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), numticks=14)
    )
    axis.set_minor_formatter(NullFormatter())


def plot_bp_figure(
    bp: str,
    runs: Sequence[RunSeries],
    metric: str,
    out_path: Path,
    caption: Optional[str] = None,
    note: Optional[str] = None,
    figsize: Tuple[float, float] = (7.4, 4.8),
) -> bool:
    """Render one publication-ready single-panel PDF for a single BP."""
    plt, LogLocator, NullFormatter, FuncFormatter, to_rgba = _import_matplotlib()

    # Sort deterministically for clean legend ordering
    sorted_runs = sorted(
        runs,
        key=lambda r: (
            r.tag or "",
            r.degree,
            r.n_ranks,
            r.precision,
            r.overlap is True,
            r.device_mpi,
            r.source,
            r.run_index,
        ),
    )

    # Extract (x, y) series for the requested metric, dropping runs with no valid points
    valid_runs: List[RunSeries] = []
    series_xy: List[Tuple[List[float], List[float]]] = []
    non_converged_counts: List[int] = []
    skipped_empty = 0

    for run in sorted_runs:
        xs: List[float] = []
        ys: List[float] = []
        nc_count = 0
        for rec in run.cycles:
            y = rec.cg_gdofs_s_proc if metric == "cg" else rec.mv_gdofs_s_proc
            if y is None or y <= 0.0:
                continue
            x = rec.dofs_per_proc
            if x <= 0.0:
                continue
            xs.append(x)
            ys.append(y)
            if metric == "cg" and rec.cg_converged is False:
                nc_count += 1
        if xs:
            valid_runs.append(run)
            series_xy.append((xs, ys))
            non_converged_counts.append(nc_count)
        else:
            skipped_empty += 1

    if skipped_empty > 0:
        print(
            f"Warning: {bp} ({metric}): skipped {skipped_empty} run(s) with no valid "
            f"'{metric}' timing measurements.",
            file=sys.stderr,
        )

    if not valid_runs:
        print(
            f"Warning: {bp} ({metric}): no plottable data points; skipping PDF.",
            file=sys.stderr,
        )
        return False

    labels, subtitle, varies = build_labels_and_subtitle(valid_runs, note=note)
    styles = _assign_curve_styles(valid_runs, labels, varies)

    for lbl, nc in zip(labels, non_converged_counts):
        if nc > 0:
            print(
                f"Warning: {bp} ({metric}): {lbl} had {nc} non-converged cycle(s) ([NoConvergence]).",
                file=sys.stderr,
            )

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.linewidth": 0.9,
        }
    )

    fig, ax = plt.subplots(figsize=figsize)

    max_y = 0.0
    for (xs, ys), label, (color, marker, ls) in zip(series_xy, labels, styles):
        ms = 6.5 if marker == "*" else 4.8
        ax.plot(
            xs,
            ys,
            label=label,
            color=to_rgba(color, 0.55),
            marker=marker,
            linestyle=ls,
            linewidth=1.05,
            markersize=ms,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
            zorder=3,
        )
        max_y = max(max_y, max(ys))

    # Axes scale, labels, and ticks
    ax.set_xscale("log")
    _configure_log_axis(ax.xaxis, ax.get_xlim(), LogLocator, NullFormatter, FuncFormatter)
    ax.set_ylim(0.0, max_y * 1.12 if max_y > 0.0 else 1.0)

    metric_label = "CG Throughput" if metric == "cg" else "Matvec Throughput"
    ax.set_xlabel("DoFs / process", fontsize=10.5, labelpad=6, color="#1A1A1A")
    ax.set_ylabel(
        f"{metric_label}  [GDoF/s / iter / process]",
        fontsize=10.5,
        labelpad=7,
        color="#1A1A1A",
    )

    # Clean title + metadata subtitle (fixed point offset so spacing holds for any --figsize)
    if caption is not None:
        title = caption.replace("{bp}", bp)
    else:
        desc = next((r.description for r in valid_runs if r.description), "")
        if not desc:
            desc = BP_DEFAULT_DESCRIPTIONS.get(bp, "")
        title = f"{bp} — {desc}" if desc else bp

    if title:
        ax.set_title(
            title,
            fontsize=12.0,
            fontweight="bold",
            loc="left",
            pad=22 if subtitle else 10,
            color="#111111",
        )
    if subtitle:
        ax.annotate(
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

    # Subtle grid and clean spines
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#D8D8D8", linewidth=0.75, linestyle="-")
    ax.grid(True, which="minor", axis="x", color="#EEEEEE", linewidth=0.45, linestyle="-")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(axis="both", which="major", labelsize=9.5, colors="#222222", length=4.5)
    ax.tick_params(axis="both", which="minor", length=2.5, colors="#666666")

    # Single-column legend outside on the right so it never overlaps curves
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        ncol=1,
        fontsize=8.8 if len(valid_runs) <= 10 else 8.2,
        labelspacing=0.35 if len(valid_runs) > 12 else 0.5,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CCCCCC",
        borderpad=0.5,
        handlelength=2.2,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plot_bp.py",
        description=(
            "Parse CEED BP1-BP6 raw stdout/Slurm logs (or exported CSVs) and plot "
            "separate publication-ready vector PDFs per BP."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Plot p=1..8 for all BPs (default: CG GDoF/s/iter/proc vs DoFs/proc)\n"
            "  python3 scripts/plot_bp.py results/*.log\n\n"
            "  # Plot pure matvec throughput (or both CG and matvec PDFs)\n"
            "  python3 scripts/plot_bp.py results/*.log --metric matvec\n"
            "  python3 scripts/plot_bp.py results/*.log --metric both\n\n"
            "  # Multi-process weak scaling for a single polynomial degree (p=1)\n"
            "  python3 scripts/plot_bp.py slurm_logs/ --bp bp3 --p 1\n\n"
            "  # Parser-only mode on Slurm/HPC (pure stdlib, no matplotlib required)\n"
            "  python3 scripts/plot_bp.py slurm-*.out --csv summary.csv --no-plot\n\n"
            "  # Plot locally from the exported CSV\n"
            "  python3 scripts/plot_bp.py summary.csv --out-dir figs --note '4x H100'\n\n"
            "  # Compare two machines/runs with custom labels\n"
            "  python3 scripts/plot_bp.py H100=h100_logs/ A100=a100_logs/ --bp bp3 --p 4\n"
        ),
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        metavar="[LABEL=]PATH",
        help=(
            "One or more log files, directories, or exported CSV files. "
            "Prefix with LABEL= (e.g. H100=dir/) to attach a custom legend tag."
        ),
    )

    # Metric option
    parser.add_argument(
        "--metric",
        choices=("cg", "matvec", "both"),
        default="cg",
        help="Iteration timing metric to plot (default: cg).",
    )

    # Filters
    parser.add_argument(
        "--bp",
        nargs="+",
        metavar="BP",
        help="Filter by benchmark(s), e.g. --bp bp3 or --bp 1 3 5.",
    )
    parser.add_argument(
        "--p",
        "--degree",
        dest="degrees",
        nargs="+",
        metavar="DEG",
        help="Filter by polynomial degree(s), e.g. --p 1 4 8 or --p 1-4.",
    )
    parser.add_argument(
        "--ranks",
        nargs="+",
        metavar="N",
        help="Filter by MPI rank / process count(s), e.g. --ranks 1 4 16.",
    )
    parser.add_argument(
        "--precision",
        choices=("fp64", "fp32"),
        help="Filter by floating-point precision.",
    )
    ov_group = parser.add_mutually_exclusive_group()
    ov_group.add_argument(
        "--overlap",
        dest="overlap",
        action="store_true",
        default=None,
        help="Keep only runs with 3-color MPI overlap enabled.",
    )
    ov_group.add_argument(
        "--no-overlap",
        dest="overlap",
        action="store_false",
        help="Keep only runs with MPI overlap disabled.",
    )

    # Outputs
    parser.add_argument(
        "--csv",
        type=Path,
        metavar="FILE",
        help="Export filtered parsed data to a tidy CSV file.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Parse/export only without generating PDFs (requires no matplotlib).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("plots"),
        metavar="DIR",
        help="Output directory for generated PDF files (default: plots).",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional filename prefix for generated PDFs (e.g. 'h100_').",
    )
    parser.add_argument(
        "--caption",
        "--title",
        dest="caption",
        default=None,
        help=(
            "Override the top figure title (default: 'BP<N> — <description>'). "
            "Use '{bp}' to substitute the benchmark name, or '' to hide the title."
        ),
    )
    parser.add_argument(
        "--note",
        default=None,
        help="Optional note prepended to each figure subtitle (e.g. GPU/cluster name).",
    )
    parser.add_argument(
        "--figsize",
        nargs=2,
        type=float,
        metavar=("W", "H"),
        default=(7.4, 4.8),
        help="Figure size in inches: width height (default: 7.4 4.8).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (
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
        bp_filter = parse_bp_filter(args.bp)
        deg_filter = parse_int_filter(args.degrees, "--p")
        rank_filter = parse_int_filter(args.ranks, "--ranks")
        runs = load_inputs(args.inputs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    runs = filter_runs(
        runs,
        bps=bp_filter,
        degrees=deg_filter,
        ranks=rank_filter,
        precision=args.precision,
        overlap=args.overlap,
    )

    if not runs:
        print("Error: no matching benchmark runs found after loading/filtering.", file=sys.stderr)
        return 1

    if args.csv is not None:
        rows_written = write_csv(runs, args.csv)
        print(f"Wrote {rows_written} rows ({len(runs)} run(s)) to {args.csv}")

    if args.no_plot:
        if args.csv is None:
            print(
                f"Parsed {len(runs)} run(s) across "
                f"{', '.join(bp for bp in BP_ORDER if any(r.bp == bp for r in runs))} "
                "(pass --csv FILE to export)."
            )
        return 0

    metrics = ("cg", "matvec") if args.metric == "both" else (args.metric,)
    by_bp: Dict[str, List[RunSeries]] = {}
    for run in runs:
        by_bp.setdefault(run.bp, []).append(run)

    written_pdfs: List[Path] = []
    try:
        for bp in BP_ORDER:
            bp_runs = by_bp.get(bp)
            if not bp_runs:
                continue
            for metric in metrics:
                fname = f"{args.prefix}{bp.lower()}_{metric}.pdf"
                out_path = args.out_dir / fname
                ok = plot_bp_figure(
                    bp=bp,
                    runs=bp_runs,
                    metric=metric,
                    out_path=out_path,
                    caption=args.caption,
                    note=args.note,
                    figsize=(args.figsize[0], args.figsize[1]),
                )
                if ok:
                    written_pdfs.append(out_path)
                    print(f"Saved {out_path}")
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not written_pdfs:
        print("Error: no PDFs were generated.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
