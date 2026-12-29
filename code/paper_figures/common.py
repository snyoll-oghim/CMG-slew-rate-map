"""Shared T009 paths, read-only source access, and publication style.

Assumptions: quasi-static calculations use exact beta*; closed-loop CSVs use
54.73 deg. Momentum is normalized by h0 = 1. No simulation is rerun here.
"""

import csv
import importlib
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
VERIFY = ROOT / "code"
DATA = ROOT / "results/data"
FIGURES = ROOT / "results/figures"
PREFIX = "20261129_paper_"

# Set before importing NumPy, including when the script is run directly.
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for _name in THREAD_VARIABLES:
    os.environ[_name] = "1"
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".mplconfig")
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, str(CODE))

import numpy as np

BETA_STAR = np.arccos(1.0 / np.sqrt(3.0))  # rad
BETA_CLOSED_LOOP_DEG = 54.73
HALF_PI = np.pi / 2.0
SIGMA_MARGIN = 0.2  # h0/rad
SIGMA_FAILURE = 0.02  # h0/rad
TORQUE_LIMIT = 10.0  # N m
SINGLE_WIDTH = 3.5  # in
DOUBLE_WIDTH = 7.2  # in
PNG_DPI = 300
CONSTRAINED_COLOR = "#0072B2"
NULL_COLOR = "#D55E00"
MP_COLOR = "#009E73"
BOUNDARY_COLOR = "#CC79A7"
GRAY = "#777777"
BLACK = "#000000"
PALETTE = (CONSTRAINED_COLOR, NULL_COLOR, MP_COLOR, BOUNDARY_COLOR,
           "#E69F00", "#56B4E9", "#F0E442", BLACK)
NULL_LABEL = "Guo-candidate gradient-null baseline"
BOUNDARY_LABEL = "Lateral face"
SINGULARITY_LABEL = "Constraint singularity"
DESIGN_CASES = (1, 3, 4, 5)
DOMINANT_AXES = np.array([[0., 0., 1.], [1., -1., 0.], [1., 1., 0.]])
DOMINANT_AXES /= np.linalg.norm(DOMINANT_AXES, axis=1, keepdims=True)


@lru_cache(maxsize=None)
def verifier(name, folder):
    """Import source module name from VERIFY/folder [paths]; return a module [unitless]."""
    sys.path.insert(0, str(VERIFY / folder))
    return importlib.import_module(name)


def wlib():
    """Take no inputs; return the verified exact-beta radial library [rad, h0]."""
    return verifier("20261129_wlib", "")


@contextmanager
def exact_geometry():
    """Take no inputs; yield vlib at beta* [rad], restoring all globals it changes on exit."""
    cmg = importlib.import_module("cmg_pyramid")
    previous = (cmg.BETA_RAD, cmg.C, cmg.S)
    try:
        vl = verifier("20261129_vlib", "verifier")
        vl.set_beta(BETA_STAR)
        yield vl
    finally:
        cmg.BETA_RAD, cmg.C, cmg.S = previous


def fibonacci_sphere(count):
    """Input count [integer]; return the verifier's Fibonacci unit directions (count,3) [1]."""
    index = np.arange(count, dtype=float)
    z = 1.0 - 2.0 * (index + 0.5) / count
    azimuth = np.pi * (3.0 - np.sqrt(5.0)) * index
    transverse = np.sqrt(1.0 - z * z)
    return np.column_stack((transverse * np.cos(azimuth), transverse * np.sin(azimuth), z))


def load_npz(path):
    """Input NPZ path; return independent arrays with source units (h0, rad, or unit directions)."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def read_csv(path):
    """Input CSV path; return typed rows, retaining source units and converting missing values to NaN."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if value in ("True", "False"):
                row[key] = value == "True"
            elif value == "":
                row[key] = np.nan
            else:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def write_csv(path, rows):
    """Input output path and row dictionaries; write union columns in supplied units, return path."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return Path(path)


def plot_style():
    """Take no inputs; configure serif, Okabe-Ito colors and vector PDF fonts; return pyplot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                         "mathtext.fontset": "dejavuserif", "font.size": 8,
                         "axes.labelsize": 8, "axes.titlesize": 9, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.prop_cycle": plt.cycler(color=PALETTE),
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "lines.linewidth": 1.25, "savefig.dpi": PNG_DPI})
    return plt


def save_figure(figure, number, prefix=None):
    """Input Matplotlib figure and paper number; write fixed-width vector PDF and 300 dpi PNG."""
    stem = FIGURES / f"{PREFIX if prefix is None else prefix}fig{number}"
    # No tight bounding-box crop: the physical 3.5/7.2 in width must be preserved.
    figure.savefig(stem.with_suffix(".pdf"), metadata={"Creator": "T009 paper_figures"})
    figure.savefig(stem.with_suffix(".png"), dpi=PNG_DPI)
    import matplotlib.pyplot as plt
    plt.close(figure)
    print(f"Figure {number}: {stem.name}.pdf / .png", flush=True)


def ecdf(axis, values, **style):
    """Input axis and finite scalar samples in x-axis units; plot empirical CDF [1], return line."""
    values = np.sort(np.asarray(values))
    if not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("ECDF requires nonempty finite samples")
    return axis.step(np.r_[values[0], values], np.arange(len(values) + 1) / len(values),
                     where="post", **style)[0]
