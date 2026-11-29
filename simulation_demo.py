#!/usr/bin/env python3
"""
simulation_demo.py
==================
Reproduces the simulation study (Figure 1, top panel) of

    [1] E. Ollila, "Matching pursuit covariance learning", EUSIPCO-2024,
        Lyon, France, Aug. 26-30, 2024.

Probability of exact recovery and of missed detection versus SNR for CL-OMP and
SOMP, for a growing dimension M of the measurement vectors.

Setting: N = 256 atoms (complex Gaussian dictionary with unit-norm columns), K = 4
Gaussian sources with powers 0, -1, -2 and -4 dB relative to the SNR of the first
source, T = 16 measurement vectors, unit noise power. The noise power is unknown
to both methods.

Notation: M = dimension (number of sensors), N = number of atoms,
T = number of measurement vectors (the paper writes N, M and L, respectively).

Usage:  python simulation_demo.py      (run from the repository root)
@author: Esa Ollila
"""

import time

import numpy as np
import matplotlib.pyplot as plt

from src.methods import CLOMP
from trad_SSR import SOMP

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
N = 256                                  # number of atoms
K = 4                                    # number of sources
T = 16                                   # number of measurement vectors
DIMS = [8, 16, 32, 64]                   # dimensions M (one panel each)
SNR = np.arange(1, 11)                   # SNR of the first source (dB)
OFFSETS_DB = np.array([0.0, 1.0, 2.0, 4.0])   # source k has SNR - OFFSETS_DB[k]
NRSIM = 250                              # Monte Carlo trials (2000 in the paper)
SEED = 0


def gaussian_dictionary(M, N, rng):
    """Complex Gaussian M x N dictionary with unit-norm columns."""
    A = rng.standard_normal((M, N)) + 1j * rng.standard_normal((M, N))
    return A / np.linalg.norm(A, axis=0)


def generate_data(M, powers, rng):
    """One MMV data set Y = A[:, loc] X + E with unit-power noise."""
    A = gaussian_dictionary(M, N, rng)
    loc = np.sort(rng.choice(N, K, replace=False))
    X = np.sqrt(powers)[:, None] * (rng.standard_normal((K, T))
                                    + 1j * rng.standard_normal((K, T))) / np.sqrt(2)
    E = (rng.standard_normal((M, T)) + 1j * rng.standard_normal((M, T))) / np.sqrt(2)
    return A[:, loc] @ X + E, A, loc


METHODS = {"CL-OMP": CLOMP(K=K), "SOMP": SOMP(K=K)}
STYLES = {"CL-OMP": "ro-", "SOMP": "bx-."}

if __name__ == "__main__":
    shape = (len(DIMS), len(SNR))
    rec = {m: np.zeros(shape) for m in METHODS}       # exact recovery rate
    md = {m: np.zeros(shape) for m in METHODS}        # fraction of missed sources
    cpu = {m: np.zeros(shape) for m in METHODS}       # mean CPU time (s)

    for ii, M in enumerate(DIMS):
        print(f"\n*** M = {M}, N = {N}, T = {T}, K = {K} ***")
        for jj, snr in enumerate(SNR):
            print(f"  SNR = {snr:2d} dB ", end="", flush=True)
            powers = 10.0 ** ((snr - OFFSETS_DB) / 10.0)
            rng = np.random.default_rng(SEED)             # common random numbers
            for it in range(NRSIM):
                Y, A, loc = generate_data(M, powers, rng)
                SCM = Y @ Y.conj().T / T
                for name, alg in METHODS.items():
                    t0 = time.perf_counter()
                    if name == "SOMP":
                        alg.fit(Y, A)
                    else:
                        alg.fit(A, SCM)
                    cpu[name][ii, jj] += time.perf_counter() - t0
                    n_miss = len(np.setdiff1d(loc, alg.supp))
                    md[name][ii, jj] += n_miss / K
                    rec[name][ii, jj] += float(n_miss == 0)
                if it % 25 == 0:
                    print(".", end="", flush=True)
            print()

    for d in (rec, md, cpu):
        for m in d:
            d[m] /= NRSIM

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    for values, ylabel in [(rec, "Exact recovery"), (md, "Probability of missed detection")]:
        plt.figure(figsize=(4 * len(DIMS), 3.5))
        for ii, M in enumerate(DIMS):
            ax = plt.subplot(1, len(DIMS), ii + 1)
            for m in METHODS:
                ax.plot(SNR, values[m][ii], STYLES[m], label=m, linewidth=0.8, markersize=6)
            ax.set_title(f"M = {M}")
            ax.set_xlabel("SNR (dB)")
            if ii == 0:
                ax.set_ylabel(ylabel)
            ax.set_ylim([0, 1.02])
            ax.grid(True)
            ax.legend()
        plt.tight_layout()
    plt.show()

    for m in METHODS:
        print(f"{m}: mean CPU time {1e3 * cpu[m].mean():.2f} ms")
