"""
CLOMPbase.py
============
Backward-compatible functional interface to CL-OMP and SOMP (the original API of
this repository). New code should use the classes directly:

    from src.methods import CLOMP
    alg = CLOMP(K=K); alg.fit(A, SCM)          # alg.supp, alg.gam, alg.sig

Author: Esa Ollila, Aalto University
"""

import numpy as np

from src.methods import CLOMP as _CLOMP
from trad_SSR import SOMP as _SOMP


def CLOMP(A, Y, K):
    """
    CL-OMP (original interface).

    Parameters
    ----------
    A : (M, N) dictionary;  Y : (M, T) measurements;  K : number of sources

    Returns
    -------
    Ilocs : (K,) support (sorted);  gam0 : (K,) signal powers;  sigc : noise power
    """
    Y = np.asarray(Y)
    alg = _CLOMP(K=int(K))
    alg.fit(A, Y @ Y.conj().T / Y.shape[1])
    return alg.supp, alg.gam, alg.sig


def SOMP(Y, A, K):
    """SOMP (original interface): returns (X, S) with X (K, T) and S (K,) sorted."""
    alg = _SOMP(K=int(K))
    alg.fit(Y, A)
    return alg.signal_estimates_[alg.supp, :], alg.supp
