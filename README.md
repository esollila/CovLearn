# Covariance Learning: CL-OMP

Python code for the **Covariance Learning Orthogonal Matching Pursuit** (CL-OMP) method proposed in [1]. CL-OMP is a greedy covariance-learning method for simultaneous sparse recovery (the multiple measurement vector model). It estimates the signal support, the signal powers and the **unknown noise power** jointly.

A demo that reproduces Figure 1 of [1] is included. It compares CL-OMP with SOMP.

## Repository structure

```
src/
  base.py            CLobject: base class shared by the covariance-learning methods
                     (support extraction, source estimates, debiased noise power, ...)
  methods/clomp.py   CLOMP class (fast implementation)
trad_SSR/            classic SSR methods: SOMP, SNIHT
CLOMPbase.py         original functional interface CLOMP(A, Y, K), SOMP(Y, A, K)
simulation_demo.py   reproduces Figure 1 (top panel) of [1]
```

## Usage

Notation: `A` is the M x N dictionary (M = dimension, N = number of atoms), `Y` is the M x T measurement matrix and `K` is the number of sources.

```python
from src.methods import CLOMP

alg = CLOMP(K=K)
alg.fit(A, Y @ Y.conj().T / T)            # sample covariance matrix
alg.supp                                  # estimated support (sorted)
alg.gam, alg.sig                          # signal powers on the support, noise power
X_hat = alg.estimate_sources(A, Y, supp=alg.supp)   # source estimates (posterior means)
```

Option `constrained=True` (default) computes the constrained ML signal powers of Bresler (1988) when the unconstrained estimates on the support are negative. Option `constrained=False` sets them to zero instead. It is recommended to use `constrained=True` as they are guaranteed to be non-negative and the resulting Sigma is guaranteed to be positive definite. 

The original functional interface is still available:

```python
from CLOMPbase import CLOMP
Ilocs, gam0, sigc = CLOMP(A, Y, K)
```

Run the demo from the repository root with `python simulation_demo.py`. It needs `numpy`, `scipy` and `matplotlib` (see `requirements.txt`).

## MATLAB version

The MATLAB version (`CLOMP.m`, `simulation_demo.m`) is no longer maintained and has been removed from the repository. It remains available in the commit history. However, this code was not implemented very robustly (see implementation notes) so I do not receommend to use it. 


## Implementation notes

The Python implementation forms and inverts no M x M matrix inside the greedy loop:

- **Sweep:** the statistics $\mathbf{a}_n^H \boldsymbol{\Sigma}^{-1} \mathbf{a}_n$ and $\mathbf{a}_n^H \boldsymbol{\Sigma}^{-1} \mathbf{S} \boldsymbol{\Sigma}^{-1} \mathbf{a}_n$ come from Woodbury's identity on the current support.
- **ML step:** the ML noise and signal powers on the support use only $k \times k$
 matrices.

One iteration costs $O((r + k) k N)$, where $r =$ rank of the sample covariance matrix. The original code costs $O(M^2 N + M^3)$ per iteration. The result is identical to the original code to machine precision. 

## How to cite

If you use this code, please cite:

[1] E. Ollila, "Matching pursuit covariance learning," in Proc. EUSIPCO-2024, Lyon, France, Aug. 26–30, 2024.

## Contact

Prof. Esa Ollila, Aalto University, http://users.spa.aalto.fi/esollila/
Email: firstname.lastname@aalto.fi
