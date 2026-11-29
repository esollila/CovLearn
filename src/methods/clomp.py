import numpy as np
import numbers
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from ..base import CLobject


class CLOMP(CLobject):
    """
    CLOMP: Covariance Learning Orthogonal Matching Pursuit (CL-OMP) for joint
    estimation of the signal support, the signal powers gamma and the noise power
    sigma^2 (the noise power is NOT assumed known).

    See reference:
        E. Ollila, "Matching pursuit covariance learning", in Proc. EUSIPCO-2024,
        Lyon, France, Aug. 26-30, 2024.

    Model: Sigma = A diag(gamma) A^H + sigma^2 I. CL-OMP adds one atom per iteration
    (K iterations in total):

      1) Sweep: for every atom not yet selected, the optimal power of the atom given
         the current Sigma and its error (decrease of the negative log-likelihood),
             gamma_n = max( e_n/d_n^2 - 1/d_n , 0 ),
             eps_n   = log(1 + gamma_n d_n) - gamma_n d_n ,
         with d_n = a_n^H Sigma^{-1} a_n and e_n = a_n^H Sigma^{-1} SCM Sigma^{-1} a_n.
      2) Support update: add the atom with the smallest eps_n.
      3) Provisional solution: ML estimates on the current support S (|S| = k < M),
             sigma^2 = tr( (I - P_S) SCM ) / (M - k),
             gamma_S = diag( A_S^+ (SCM - sigma^2 I) A_S^{+H} ),
         and, if some gamma_S are negative, the constrained ML estimates of
         Bresler (1988) [constrained=True, default] or gamma_S <- max(gamma_S, 0)
         [constrained=False]. It is recommended to use the constrained ML estimates, 
         as they are guaranteed to be non-negative and the resulting Sigma is guaranteed 
         to be positive definite.
       4) Sigma <- A_S diag(gamma_S) A_S^H + sigma^2 I.

    The returned noise power is the subspace (ML) estimate on the selected support,
    so it does not suffer from the downward bias of the joint ML estimate over the
    full dictionary.

    Implementation (fast): no M x M matrix is formed or inverted inside the loop.
    With SCM = S_h S_h^H (S_h of size M x r, r = rank(SCM) <= min(M, T)),
    Q = S_h^H A (r x N, computed once) and Z = A_S^H A (k x N, one row added per
    iteration), Woodbury's identity gives, with D = (sigma^2 Gamma_S^{-1} + A_S^H A_S)^{-1}
    (computed in the stable form Gamma^{1/2} (sigma^2 I + Gamma^{1/2} G Gamma^{1/2})^{-1}
    Gamma^{1/2}, valid also for zero powers),

        d_n = ( ||a_n||^2 - z_n^H D z_n ) / sigma^2,
        e_n = || q_n - Q_S D z_n ||^2 / sigma^4,

    and all quantities of step 3 are k x k (G = A_S^H A_S and A_S^H SCM A_S = Q_S^H Q_S).
    One iteration therefore costs O((r + k) k N) operations instead of O(M^2 N + M^3).

    Parameters
    ----------
    K : int
        Number of atoms (non-zero sources) to select, K < M.
    constrained : bool, optional
        If True (default), negative unconstrained power estimates in step 3 are
        replaced by the constrained ML estimates (Bresler, 1988). If False, they
        are set to zero (Algorithm 1 of the paper).

    Attributes (after fit)
    ----------------------
    supp : (K,) int array
        Selected atoms, sorted ascending.
    supp_order : (K,) int array
        Selected atoms in the order of selection.
    gammas : (N,) float array
        Signal powers (zero outside the selected support).
    gam : (K,) float array
        Signal powers of the atoms in supp (= gammas[supp]).
    sig : float
        Estimated noise power sigma^2.
    iters : int
        Number of iterations (= K).
    """

    def __init__(self, K=None, constrained=True):
        if K is not None and (not isinstance(K, numbers.Integral) or K <= 0):
            raise ValueError("'K' must be a positive integer")
        self.K = K
        self.constrained = bool(constrained)

    def fit(self, A, SCM):
        """
        Run CL-OMP.

        Parameters
        ----------
        A : (M, N) complex ndarray
            Dictionary (sensing) matrix.
        SCM : (M, M) complex ndarray
            Sample covariance matrix (1/T) Y Y^H.

        Returns
        -------
        supp : (K,) int array
            Selected atoms, sorted ascending.
        """
        A = np.asarray(A, dtype=np.complex128)
        SCM = np.asarray(SCM, dtype=np.complex128)
        M, N = A.shape
        K = self.K
        if K is None:
            raise ValueError("'K' must be given")
        if K >= M or K > N:
            raise ValueError(f"'K'={K} must be smaller than M={M} (and at most N={N})")

        # ---- precomputation ----------------------------------------------------------
        # SCM = S_h S_h^H (eigh is robust also for rank-deficient SCM, T < M)
        lam, U = np.linalg.eigh(SCM)
        keep = lam > max(lam[-1], 0.0) * 1e-12
        S_h = U[:, keep] * np.sqrt(lam[keep])            # (M, r)
        Q = S_h.conj().T @ A                             # (r, N), column n = S_h^H a_n
        anorm2 = (A.real ** 2 + A.imag ** 2).sum(axis=0) # ||a_n||^2
        trS = float(np.real(np.trace(SCM)))

        sel = np.empty(K, dtype=int)                     # selection order
        available = np.ones(N, dtype=bool)
        Z = np.empty((K, N), dtype=np.complex128)        # rows a_i^H A for selected i
        QS_all = np.empty((Q.shape[0], K), dtype=np.complex128)   # Q[:, sel] (columns)
        sig = trS / M                                    # sigma^2 at gamma = 0
        gam = np.zeros(0)
        D = np.zeros((0, 0), dtype=np.complex128)        # (sig Gamma^{-1} + G)^{-1}

        for k in range(K):
            # ---- 1) sweep: d_n, e_n at the current Sigma -------------------------
            Zk = Z[:k]                                   # (k, N)
            DZ = D @ Zk                                  # (k, N)
            d_n = (anorm2 - (Zk.real * DZ.real + Zk.imag * DZ.imag).sum(axis=0)) / sig
            R = Q - QS_all[:, :k] @ DZ                   # (r, N): sig * S_h^H Sigma^{-1} a_n
            e_n = (R.real ** 2 + R.imag ** 2).sum(axis=0) / sig ** 2
            np.maximum(d_n, 1e-14, out=d_n)              # guards against round-off only
            gamma = np.maximum(e_n / d_n ** 2 - 1.0 / d_n, 0.0)
            tmp = gamma * d_n
            eps = np.log1p(tmp) - tmp                    # decrease of the NLL (<= 0)

            # ---- 2) support update ------------------------------------------------
            eps[~available] = np.inf
            i_k = int(np.argmin(eps))
            sel[k] = i_k
            available[i_k] = False
            Z[k] = A[:, i_k].conj() @ A                  # a_{i_k}^H A
            QS_all[:, k] = Q[:, i_k]

            # ---- 3) provisional ML solution on the support (all k x k) ------------
            s = sel[:k + 1]
            G = Z[:k + 1, s]                             # A_S^H A_S
            QS = QS_all[:, :k + 1]
            RA = QS.conj().T @ QS                        # A_S^H SCM A_S
            cG = cho_factor(G, lower=True, check_finite=False)
            GinvRA = cho_solve(cG, RA, check_finite=False)
            trPS = float(np.real(np.trace(GinvRA)))      # tr(P_S SCM)
            alpha = max(trS - trPS, 0.0)                 # tr((I - P_S) SCM)
            sig = alpha / (M - k - 1)
            # gamma_S = diag(G^{-1} RA G^{-1}) - sig * diag(G^{-1})
            Ginv = cho_solve(cG, np.eye(k + 1), check_finite=False)
            gam = np.real(np.diag(GinvRA @ Ginv)) - sig * np.real(np.diag(Ginv))
            if np.any(gam <= 0):
                if self.constrained:
                    gam, sig = _bresler_ml(G, RA, alpha, M)
                else:
                    gam = np.maximum(gam, 0.0)
            sig = max(sig, np.finfo(float).tiny)

            # ---- 4) Sigma update, through D = (sig Gamma^{-1} + G)^{-1} -------------
            if k < K - 1:
                g_half = np.sqrt(gam)
                C = sig * np.eye(k + 1) + g_half[:, None] * G * g_half[None, :]
                D = g_half[:, None] * cho_solve(cho_factor(C, lower=True, check_finite=False),
                                                np.diag(g_half), check_finite=False)

        order = np.argsort(sel)
        self.supp_order = sel.copy()
        self.supp = sel[order]
        self.gam = gam[order]
        self.gammas = np.zeros(N)
        self.gammas[self.supp] = self.gam
        self.sig = sig
        self.iters = K
        return self.supp

    def support(self, K=None):
        """
        Support of size K (default: the fitted K). For K smaller than the fitted K,
        the first K atoms in the order of selection are returned (sorted ascending).
        """
        if not hasattr(self, "supp_order"):
            raise ValueError("fit method must be called before support extraction.")
        if K is None:
            K = len(self.supp_order)
        if K > len(self.supp_order):
            raise ValueError(f"Requested K={K} exceeds the fitted support size "
                             f"{len(self.supp_order)}")
        self.supp = np.sort(self.supp_order[:K])
        return self.supp


def _bresler_ml(G, RA, alpha, M):
    """
    Constrained ML estimates of the signal powers and the noise power on a fixed
    support with k atoms (Bresler, 1988, Algorithm I), from k x k quantities only.

    Parameters
    ----------
    G : (k, k) A_S^H A_S        RA : (k, k) A_S^H SCM A_S
    alpha : tr((I - P_S) SCM)   M : dimension

    Returns
    -------
    gam : (k,) signal powers (diagonal of the estimated signal covariance)
    sig : noise power
    """
    k = G.shape[0]
    L = np.linalg.cholesky(G)                            # G = L L^H
    Linv = solve_triangular(L, np.eye(k), lower=True)
    X = Linv @ RA @ Linv.conj().T
    phi, V = np.linalg.eigh((X + X.conj().T) / 2)        # ascending eigenvalues
    # candidate noise powers when the j smallest eigenvalues are attributed to noise
    n_sig = np.arange(k, -1, -1)                         # number of signal components
    sigmasq = (alpha + np.concatenate(([0.0], np.cumsum(phi)))) / (M - n_sig)
    lower = np.concatenate(([0.0], phi))
    upper = np.concatenate((phi, [np.inf]))
    ii = int(np.flatnonzero((sigmasq >= lower) & (sigmasq <= upper))[0])
    sig = float(sigmasq[ii])
    n_keep = n_sig[ii]
    psi = np.maximum(phi[::-1] - sig, 0.0)               # descending
    psi[n_keep:] = 0.0
    W = Linv.conj().T @ V[:, ::-1]
    gam = np.real(np.einsum("ij,j,ij->i", W, psi, W.conj()))
    return gam, sig
