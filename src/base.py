import numpy as np
import numbers
from scipy.linalg import cho_factor, cho_solve

def kkt_residual(gamma, d_n, e_n):
    """
    Scale-invariant projected KKT residual of the signal powers,

        rho_gamma = max_n | d_n gamma_n - [ d_n gamma_n + r_n - 1 ]_+ | ,   r_n = e_n / d_n,

    i.e., the CL-FP displacement [gamma_n + (r_n - 1)/d_n]_+ - gamma_n measured in units
    of 1/d_n. It vanishes if and only if gamma satisfies the KKT conditions
    (r_n = 1 if gamma_n > 0, r_n <= 1 if gamma_n = 0), it is dimensionless (invariant to
    scaling the data and the noise power by a common factor), and for gamma_n > 0 away
    from the boundary it equals |r_n - 1| = |e_n/d_n - 1|.
    """
    dg = d_n * gamma
    return float(np.max(np.abs(dg - np.maximum(dg + e_n / d_n - 1.0, 0.0))))


def noise_kkt_residual(sig, d_sig, e_sig, sig_min):
    """
    Scale-invariant projected KKT residual of the noise power,

        rho_sigma = | sig - [ sig * r_sig ]_{sig_min} | / sig ,   r_sig = e_sig / d_sig,

    the relative CL-FP noise displacement. It vanishes if and only if the KKT conditions
    of the noise power hold, and it equals |r_sig - 1| when the floor is inactive.
    """
    return abs(max(sig * e_sig / d_sig, sig_min) - sig) / sig


class CLobject():
    # def __init__(self):
    #     self.verbose = False
    
    def support(self, K):
        """
        Get the indices of the K largest entries in the estimated gammas.

        Parameters
        ----------
        K : int
            Number of largest entries to select.

        Returns
        -------
        Ilocs : np.ndarray
            Indices of the K largest entries in gammas, sorted ascending.
        """
        if not hasattr(self, 'gammas'):
            raise ValueError("fit method must be called before support extraction.")
        
        Ilocs = np.argsort(-self.gammas)[:K]
        Ilocs = np.sort(Ilocs)
        self.supp = Ilocs
        return Ilocs
        
    def debiased_noise(self, A, SCM, supp=None):
        """
        Debiased (subspace) estimate of the noise power on a given support,

            sig_db = tr( P_perp SCM ) / (M - r),   P_perp = I - P_{A_supp},  r = rank(A_supp),

        i.e., the average power of the data in the orthogonal complement of the span of
        the selected atoms. It is unbiased when supp contains the true support (r < M).

        Rationale: with a large dictionary (N > M) the joint ML estimate of the noise
        power is biased downward, because many small signal powers of inactive atoms
        can absorb noise (A A^H is close to a multiple of I for random dictionaries).
        Re-estimating sigma^2 on the estimated support removes this bias. Can be used
        with any CL method (with known or estimated noise power); it does not change
        self.sig.

        Parameters
        ----------
        A : (M, N) ndarray
        SCM : (M, M) ndarray, sample covariance matrix
        supp : array of int, optional
            Support (atom indices). If None, self.supp is used (call support(K) first).

        Returns
        -------
        sig_db : float  (also stored in self.sig_debiased)
        """
        if supp is None:
            if not hasattr(self, "supp") or self.supp is None:
                raise ValueError("No support given: call support(K) first or pass supp.")
            supp = self.supp
        A = np.asarray(A)
        SCM = np.asarray(SCM)
        M = A.shape[0]
        # orthonormal basis of span(A_supp); rank-revealing via SVD
        U, s, _ = np.linalg.svd(A[:, np.asarray(supp)], full_matrices=False)
        r = int(np.sum(s > s[0] * max(A.shape) * np.finfo(float).eps)) if s.size else 0
        if r >= M:
            raise ValueError("debiased_noise needs rank(A_supp) < M (support too large).")
        Q = U[:, :r]
        # tr(P_perp SCM) = tr(SCM) - tr(Q^H SCM Q)
        tr_perp = np.real(np.trace(SCM)) - np.real(np.trace(Q.conj().T @ SCM @ Q))
        self.sig_debiased = max(float(tr_perp) / (M - r), np.finfo(float).tiny)
        return self.sig_debiased

    def compute_loss(self,SigmaY,RY):
        """ 
        Function to compute the negative log-likelihood loss for given SigmaY and RY.
        
            SigmaY: (M, M) positive definite
            RY:     (M, M) positive semidefinite
        """
        
        # X = np.linalg.solve(SigmaY, RY)
        # f_tmp  = np.real(np.trace(X)) # should be the same as f
        # g_tmp = np.log(np.linalg.det(SigmaY)) # should be the same as g

        c, lower = cho_factor(SigmaY, overwrite_a=False, check_finite=False)
        assert np.all(np.diag(c) > 0)
        X = cho_solve((c, lower), RY)
        f  = np.real(np.trace(X))
        g = 2.0 * np.sum(np.real(np.log(np.diag(c))))
        loss = f+g
        self.loss_ = loss.item()
        
        return self.loss_
    
    def estimate_sources(self, A, Y, supp=None, sig=None):
        """
        Plug-in posterior means of the sources on the support supp (all atoms if None),
        computed with the noise power sig (default self.sig; e.g. pass
        sig=self.sig_debiased to use the debiased noise power).
        """
        sig = self.sig if sig is None else sig
        N, M = A.shape 
        
        #if self.supp is None:
        #    raise ValueError("Support indices not set. Call support() method first.")

        if supp is None:
            supp = np.arange(M) # use all atoms if support not provided
            
        Am = A[:,supp]
        gam0 = self.gammas[supp]
            
        SigmaY = sig * np.eye(N) + Am @ np.diag(gam0) @ Am.conj().T # covariance matrix

        # compute B = SigmaY^{-1} A without explicitly inverting SigmaY
        cF = cho_factor(SigmaY, lower=True, check_finite=False, overwrite_a=False)
        B = cho_solve(cF, Am, check_finite=False)

        W = B*gam0
        if len(supp) < M:
            self.signal_estimates_ = np.zeros((M, Y.shape[1]), dtype=Y.dtype)
            self.signal_estimates_[supp,:] = W.conj().T @ Y
        else:   
            self.signal_estimates_ = W.conj().T @ Y
            
        self.weights_ = W
        
        return self.signal_estimates_
    
    def compute_gamma_init(self,A, RY):
        """
        Python implementation of CWOpt (coordinate-wise optimization with
        Sherman–Morrison rank-1 updates) using 1 cycle of coordinate descent. Used for initialization. 

        Parameters
        ----------
        A : np.ndarray (complex)
            Dictionary matrix of shape (N, M).
        RY : np.ndarray (complex)
            Sample covariance matrix of shape (N, N).

        Returns
        -------
        gamma : np.ndarray (float)
            Length-M vector of estimated source powers.
        """
        # Ensure complex dtype for matrices; gamma stays real
        N,M = A.shape
        gamma = np.zeros(M, dtype=float)
        SigmaYinv = (1.0 / self.sig) * np.eye(N, dtype=np.complex128)
        for indx in range(M):
         
            a = A[:, indx]                 # (N,)
            b = SigmaYinv @ a              # (N,)
            # c = real(a^H b)
            c = float(np.real(np.vdot(a, b)))  # vdot does conj(a) @ b
            if c < 1e-12:
                c = 1e-12
            # tmp = (real(b^H RY b) - c) / c^2
            Ry_b = RY @ b
            bh_Ry_b = float(np.real(np.vdot(b, Ry_b)))
            tmp = (bh_Ry_b - c) / (c * c)

            d = max(tmp,0.0)  # ensure nonnegativity
            gamma[indx] = d

            # Sherman–Morrison rank-1 update when d != 0:
            # SigmaYinv <- SigmaYinv - (d / (1 + d*c)) * b b^H
            if d != 0.0:
                factor = d / (1.0 + d * c)
                SigmaYinv -= factor * np.outer(b, b.conj())

        return gamma     

    def compute_KKT_loss(self, A, gam, SCM):
        
        M, N = A.shape
        sig = self.sig
        W = A * np.sqrt(gam)
        SigmaY = W @ W.conj().T
        SigmaY.flat[::M + 1] += sig
        
        # Solve SigmaY B = A for B (M, N) without forming the inverse.
        # SigmaY is rebuilt every iteration, so it is safe to overwrite it in place.
        cF = cho_factor(SigmaY, lower=True, check_finite=False, overwrite_a=True)
        B = cho_solve(cF, A, check_finite=False)

        # Numerator and denominator for the gamma update
        SCM_B = SCM @ B
        e_n = np.einsum('ij,ij->j', B.conj(), SCM_B).real  # a' SigmaY^-1 RY SigmaY^-1 a
        d_n = np.einsum('ij,ij->j', A.conj(), B).real      # Re(a_n^H SigmaY^-1 a_n)
            
        gradient = d_n - e_n
        err = kkt_residual(gam, d_n, e_n)
        return gradient, err
        
