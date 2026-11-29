import numpy as np

class SNIHT:
    """
    K : int
        Desired number of nonzero rows in the solution (support size).
    X0supp : array-like of int or None, optional
        Initial support (row indices of X) of length k. If None, initialized via correlation.
    itermax : int, optional
        Maximum iterations. Default 500.
    errtol : float, optional
        Relative Frobenius stopping tolerance. Default 1e-3.
    """
    def __init__(self, K=None, X0supp=None, itermax=500,errtol=1e-3, return_one_based=False):
        self.K = K
        self.X0supp = X0supp
        self.itermax = int(itermax)
        self.errtol = float(errtol)
                    
    def fit(self,Y, A,printitn=0):
        """
        Simultaneous Normalized Iterative Hard Thresholding (SNIHT) for complex-valued data.
        Multi-measurement (MMV) generalization of NIHT.

        Parameters
        ----------
        Y : np.ndarray (complex), shape (m, q)
            Measurement/response matrix (q snapshots).
        A : np.ndarray (complex), shape (m, n)
            Measurement (predictor/dictionary) matrix.
        printitn : int, optional
            Print progress every `printitn` iterations (0 disables printing). Default 0.
        
        Returns
        -------
        Xnew : np.ndarray (complex), shape (n, q)
            Estimated coefficient matrix with k nonzero rows (at the final support).
        X1supp : np.ndarray of int, shape (k,)
            Estimated support set (sorted ascending). Zero-based by default.
        failure : int
            1 if the algorithm reached itermax without meeting the tolerance, else 0.
        iter : int
            Number of iterations executed (1-based).
        """
        
        # Ensure complex dtype
        Y = np.asarray(Y, dtype=np.complex128)
        A = np.asarray(A, dtype=np.complex128)
        m, n = A.shape
        mY, q = Y.shape
        printitn=0
        
        if self.K is None:
            raise ValueError("K (sparsity level) must be specified.")
        K = self.K
        
        if mY != m:
            raise ValueError(f"Row mismatch: A has {m} rows but Y has {mY} rows.")

        if self.K == None:
            raise ValueError("positional argument 'K' missing")
        
        if not (isinstance(self.K, (int, np.integer)) and 0 < self.K <= n):
            raise ValueError("'k' must be a positive integer no larger than the number of columns of A.")

        # Initial approximation X0
        X0 = np.zeros((n, q), dtype=np.complex128)

        # Initial support if not provided: top-k row energies of A^H Y
        if self.X0supp is None or len(np.atleast_1d(self.X0supp)) == 0:
            R0 = A.conj().T @ Y                           # (n, q)
            row_energy = np.sum(np.abs(R0)**2, axis=1)    # (n,)
            # top-k indices
            if K < n:
                idx_part = np.argpartition(-row_energy, K-1)[:K]
                # sort those k by descending energy for determinism
                X0supp = idx_part[np.argsort(-row_energy[idx_part])]
            else:
                X0supp = np.arange(n)
        else:
            X0supp = np.asarray(self.X0supp, dtype=int).ravel()
            if X0supp.size != K:
                raise ValueError("X0supp must have length K.")
            if np.any((X0supp < 0) | (X0supp >= n)):
                raise ValueError("X0supp contains out-of-range indices.")

        ITERMAX = int(self.itermax)
        ERRORTOL = float(self.errtol)
        failure = 0

        objold = np.inf
        R = Y.copy()  # initial residual (since X0=0)

        for iters in range(1, ITERMAX + 1):
            # Negative gradient: G = A^H R
            G = A.conj().T @ R  # (n, q)

            # Stepsize mu = ||G_S||_F^2 / ||A_S G_S||_F^2 (as in the MATLAB code squared form)
            S = X0supp
            GS = G[S, :]  # (k, q)
            AGS = A[:, S] @ GS
            num = np.linalg.norm(GS, 'fro')
            den = np.linalg.norm(AGS, 'fro')
            if den <= 1e-18:
                # Degenerate case; reduce step to avoid NaN
                mu = 0.0
            else:
                mu = (num / den)**2

            # Next iterate proposal before thresholding
            X1 = X0 + mu * G

            # Detect next support from row energies of X1
            row_energy_X1 = np.sum(np.abs(X1)**2, axis=1)
            if K < n:
                idx_part = np.argpartition(-row_energy_X1, K-1)[:K]
                X1supp  = idx_part[np.argsort(-row_energy_X1[idx_part])]
            else:
                X1supp = np.arange(n)

            # Hard-threshold: keep only rows in X1supp
            Xnew = np.zeros_like(X1)
            Xnew[X1supp, :] = X1[X1supp, :]

            # Objective: ||Y - A Xnew||_F^2
            R = Y - A[:,X1supp] @ Xnew[X1supp, :]
            objnew = float(np.sum(np.abs(R)**2))

            # Backtracking if objective increased
            if objnew > objold:
                # Reduce mu until objective decreases
                while objnew > objold:
                    mu *= 0.5
                    X1 = X0 + mu * G
                    row_energy_X1 = np.sum(np.abs(X1)**2, axis=1)
                    if self.K < n:
                        idx_part = np.argpartition(-row_energy_X1, self.K-1)[:self.K]
                        X1supp = idx_part[np.argsort(-row_energy_X1[idx_part])]
                    else:
                        X1supp = np.arange(n)

                    Xnew.fill(0.0)
                    Xnew[X1supp, :] = X1[X1supp, :]
                    R = Y - A[:,X1supp] @ Xnew[X1supp, :]
                    objnew = float(np.sum(np.abs(R)**2))

            # Stopping criterion: relative Frobenius change
            crit_num = np.linalg.norm(Xnew - X0, 'fro')**2
            denom = np.linalg.norm(Xnew, 'fro')**2
            crit = np.inf if denom <= 1e-18 else crit_num / denom
            if crit < ERRORTOL:
                break
            
            # Progress print
            if printitn and (iters % printitn == 0):
                print(f"{iters:3d} : mu = {mu:.4g} objnew = {objnew:.4g} crit = {crit_val:.3e}")

            # Prepare next iteration
            X0 = Xnew
            X0supp = X1supp
            objold = objnew

        # Failure flag
        if iters == ITERMAX:
            failure = 1

        X1supp_sorted = np.sort(X1supp)

        self.failure =failure 
        self.iters = iters
        self.signal_estimates_ = Xnew
        self.supp = X1supp_sorted
        
        return Xnew, X1supp_sorted