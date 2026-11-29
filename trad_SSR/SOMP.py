import numpy as np

#%%
class SOMP:
    """
    Simultaneous Orthogonal Matching Pursuit (SOMP) for complex-valued data.

    Parameters
    ----------
    K : int
        Sparsity level (number of atoms to select).
    return_one_based : bool, optional
        If True, return 1-based indices (MATLAB-style). Default False.
    """
    
    def __init__(self, K):
        self.K = K

    def fit(self, Y, A):
        """
        Fit the SOMP model to the data.

        Parameters
        ----------
        Y : np.ndarray, shape (N, L), complex
            Measurement matrix (multiple snapshots).
        A : np.ndarray, shape (N, M), complex
            Dictionary (sensing) matrix.

        Returns
        -------
        X : np.ndarray, shape (K, L), complex coefficient matrix in the selected atom order
            Note: if S is sorted at the end, X rows are not re-ordered.
        S : np.ndarray, shape (K,), int
            Selected atom indices. Sorted ascending at the end.
            Zero-based by default; set return_one_based=True for 1-based.
        """
        K = self.K

        Y = np.asarray(Y, dtype=np.complex128)
        A = np.asarray(A, dtype=np.complex128)
        N, L = Y.shape
        N_A, M = A.shape
        if N_A != N:
            raise ValueError(f"Row mismatch: Y has {N} rows but A has {N_A} rows.")
        if not (isinstance(K, (int, np.integer)) and 0 < K <= M):
            raise ValueError("K must be a positive integer no larger than the number of columns of A.")

        X = np.zeros((K, L), dtype=np.complex128)
        R = Y.copy()
        S = np.zeros(K, dtype=int)

        for k in range(K):
            # E = sum(abs(A'*R), 2) in MATLAB
            # A^H R -> shape (M, L); abs -> (M, L); sum over snapshots -> (M,)
            E = np.sum(np.abs(A.conj().T @ R), axis=1)
            pos = int(np.argmax(E))
            S[k] = pos

            V = A[:, S[:k+1]]  # selected atoms so far, shape (N, k+1)
            # Compute pseudoinverse least-squares solution for current support X(1:k, :) = pinv(V) * Y (MATLAB)
            X[:k+1, :] = np.linalg.pinv(V) @ Y

            # Residual update
            R = Y - V @ X[:k+1, :]

        # Sort support indices (note: X rows are not re-ordered to match sorted S,
        # mirroring the provided MATLAB code behavior)

        Xfull = np.zeros((M, L), dtype=np.complex128)
        Xfull[S, :] = X  # place the K rows of X into their original positions in Xfull
        self.signal_estimates_ = Xfull
        self.supp =  np.sort(S)

        return self.signal_estimates_, self.supp