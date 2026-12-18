"""
Faster implementation of Delta-VFE pivoted Cholesky compared to the one available in delta_vfe.py(Algorithm 5.2 / Remark 5.4).

delta_vfe_pivots_fast has the same arguments and return value as delta_vfe_pivots_batched in delta_vfe.py and
selects exactly the same pivots for the same seed. The random draws use the same numpy calls in the same order,
and every quantity is computed by the same formulas (residual columns of the candidates are formed explicitly).
Only redundant work and memory traffic are removed:

  1. The factor is stored transposed in one preallocated array, Lt = L^T (m x n). Each pivot writes one contiguous
     row, instead of np.column_stack copying the whole n x r factor in every iteration (O(n r^2) in total).
     Candidate kernel entries are read as the contiguous rows K[S, :] (K is symmetric) instead of K[:, S].
  2. a_j = u_j^T Sigma^{-1} u_j is computed as ||u_j||^2 / sigma2 - w_j^T B w_j / sigma2^2 with W = U L (s x r).
     Z = Sigma^{-1} U (n x s) is never formed. The winner's w is reused as L^T u in the update of B.
  3. b_j = u_j^T Sigma^{-1} y is computed as u_j^T y / sigma2 - w_j^T B g / sigma2^2 with g = L^T y, which gains one
     entry per pivot. v = Sigma^{-1} y is not recomputed in every iteration.
  4. B = (I + sigma2^{-1} L^T L)^{-1} is kept in one preallocated m x m array. The rank-1 part of the block update
     (Lemma 5.3) is applied in place to its leading r x r block with the BLAS routine dger of numpy's own OpenBLAS.
     If this numpy build does not export that routine, an in-place numpy update is used (same result).

Per iteration this leaves two products of size s x r x n and O(r^2 s) work for B.
"""
import ctypes
import glob
import os

import numpy as np


# ---- in-place rank-1 update B[:r, :r] += alpha * x x^T -------------------------------------------------------------
# Taken from numpy's bundled OpenBLAS so that all BLAS calls run in one library and one thread pool. (scipy ships a
# second OpenBLAS; mixing both with several threads makes their worker threads compete for the cores.)
_dger = None
for _lib in glob.glob(os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs", "*openblas*")):
    try:
        _h = ctypes.CDLL(_lib)
    except OSError:
        continue
    if hasattr(_h, "scipy_cblas_dger64_"):
        _dger = _h.scipy_cblas_dger64_                      # cblas_dger with 64-bit integers
        _dger.restype = None
        _dger.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_double,
                          ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
                          ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
                          ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
        break


def _rank1_update_inplace(B_buf: np.ndarray, r: int, alpha: float, x: np.ndarray):
    """
    In-place update of the leading block of a preallocated buffer: B_buf[:r, :r] += alpha * x x^T.

    :param B_buf ((m, m)-np.ndarray): C-ordered buffer whose leading r x r block holds B.
    :param r (int): current size of B.
    :param alpha (float): scalar factor.
    :param x ((r,)-np.ndarray): update vector.
    """
    if _dger is None:
        B_buf[:r, :r] += alpha * np.multiply.outer(x, x)
        return
    x = np.ascontiguousarray(x, dtype=np.float64)
    dp = ctypes.POINTER(ctypes.c_double)
    _dger(101, r, r, alpha, x.ctypes.data_as(dp), 1, x.ctypes.data_as(dp), 1,       # 101 = CblasRowMajor
          B_buf.ctypes.data_as(dp), B_buf.shape[0])


def delta_vfe_pivots_fast(K: np.ndarray, y: np.ndarray, m: int, sigma2: float, s: int = 64, seed: int = 0,
                          stop_if_nonpositive_gain: bool = False, eps: float = 1e-14,
                          kernel_columns: list | None = None) -> list[int]:
    """
    Delta-VFE pivoted Cholesky (Algorithm 5.2 and Remark 5.4), faster implementation of delta_vfe_pivots_batched.
    Same arguments, same return value and the same pivots.

    :param K (np.ndarray): full nxn kernel matrix to approximate.
    :param y (np.ndarray): output data vector.
    :param m (int): maximum target rank.
    :param sigma2 (float): squared noise variance.
    :param s (int): batch factor.
    :param seed (int): RNG seed.
    :param stop_if_nonpositive_gain (bool): optional safeguard, as in delta_vfe_pivots_batched.
    :param eps: numerical safeguard.
    :param kernel_columns (list or None): if a list is given, it is cleared and, after every accepted pivot, the number
            of distinct kernel columns evaluated so far is appended (a candidate drawn again in a later iteration is
            counted once, i.e. its column is assumed to be kept). Does not change the pivots.
    :return: list of pivots.
    """
    K = np.asarray(K, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)

    n = K.shape[0]
    if K.ndim != 2 or K.shape[1] != n:
        raise ValueError("K must be square.")
    if y.shape[0] != n:
        raise ValueError("y has incompatible shape.")
    if m < 0:
        raise ValueError("m must be nonnegative.")
    if sigma2 <= 0:
        raise ValueError("sigma2 must be positive.")
    if s <= 0:
        raise ValueError("s must be positive.")

    rng = np.random.default_rng(seed)
    s2, s4 = sigma2, sigma2 * sigma2

    Lt = np.zeros((m, n), dtype=np.float64)       # Lt[:r] = L^T
    B_buf = np.zeros((m, m), dtype=np.float64)    # B_buf[:r, :r] = B
    g = np.zeros(m, dtype=np.float64)             # g[:r] = L^T y
    d = np.diag(K).astype(np.float64).copy()      # residual diagonal (pivots have d = 0)
    pivots: list[int] = []
    if kernel_columns is not None:
        kernel_columns.clear()
        evaluated = np.zeros(n, dtype=bool)                   # columns of K evaluated so far

    for r in range(m):
        # candidate batch S proportional to the residual diagonal (same eligibility set and RNG call as the original)
        eligible = np.flatnonzero(d > eps)
        if eligible.size == 0:
            break
        weights = d[eligible]
        wsum = float(weights.sum())
        if wsum <= 0.0:
            break
        S = rng.choice(eligible, size=min(s, eligible.size), replace=False, p=weights / wsum)

        if kernel_columns is not None:
            evaluated[S] = True
        Lr, B = Lt[:r], B_buf[:r, :r]

        # normalized residual columns of the candidates, stored as rows: U = (K[S,:] - L[S,:] L^T) / sqrt(d_S)
        T = K[S, :] - Lr[:, S].T @ Lr if r else K[S, :].copy()
        U = T / np.sqrt(d[S])[:, None]
        unorm2 = np.einsum("ij,ij->i", U, U)                       # ||u_j||^2
        uy = U @ y                                                 # u_j^T y

        if r:
            W = U @ Lr.T                                           # rows w_j = L^T u_j
            BW = W @ B
            a = unorm2 / s2 - np.einsum("ij,ij->i", W, BW) / s4    # u_j^T Sigma^{-1} u_j
            b = uy / s2 - (BW @ g[:r]) / s4                        # u_j^T Sigma^{-1} y
        else:
            W = np.zeros((len(S), 0))
            a, b = unorm2 / s2, uy / s2

        # exact one-step change of the VFE bound for all candidates; take the best
        onepa = np.maximum(1.0 + a, eps)
        delta = -0.5 * (np.log(onepa) - (b * b) / onepa - unorm2 / s2)
        j = int(np.argmax(delta))
        if stop_if_nonpositive_gain and float(delta[j]) <= 0.0:
            break
        p, u = int(S[j]), U[j]

        # update of B (Lemma 5.3) with c = L^T u / sigma2 = w_j / sigma2
        xi = 1.0 + float(unorm2[j]) / s2
        if r:
            c = W[j] / s2
            Bc = B @ c
            gamma = 1.0 / max(xi - float(c @ Bc), eps)
            _rank1_update_inplace(B_buf, r, gamma, Bc)
            B_buf[:r, r] = -gamma * Bc
            B_buf[r, :r] = -gamma * Bc
            B_buf[r, r] = gamma
        else:
            B_buf[0, 0] = 1.0 / max(xi, eps)

        # append the pivot: row of L^T, entry of g, residual diagonal
        Lt[r] = u
        g[r] = uy[j]
        d -= u * u
        np.maximum(d, 0.0, out=d)
        d[p] = 0.0
        pivots.append(p)
        if kernel_columns is not None:
            kernel_columns.append(int(evaluated.sum()))

    return pivots