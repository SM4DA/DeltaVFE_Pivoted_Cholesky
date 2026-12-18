"""
Exhaustive Delta-VFE: the greedy VFE selection over all n candidates, i.e. Delta-VFE with s = n. In every step the
exact one-step change of the VFE bound is computed for every training point with positive residual diagonal and the 
best one is taken. Deterministic, so there is one run per dataset.

It is a reference for Delta-VFE: how much is lost by looking only at s sampled candidates per step. It is greedy, not
the optimal rank-r selection, so Delta-VFE can occasionally be better at a single rank.

Implementation. Forming the residual columns of all n candidates explicitly would cost O(n^2 r) per step. Instead the
quantities the gain needs are kept for all candidates and updated after each pivot, with R = K - L L^T the residual
matrix, A = I + L^T L / sigma2 = G G^T (G lower triangular, grown by one row per pivot), W = L^T R and Z = G^{-1} W:
    diag(R^2), R y, Z (r x n), q = G^{-1} L^T y.
For candidate j (unnormalized residual column R e_j, residual diagonal d_j):
    ||u_j||^2        = diag(R^2)_j / d_j
    u_j^T y          = (R y)_j / sqrt(d_j)
    u_j^T S^-1 u_j   = (diag(R^2)_j / sigma2 - ||Z[:, j]||^2 / sigma2^2) / d_j          (S = L L^T + sigma2 I)
    u_j^T S^-1 y     = ((R y)_j / sigma2 - (Z^T q)_j / sigma2^2) / sqrt(d_j)
and the gain is -1/2 [log(1 + a) - b^2 / (1 + a) - ||u||^2 / sigma2] as in Delta-VFE. Each pivot needs one product with
the full kernel matrix (K u) and O(n r) further work: O(n^2) per pivot, O(n^2 m + n m^2) in total, memory K plus two
m x n arrays. All n kernel columns are needed from the first pivot on (KernelColumns = n).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from core import _compute_or_load_baseline, add_derived_metrics, run_method
from helpers import dataset_config, make_size_array
from plot_utils import method_files

DATASETS_TO_RUN = ["Abalone", "QM7", "KIN40K", "QM9"]
M = 2048               # maximum rank, as in the benchmarks
BLOCK_SIZE = 64        # rows per kernel block when building K
OVERWRITE = False      # True: recompute even if the result file exists


def exhaustive_delta_vfe_pivots(K: np.ndarray, y: np.ndarray, m: int, sigma2: float, eps: float = 1e-14,
                                verbose: bool = True) -> list[int]:
    """
    Greedy VFE selection over all candidates (Delta-VFE with s = n), see the module docstring.

    :param K ((n, n)-np.ndarray): full kernel matrix.
    :param y ((n,)-np.ndarray): (standardized) training targets.
    :param m (int): maximum rank.
    :param sigma2 (float): noise variance.
    :param eps (float): candidates need a residual diagonal above eps.
    :param verbose (bool): print progress every 256 pivots.
    :return: list of up to m pivots.
    """
    K = np.asarray(K, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = K.shape[0]
    m = min(int(m), n)
    s2, s4 = sigma2, sigma2 * sigma2

    Lt = np.zeros((m, n))              # Lt[:r] = L^T
    Z = np.zeros((m, n))               # Z[:r] = G^{-1} L^T R
    G = np.zeros((m, m))               # Cholesky factor of A = I + L^T L / sigma2
    q = np.zeros(m)                    # q[:r] = G^{-1} L^T y
    d = np.diag(K).copy()              # residual diagonal
    diag_R2 = np.einsum("ij,ij->j", K, K)    # diag(R^2) = squared column norms of R
    Ry = K @ y
    pivots = []

    for r in range(m):
        eligible = d > eps
        if not eligible.any():
            break
        de = np.where(eligible, d, 1.0)
        zq = Z[:r].T @ q[:r] if r else np.zeros(n)
        znorm2 = np.einsum("ij,ij->j", Z[:r], Z[:r]) if r else np.zeros(n)
        unorm2 = diag_R2 / de
        a = (diag_R2 / s2 - znorm2 / s4) / de
        b = (Ry / s2 - zq / s4) / np.sqrt(de)
        onepa = np.maximum(1.0 + a, eps)
        delta = -0.5 * (np.log(onepa) - b * b / onepa - unorm2 / s2)
        delta[~eligible] = -np.inf
        p = int(np.argmax(delta))

        # new normalized residual column u = R e_p / sqrt(d_p)
        col = K[:, p] - Lt[:r].T @ Lt[:r, p] if r else K[:, p].copy()
        u = col / np.sqrt(d[p])
        uu, uy = float(u @ u), float(u @ y)
        Ltu = Lt[:r] @ u                                    
        Ru = K @ u - Lt[:r].T @ Ltu                         

        # extend the Cholesky factor of A by one row: A_new = [[A, t], [t^T, 1 + uu / sigma2]], t = L^T u / sigma2
        h = np.linalg.solve(np.tril(G[:r, :r]), Ltu / s2) if r else np.zeros(0)
        eta = np.sqrt(max(1.0 + uu / s2 - float(h @ h), eps))
        G[r, :r], G[r, r] = h, eta

        # residual R_new = R - u u^T: update Z (old rows: W - (L^T u) u^T, i.e. Z - sigma2 h u^T; new row from u^T R_new)
        if r:
            Z[:r] -= s2 * np.multiply.outer(h, u)
        w_new = Ru - uu * u                                 # u^T R_new
        Z[r] = (w_new - (h @ Z[:r] if r else 0.0)) / eta
        q[r] = (uy - (float(h @ q[:r]) if r else 0.0)) / eta

        diag_R2 += -2.0 * u * Ru + u * u * uu
        np.maximum(diag_R2, 0.0, out=diag_R2)
        Ry -= u * uy
        Lt[r] = u
        d -= u * u
        np.maximum(d, 0.0, out=d)
        d[p] = 0.0
        pivots.append(p)
        if verbose and (r + 1) % 256 == 0:
            print(f"  exhaustive Delta-VFE: {r + 1} / {m} pivots", flush=True)
    return pivots


def hyperparameters(dataset):
    """Kernel width and noise variance of the benchmark, read from its RPCholesky result file."""
    files = method_files(dataset, "RPCholesky")
    if not files:
        raise FileNotFoundError(f"{dataset}: no RPCholesky results; run the benchmark first.")
    rpc = pd.read_csv(files[0], usecols=["Kernelwidth", "Noise2"], nrows=1)
    return float(rpc["Kernelwidth"].iloc[0]), float(rpc["Noise2"].iloc[0])


def run_exhaustive(dataset: str, m: int = M, block_size: int = BLOCK_SIZE, overwrite: bool = OVERWRITE):
    """
    Exhaustive Delta-VFE for one benchmark, evaluated like the other methods.

    :return: path of the result file.
    """
    ell, sigma2 = hyperparameters(dataset)
    X_train, X_test, y_train_raw, y_test_raw, kernel_fn, kernel_precompute_fn, fold_label, out_dir = \
        dataset_config(dataset, block_size=block_size)
    os.makedirs(f"{out_dir}/Exhaustive", exist_ok=True)
    path = f"{out_dir}/Exhaustive/exhaustive{fold_label}_kernelwidth={ell}_noise2={sigma2}_m={m}.csv"
    if os.path.exists(path) and not overwrite:
        print(f"Exists, skipped: {path}")
        return path

    scalery = StandardScaler()
    y_train_std = scalery.fit_transform(y_train_raw.reshape(-1, 1)).reshape(-1)
    y_test_std = scalery.transform(y_test_raw.reshape(-1, 1)).reshape(-1)
    print(f"{dataset}: building full K (n={X_train.shape[0]}) ...")
    K = kernel_fn(X_train, X_train, ell, block_size=block_size)
    baseline = _compute_or_load_baseline(K, X_train, X_test, y_train_raw, y_test_raw, y_train_std, y_test_std,
                                         scalery, kernel_fn, ell, sigma2, out_dir, fold_label, block_size, False)
    n = X_train.shape[0]

    def pivot_fn(seed):
        piv = exhaustive_delta_vfe_pivots(K, y_train_std, m, sigma2)
        return piv, [n] * len(piv)                          # all n kernel columns are needed from the start

    df = run_method(method_name="Exhaustive", pivot_fn=pivot_fn, K_full=K, X_train=X_train, X_test=X_test,
                    kernel_precompute_fn=kernel_precompute_fn, ell=ell, sigma2=sigma2, y_train_std=y_train_std,
                    y_test_std=y_test_std, ranks=make_size_array(m), m=m, block_size=block_size, seeds=[0])
    df = add_derived_metrics(df, trK=float(np.trace(K)), n_train=n, y_test_std=y_test_std,
                             y_scale=float(scalery.scale_[0]), logml_full=baseline["Logml"])
    df.to_csv(path, index=False)
    print(f"Wrote: {path}  (selection {df['SelectionTimeSec'].iloc[0]:.1f} s)")
    return path


if __name__ == "__main__":
    for name in (sys.argv[1:] or DATASETS_TO_RUN):
        run_exhaustive(name)