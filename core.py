"""
This file is used to recreate the results represented in the paper "Variational Free Energy Pivot Selection for
Pivoted Cholesky". The core functions are included here and are reused across methods and datasets.
"""

import numpy as np
import os
import pandas as pd
import time

from tqdm.auto import trange
from sklearn.preprocessing import StandardScaler

from helpers import compute_B, make_size_array, summarize, dataset_config
from metrics import rmse_mae, vfe_bound, gpr_predict_mean, gp_neg_log_marginal_likelihood
from delta_vfe import woodbury_apply_matrix, delta_vfe_pivots_batched
from delta_vfe_fast import delta_vfe_pivots_fast
from greedy_cholesky import greedy_pivots
from rpcholesky import rpcholesky_pivots
from uniform_cholesky import uniform_pivots

def evaluate_at_ranks(K_full: np.ndarray, Kmm_full: np.ndarray, Knm_full: np.ndarray, Ktm_full: np.ndarray,
                      sigma2:float, y_train: np.ndarray, y_test: np.ndarray, ranks, jitter: float=1e-8):
    """
    Evaluate metrics at a sequence of ranks for a pixed pivot set of size m. For each rank r <= m, the rank-r Nystrom
    approximation is rebuilt from scratch via a Cholesky factorization of K_ZZ[:r, :r] and a Woodbury solve.
    All quantities are recomputed at each rank to ensure comparability of the pivot sequence.

    :param K_full (np.ndarray): full nxn kernel matrix. Used for the trace term and the VFE bound.
    :param Kmm_full (np.ndarray): mxm inducing-inducing kernel matrix for the full pivot set.
    :param Knm_full (np.ndarray): nxm train-inducing cross-kernel matrix.
    :param Ktm_full (np.ndarray): n_testxm test-inducing cross-kernel matrix
    :param sigma2 (float): squared noise variance
    :param y_train (np.ndarray): output data vector from the training dataset (standardized).
    :param y_test (np.ndarray): output data vector from the test dataset (standardized).
    :param ranks: list of ranks for evaluation (iterable). Ranks outside [1, m] are discarded.
    :param jitter: small additive factor used for numerical stability.
    :return: Dictionary mapping each rank  r to a tuple (rmse, mae, elbo, trace_err, nlpd, msll), where nlpd is the mean
             negative log predictive density of the test outputs under the VFE predictive distribution and msll the mean
             standardized log loss (nlpd minus that of the trivial model N(mean(y_train), var(y_train)) = N(0, 1) for
             standardized y). Both are computed in standardized units and assume a unit-amplitude kernel, k(x, x) = 1,
             as for the Gaussian and Laplacian kernels used here.
    """

    y_train = np.asarray(y_train, dtype=np.float64).reshape(-1)
    y_test = np.asarray(y_test, dtype=np.float64).reshape(-1)

    m = Kmm_full.shape[0]
    ranks = np.array(sorted(set(int(r) for r in ranks if 1 <= int(r) <= m)), dtype=int)
    out = {}
    trK = float(np.trace(K_full))

    for r in ranks:
        Kmm = Kmm_full[:r, :r].copy()
        Knm = Knm_full[:, :r]
        Ktm = Ktm_full[:, :r]

        Kmm[np.diag_indices_from(Kmm)] += jitter
        W = np.linalg.cholesky(Kmm)

        V_train = np.linalg.solve(W, Knm.T)
        L = V_train.T

        B = compute_B(L, sigma2)
        elbo_r = vfe_bound(K_full, L, B, sigma2, y_train)

        alpha_vec = woodbury_apply_matrix(L, B, sigma2, y_train)

        V_test = np.linalg.solve(W, Ktm.T)
        Phi_test = V_test.T

        beta = V_train @ alpha_vec
        mu = Phi_test @ beta

        rmse_r, mae_r = rmse_mae(mu, y_test)
        trLL = float(np.sum(L*L))
        trace_err_r = trK - trLL

        # VFE predictive variance: k(x*,x*) - q(x*,x*) + phi*^T B phi*, with q(x*,x*) = ||phi*||^2, plus noise
        var_f = 1.0 - np.einsum("ij,ij->i", Phi_test, Phi_test) + np.einsum("ij,ij->i", Phi_test @ B, Phi_test)
        var_y = np.maximum(var_f, 0.0) + sigma2
        res = y_test - np.asarray(mu).reshape(-1)          # mu is (n_test, 1): woodbury_apply_matrix returns a column
        nlpd_i = 0.5 * np.log(2.0 * np.pi * var_y) + res ** 2 / (2.0 * var_y)
        trivial_i = 0.5 * np.log(2.0 * np.pi) + y_test ** 2 / 2.0
        out[int(r)] = (float(rmse_r), float(mae_r), float(elbo_r), float(trace_err_r), float(np.mean(nlpd_i)),
                       float(np.mean(nlpd_i - trivial_i)))

    return out

def deltavfe_with_columns(K: np.ndarray, y: np.ndarray, m: int, sigma2: float, s: int, seed: int):
    """Delta-VFE pivots (with the nonpositive-gain stopping rule) and the distinct kernel columns after each pivot."""
    cols = []
    piv = delta_vfe_pivots_fast(K, y, m, sigma2, s=s, seed=seed, stop_if_nonpositive_gain=True, kernel_columns=cols)
    return piv, cols


def run_method(method_name: str, pivot_fn, K_full: np.ndarray, X_train: np.ndarray, X_test: np.ndarray,
               kernel_precompute_fn, ell: float, sigma2: float, y_train_std: np.ndarray, y_test_std: np.ndarray,
               ranks, m: int, block_size: int=256, seeds=None):
    """
    Run one pivot-selection method across multiple seed and log quality metrics at every rank.
    For each seed, the pivot function is called to obtain a pivot list of length up to m. The inducing-kernel blocks
    are then precomputed for those pivots. Metrics are evaluated at all requested ranks via evaluate_at_ranks.

    All randomized methods should receive the same seed array so that results across different methods and different
    values of s are directly comparable run-by-run.

    :param method_name (str): label written to the "Method" column of the ouput DataFrame.
    :param pivot_fn: Callable with signature pivot_fn(seed: int) -> list[int], returning up to m pivot indices, or a tuple
                    (pivots, kernel_columns) with the number of distinct kernel columns evaluated after each pivot.
                    Deterministic methods may ignore the seed.
    :param K_full (np.ndarray): full nxn kernel matrix.
    :param X_train (np.ndarray): training dataset.
    :param X_test (np.ndarray): training dataset.
    :param kernel_precompute_fn: Callable with signature (X_train, X_test, piv, ell, block_size) -> (Kmm, Knm, Ktm).
            It builds three inducing-kernel blocks for the given pivot list. Must match the kernel used to build K_full.
    :param ell (float): kernel width parameter.
    :param sigma2 (float): squared noise variance.
    :param y_train_std (np.ndarray): output data vector from the training dataset (standardized).
    :param y_test_std (np.ndarray): output data vector from the test dataset (standardized)
    :param ranks: iterable of integer ranks (to be evaluated at)
    :param m (int): max. target rank
    :param block_size (int): block-size for batched kernel matrix evaluation.
    :param seeds: iterable of integer seeds.
    :return: DataFrame with one row per (run, rank) and columns: Method, RunID, Seed, Rank, Kernelwidth, Noise2,
            RMSE, MAE, ELBO, TraceErr, NLPD, MSLL, KernelColumns, SelectionTimeSec (pivot selection only),
            RunWallTimeSec (selection and evaluation), m_eff
    """

    rows = []
    if seeds is None:
        seeds = np.random.default_rng(0).integers(0, 2 ** 31 - 1, size=15, dtype=np.int64)
    else:
        seeds = np.asarray(seeds, dtype=np.int64)

    runs = len(seeds)
    for run_id in trange(runs, desc=f"Runs ({method_name})", position=0):
        seed = int(seeds[run_id])

        t0 = time.time()
        piv = pivot_fn(seed)
        # a pivot function may also return the number of distinct kernel columns evaluated after each pivot (Delta-VFE).
        # otherwise one column per pivot (Greedy, RPCholesky, Uniform)
        piv, kernel_columns = piv if isinstance(piv, tuple) else (piv, None)
        t_sel = time.time()                       # end of the pivot selection
        if len(piv) < m:
            m_eff = len(piv)
            use_ranks = ranks[ranks <= m_eff]
        else:
            piv = piv[:m]
            m_eff = m
            use_ranks = ranks

        if m_eff == 0:
            print(f"WARNING: pivot_fn returned empty list for seed {seed}, skipping run")
            continue
            
        Kmm_full, Knm_full, Ktm_full = kernel_precompute_fn(X_train, X_test, piv, ell, block_size=block_size)

        stats = evaluate_at_ranks(K_full, Kmm_full, Knm_full, Ktm_full, sigma2, y_train_std, y_test_std,
                                  ranks=use_ranks, jitter=1e-8)
        t1 = time.time()

        for r in use_ranks:
            rmse_r, mae_r, elbo_r, trace_err_r, nlpd_r, msll_r = stats[int(r)]
            rows.append({
                "Method": method_name,
                "RunID": run_id,
                "Seed": seed,
                "Rank": r,
                "Kernelwidth": ell,
                "Noise2": sigma2,
                "RMSE": rmse_r,
                "MAE": mae_r,
                "ELBO": elbo_r,
                "TraceErr": trace_err_r,
                "NLPD": nlpd_r,
                "MSLL": msll_r,
                "KernelColumns": int(kernel_columns[int(r) - 1]) if kernel_columns is not None else int(r),
                "SelectionTimeSec": float(t_sel - t0),
                "RunWallTimeSec": float(t1-t0),
                "m_eff": m_eff
            })

    return pd.DataFrame(rows)

def _baseline_cache_path(out_dir: str, fold_label: str, ell: float, sigma2: float):
    """
    Return the path for the full-GP baseline CSV.

    :param out_dir (str): output directory for this dataset.
    :param fold_label (str): label inserted into file names ("" for all datasets).
    :param ell (float): kernel width parameter.
    :param sigma2 (float): squared noise variance.
    :return: Path string.
    """
    return f"{out_dir}/Full/baseline{fold_label}_kernelwidth={ell}_noise2={sigma2}.csv"

def _compute_or_load_baseline(K: np.ndarray, X_train: np.ndarray, X_test: np.ndarray, y_train_raw: np.ndarray,
                              y_test_raw: np.ndarray, y_train_std: np.ndarray, y_test_std: np.ndarray, scalery,
                              kernel_fn, ell: float, sigma2: float, out_dir: str, fold_label, block_size: int,
                              force_recompute:bool):
    """
    Compute the full-GP baseline metrics or load them from a CSV if available.

    :param K (np.ndarray): full nxn kernel matrix.
    :param X_train (np.ndarray): nxd training feature matrix.
    :param X_test (np.ndarray): n_testxd test feature matrix.
    :param y_train_raw (np.ndarray): unstandardized training output vector.
    :param y_test_raw (np.ndarray): unstandardized test output vector.
    :param y_train_std (np.ndarray): standardized training output vector.
    :param y_test_std (np.ndarray): standardized test output vector.
    :param scalery: fitted StandardScaler for y, used to invert prediction to the original scale.
    :param kernel_fn: callable (X1, X2, ell, block_size) -> kernel matrix
    :param ell (float): kernel width parameter.
    :param sigma2 (float): squared noise variance.
    :param out_dir (str): output directory for this dataset.
    :param fold_label (str): label inserted into file names ("" for all datasets).
    :param block_size (int): block-size for batched kernel matrix evaluation.
    :param force_recompute (bool): if true: recompute even when a CSV already exists.
    :return: Dictionary with keys: Kernelwidth, Noise2, TrK, n_train, RMSE_std, MAE_std, SMSE, RMSE_orig, MAE_orig, Logml.
    """
    cache_path = _baseline_cache_path(out_dir, fold_label, ell, sigma2)

    if not force_recompute and os.path.exists(cache_path):
        row = pd.read_csv(cache_path).iloc[0].to_dict()
        print(f"Baseline loaded from cache: {cache_path}")
        return row

    print("Computing full-GP baseline....")
    K_s_full = kernel_fn(X_test, X_train, ell, block_size=block_size)
    mu_std = gpr_predict_mean(K, K_s_full, y_train_std, sigma2)
    rmse_std, mae_std = rmse_mae(mu_std, y_test_std)

    mu_orig = scalery.inverse_transform(mu_std.reshape(-1, 1)).reshape(-1)
    rmse_orig, mae_orig = rmse_mae(mu_orig, y_test_raw)

    logml = -gp_neg_log_marginal_likelihood(K, y_train_std, sigma2)
    trK = float(np.trace(K))

    row = {
        "Kernelwidth": float(ell),
        "Noise2": float(sigma2),
        "TrK": trK,
        "n_train": int(X_train.shape[0]),
        "RMSE_std": float(rmse_std), "MAE_std": float(mae_std), "SMSE": float(rmse_std ** 2 / np.var(y_test_std)),
        "RMSE_orig": float(rmse_orig), "MAE_orig": float(mae_orig),
        "Logml": float(logml),
    }

    os.makedirs(f"{out_dir}/Full", exist_ok=True)
    pd.DataFrame([row]).to_csv(cache_path, index=False)
    print(f"Wrote Baseline: {cache_path}")

    return row


def add_derived_metrics(df: pd.DataFrame, trK: float, n_train: int, y_test_std: np.ndarray, y_scale: float,
                        logml_full=None):
    """
    Add derived error measures to a results table of run_method.

    Columns added:
        SMSE            standardized mean squared error, RMSE^2 / var(y_test) (standard measure for KIN40K)
        RMSE_orig       RMSE in the original units of y (e.g. eV for QM9)
        MAE_orig        MAE in the original units of y
        TraceErrRel     relative trace error tr(K - L L^T) / tr(K)
        VFEGap          absolute VFE gap log p(y) - ELBO in nats (= KL(q || p), >= 0 up to rounding)
        VFEGapPerPoint  VFEGap / n_train, nats per training point
        VFEGapRel       relative VFE gap |ELBO - log p(y)| / |log p(y)| (as in the plotting scripts)
    The VFE gap columns need the full-GP log marginal likelihood (baseline); they are NaN if it is not available.

    :param df (pd.DataFrame): output of run_method.
    :param trK (float): trace of the full kernel matrix.
    :param n_train (int): number of training points.
    :param y_test_std (np.ndarray): standardized test outputs.
    :param y_scale (float): standard deviation used to standardize y (scalery.scale_[0]).
    :param logml_full: log marginal likelihood of the full GP on the standardized training outputs, or None.
    :return: the DataFrame with the added columns.
    """
    df = df.copy()
    df["SMSE"] = df["RMSE"] ** 2 / float(np.var(y_test_std))
    df["RMSE_orig"] = df["RMSE"] * y_scale
    df["MAE_orig"] = df["MAE"] * y_scale
    df["TraceErrRel"] = df["TraceErr"] / trK
    logml = np.nan if logml_full is None else float(logml_full)
    df["VFEGap"] = logml - df["ELBO"]
    df["VFEGapPerPoint"] = df["VFEGap"] / n_train
    df["VFEGapRel"] = (df["ELBO"] - logml).abs() / abs(logml)
    return df


def run_full_experiment(*, dataset: str, ell: float, sigma2: float, m: int= 2048, s_values,
                        runs: int = 15, master_seed: int = 42, block_size: int = 256, run_greedy: bool = True,
                        run_rpcholesky: bool =True, run_deltavfe: bool = True, run_uniform: bool = True,
                        skip_baseline: bool = False,
                        force_recompute_baseline: bool = False, overwrite: bool = False):
    """
    Run the complete experimental pipeline for one dataset.
    All randomized methods share a common per-run seed sequence. The seed sequence is saved alongside the results
    Output CSV naming convention (from _csv_path):
        {out_dir}/{Method}/{base}{fold_label}_kernelwidth={ell}_noise2={sigma2}_m={m}[_s={s}].csv

    The combined DeltaVFE file containing all s values is written as:
        {out_dir}/DeltaVFE/deltavfe_ALLS{fold_label}_kernelwidth={ell}_noise2={sigma2}_m={m}.csv


    :param dataset (str): dataset identifier: "Abalone", "QM7", "KIN40K" or "QM9".
    :param ell (float): kernel width parameter.
    :param sigma2 (float): squared noise variance.
    :param m (int): maximum target rank.
    :param s_values: iterable of batch sizes s for DeltaVFE. Each value produces its own CSV.
    :param runs (int): number of independent runs for randomized methods.
    :param master_seed (int) seed used to generate the shared per-run seed sequence.:
    :param block_size (int): block-size for batched kernel matrix evaluation.
    :param run_greedy (bool): whether to run or not-run greedy pivoted Cholesky.
    :param run_rpcholesky (bool): whether to run or not-run RPCholesky.
    :param run_deltavfe (bool): whether to run or not-run DeltaVFE pivoted Cholesky.
    :param run_uniform (bool): whether to run or not-run uniform Nystrom sampling (pivots uniformly at random without
                               replacement, same seeds as the other randomized methods).
    :param skip_baseline (bool): whether to include the full GP-baseline or not.
    :param force_recompute_baseline (bool): if True, recompute the full GP-baseline even if a CSV exists.
    :param overwrite (bool): if False (default), a method (and each s of DeltaVFE) whose result file already exists with
                             all runs is skipped, and the kernel matrix is not even built when nothing is left to do;
                             files with fewer runs are recomputed. If True, everything is recomputed.
    :return: Dictionary with keys baseline, seeds
    """

    # Load data and dataset-specific config
    X_train, X_test, y_train_raw, y_test_raw, kernel_fn, kernel_precompute_fn, fold_label, out_dir = dataset_config(dataset, block_size=block_size)

    print(f"\n{'=' * 42}")
    print(f"Experiment: {dataset}{fold_label}")
    print(f"  ell={ell}, sigma2={sigma2}, m={m}, runs={runs}")
    print(f"{'=' * 42}")

    # Create output subdirs
    for sub in ("Full", "Greedy", "RPCholesky", "Uniform", "DeltaVFE"):
        os.makedirs(f"{out_dir}/{sub}", exist_ok=True)

    def _csv_path(subdir, base, s=None):
        s_part = f"_s={s}" if s is not None else ""
        return (
            f"{out_dir}/{subdir}/"
            f"{base}{fold_label}_kernelwidth={ell}_noise2={sigma2}_m={m}{s_part}.csv"
        )

    def _done(path):
        """True if path holds a complete result file (all runs); then the method is not run again."""
        if overwrite or not os.path.exists(path):
            return False
        try:
            n_runs = pd.read_csv(path, usecols=["RunID"])["RunID"].nunique()
        except (ValueError, pd.errors.EmptyDataError):
            n_runs = 0
        if n_runs < runs:
            print(f"Incomplete ({n_runs} of {runs} runs), recomputing: {path}")
            return False
        print(f"Exists, skipped: {path}")
        return True

    # Methods still to run (all of them if overwrite=True)
    jobs = []
    if run_greedy and not _done(_csv_path("Greedy", "greedy")):
        jobs.append(("Greedy", None))
    if run_rpcholesky and not _done(_csv_path("RPCholesky", "rpcholesky")):
        jobs.append(("RPCholesky", None))
    if run_uniform and not _done(_csv_path("Uniform", "uniform")):
        jobs.append(("Uniform", None))
    if run_deltavfe:
        jobs += [("DeltaVFE", s) for s in s_values if not _done(_csv_path("DeltaVFE", "deltavfe", s=s))]

    shared_seeds = np.random.default_rng(master_seed).integers(0, 2 ** 31 - 1, size=runs, dtype=np.int64)
    baseline_path = _baseline_cache_path(out_dir, fold_label, ell, sigma2)
    if not jobs and (skip_baseline or (os.path.exists(baseline_path) and not force_recompute_baseline)):
        print(f"All result files of {dataset} exist; nothing to compute (overwrite=True to recompute).")
        baseline = None if skip_baseline else pd.read_csv(baseline_path).iloc[0].to_dict()
        return {"baseline": baseline, "seeds": shared_seeds}

    # Standardise y
    scalery = StandardScaler()
    y_train_std = scalery.fit_transform(y_train_raw.reshape(-1, 1)).reshape(-1)
    y_test_std = scalery.transform(y_test_raw.reshape(-1, 1)).reshape(-1)

    # Build full K
    print("Building full K (train-train) ...")
    K = kernel_fn(X_train, X_train, ell, block_size=block_size)

    # Baseline
    baseline = None
    if not skip_baseline:
        baseline = _compute_or_load_baseline(K, X_train, X_test, y_train_raw, y_test_raw, y_train_std, y_test_std,
                                             scalery, kernel_fn, ell, sigma2, out_dir, fold_label, block_size,
                                             force_recompute_baseline)
        print(f"RMSE_std={baseline["RMSE_std"]:.6f}, MAE_std={baseline["MAE_std"]:.6f}, logml={baseline["Logml"]:.6f}")

    # Create rank grid
    ranks = make_size_array(m)

    # Derived error measures (SMSE, original units, relative trace error, absolute / per-point / relative VFE gap)
    derived = lambda df: add_derived_metrics(df, trK=float(np.trace(K)), n_train=X_train.shape[0], y_test_std=y_test_std,
                                             y_scale=float(scalery.scale_[0]),
                                             logml_full=None if baseline is None else baseline["Logml"])

    # Shared seed list
    seed_path = f"{out_dir}/Full/seeds{fold_label}_master={master_seed}.csv"
    pd.DataFrame({"RunID": np.arange(runs), "Seed": shared_seeds}).to_csv(seed_path, index=False)
    print(f"Wrote seeds: {seed_path}")

    common_kwargs = dict(K_full=K, X_train=X_train, X_test=X_test, kernel_precompute_fn=kernel_precompute_fn, ell=ell,
                         sigma2=sigma2, y_train_std=y_train_std, y_test_std=y_test_std, ranks=ranks, m=m,
                         block_size=block_size, seeds=shared_seeds)

    # RUN METHODS (only those without a complete result file)
    n_train = X_train.shape[0]
    pivot_fns = {"Greedy": lambda seed: greedy_pivots(K, m),
                 "RPCholesky": lambda seed: rpcholesky_pivots(K, m, seed=seed),
                 "Uniform": lambda seed: uniform_pivots(n_train, m, seed=seed)}
    for method, s in jobs:
        if method == "DeltaVFE":
            print(f"\n--- DeltaVFE s={s} ---")
            df = derived(run_method(method_name=f"DeltaVFE_s={s}",
                                    pivot_fn=lambda seed, s=s: deltavfe_with_columns(K, y_train_std, m, sigma2, s, seed),
                                    **common_kwargs))
            path = _csv_path("DeltaVFE", "deltavfe", s=s)
            rm, ma, el, te = summarize(df, m)
            print(f"  s={s} at rank m={m}: RMSE={rm:.4f}  MAE={ma:.4f}  ELBO={el:.4f}  TraceErr={te:.4f}")
        else:
            df = derived(run_method(method_name=method, pivot_fn=pivot_fns[method], **common_kwargs))
            path = _csv_path(method, method.lower())
        df.to_csv(path, index=False)
        print(f"Wrote: {path}")

    # Combined DeltaVFE file of all s (new and existing per-s files)
    if run_deltavfe and any(method == "DeltaVFE" for method, _ in jobs):
        parts = [pd.read_csv(p) for p in (_csv_path("DeltaVFE", "deltavfe", s=s) for s in s_values) if os.path.exists(p)]
        if parts:
            path = f"{out_dir}/DeltaVFE/deltavfe_ALLS{fold_label}_kernelwidth={ell}_noise2={sigma2}_m={m}.csv"
            pd.concat(parts, ignore_index=True).to_csv(path, index=False)
            print(f"Wrote combined: {path}")

    return {"baseline": baseline, "seeds": shared_seeds}