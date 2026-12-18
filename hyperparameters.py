import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from kernels import laplacian_kernel
from metrics import gp_neg_log_marginal_likelihood, gpr_predict_mean, rmse_mae


def load_hypers(dataset: str = "Abalone"):
    """
    Loading pre-computed hyperparameters.

    :param dataset (str): "Abalone" or "QM7". For QM7 the hyperparameters belong to the random 80/20 split of
                          data_handling.prepare_qm7; if the file does not exist yet, they are fitted and saved
                          (fit_qm7_hypers).
    :return: hyperparameters kernel width, noise variance (squared)
    """
    assert dataset in ["Abalone", "QM7"], "Dataset must be either Abalone or QM7."
    if dataset == "Abalone":
        df = pd.read_csv("Data/Abalone/Full/full_gaussian_hypers.dat")
    else:
        if not os.path.exists(QM7_HYPERS_FILE):
            fit_qm7_hypers()
        df = pd.read_csv(QM7_HYPERS_FILE)
    ell = float(df["Kernelwidth"].iloc[0])
    sigma2 = float(df["Noise2"].iloc[0])
    return ell, sigma2


QM7_HYPERS_FILE = "Data/QM7_Folds/Full/full_laplacian_hypers.dat"
def fit_qm7_hypers(ell0: float = 4000.0, noise0: float = 2.5e-4, maxiter: int = 100):
    """
    Fit (kernel width, noise variance) of the Laplacian kernel for QM7 by maximizing the exact GP log marginal
    likelihood on the training set of prepare_qm7 (standardized y, as in core.run_full_experiment), and save them to
    QM7_HYPERS_FILE. The l1-distance matrix is computed once, so every evaluation costs one Cholesky factorization.
    The defaults for the starting point are close to the values obtained for the former five QM7 folds.

    :param ell0 (float): initial kernel width.
    :param noise0 (float): initial noise variance.
    :param maxiter (int): maximum number of L-BFGS-B iterations.
    :return: kernel width, noise variance.
    """
    from scipy.spatial.distance import cdist
    from sklearn.preprocessing import StandardScaler
    from data_handling import prepare_qm7

    X_train, _, y_train_raw, _ = prepare_qm7()
    y = StandardScaler().fit_transform(y_train_raw.reshape(-1, 1)).reshape(-1)
    D = cdist(X_train, X_train, metric="cityblock")

    def obj(x):
        ell, noise2 = np.exp(x)
        try:
            return gp_neg_log_marginal_likelihood(np.exp(-D / ell), y, noise2)
        except np.linalg.LinAlgError:
            return 1e50

    print("Fitting QM7 hyperparameters (maximum marginal likelihood on the training set) ...")
    res = minimize(obj, np.log([ell0, noise0]), method="L-BFGS-B", options={"maxiter": int(maxiter)},
                   bounds=[(np.log(1e-3), np.log(1e5)), (np.log(1e-8), np.log(1e2))])
    ell, noise2 = (float(v) for v in np.exp(res.x))
    os.makedirs(os.path.dirname(QM7_HYPERS_FILE), exist_ok=True)
    pd.DataFrame([{"Noise2": noise2, "Kernelwidth": ell, "Logml": -float(res.fun)}]).to_csv(QM7_HYPERS_FILE)
    print(f"QM7 hyperparameters: kernelwidth={ell:.6g}, noise2={noise2:.6g}; wrote {QM7_HYPERS_FILE}")
    return ell, noise2


def optimize_laplacian_gp_hypers_no_variance(X_tr, y_tr, X_val=None, y_val=None, ell0=5.0, noise0=1e-2,
                                             bounds_ell=(1e-3, 1e4), bounds_noise=(1e-8, 1e2), maxiter=80, jitter=1e-8,
                                             objective="nll", kernel_block=256):
    """
    Hyperparameter optimization using L-BFGS-B.
    :param X_tr ((n,n)-ndarray): input data on training dataset.
    :param y_tr ((n,)-ndarray): output data vector on training dataset.
    :param X_val ((n_val, n_val)-ndarray): input data on validation dataset.
    :param y_val ((n_val)-ndarray): output data vector on validation dataset.
    :param ell0: initial value for kernel width
    :param noise0: initial value for noise variance
    :param bounds_ell: lower and upper bounds for kernel width.
    :param bounds_noise: lower and upper bounds for noise variance.
    :param maxiter: maximum number of iterations.
    :param jitter: small additive factor used for numerical stability.
    :param objective (str): specified objective function.
    :param kernel_block: compute block size
    :return: optimized hyperparameters and corresponding objective value.
    """
    x0 = np.array([np.log(ell0), np.log(noise0)], dtype=np.float64)
    bnds = [(np.log(bounds_ell[0]), np.log(bounds_ell[1])), (np.log(bounds_noise[0]), np.log(bounds_noise[1]))]

    def unpack(x):
        return float(np.exp(x[0])), float(np.exp(x[1]))

    def obj(x):
        ell, noise2 = unpack(x)
        try:
            K_tr = laplacian_kernel(X_tr, X_tr, ell, block_size=kernel_block)
        except Exception:
            return 1e50

        if objective == "nll":
            try:
                return gp_neg_log_marginal_likelihood(K_tr, y_tr, noise2, jitter=jitter)
            except np.linalg.LinAlgError:
                return 1e50

        if X_val is None or y_val is None:
            raise ValueError("objective='val_rmse' requires X_val and y_val.")

        try:
            K_val_tr = laplacian_kernel(X_val, X_tr, ell, block_size=kernel_block)
            mu_val = gpr_predict_mean(K_tr, K_val_tr, y_tr, noise2, jitter=jitter)
        except np.linalg.LinAlgError:
            return 1e50

        rmse, _ = rmse_mae(mu_val, y_val)
        return rmse

    res = minimize(obj, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": int(maxiter)})
    ell_opt, noise2_opt = unpack(res.x)
    return ell_opt, noise2_opt, res

