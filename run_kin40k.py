from core import run_full_experiment

# False: methods (and Delta-VFE batch factors s) whose result files already exist with all runs are skipped,
# so the script only computes what is missing. True: recompute everything from scratch.
OVERWRITE = False


def main():
    # KIN40K: 20000 train / 20000 test (see data_handling.prepare_kin40k), Gaussian kernel.
    # Hyperparameters: maximum marginal likelihood on 5 random subsets of 2500 training points (standardized y),
    # geometric mean over the subsets.
    ell, sigma2 = 1.58, 0.0065
    s_values = [8, 16, 32]
    run_full_experiment(dataset="KIN40K", ell=ell, sigma2=sigma2, m=2048, s_values=s_values, runs=15, overwrite=OVERWRITE)


if __name__ == "__main__":
    main()