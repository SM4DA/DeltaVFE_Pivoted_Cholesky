from core import run_full_experiment
from hyperparameters import load_hypers

# False: methods (and Delta-VFE batch factors s) whose result files already exist with all runs are skipped,
# so the script only computes what is missing. True: recompute everything from scratch.
OVERWRITE = False


def main():
    s_values = [1, 2, 4, 8, 16, 32, 128, 512]
    ell, sigma2 = load_hypers()
    run_full_experiment(dataset="Abalone", ell=ell, sigma2=sigma2,m=2048, s_values=s_values, overwrite=OVERWRITE)


if __name__ == "__main__":
    main()