# $\Delta$-VFE Pivoted Cholesky 
This is the accompanying repository for the paper "Variational Free Energy Pivot Selection for Pivoted Cholesky" by [Louise Schaub](https://louiseschaub.de) and [Peter Zaspel](https://peter-zaspel.de).
You can find the preprint [here](). 

## Necessary Libraries 
For the computations found in the paper, we have used `Python 3.13.11`. In order to execute the code included in this repository, you will need to install:
- `NumPy (2.3.5)`
- `SciPy (1.17.0)`
- `Pandas (3.0.0)`
- `scikit-learn (1.8.0)`
- `tqdm (4.67.1)` 
- `ucimlrepo (0.07)` 

For plotting you will need in addition
- `matplotlib (3.10.8)`
- `seaborn (0.13.2)`

The specific version that were used to generate the results are given in brackets.
 
## Structure of the repository
This repository includes the code to: 
- Reproduce the results and 
- figures that can be found in the paper. 
- Compute approximate Cholesky factors using classical and uniformly pivoted Cholesky, RPCholesky and $\Delta$-VFE pivoted Cholesky with parameter $s$. Where the first three are used for comparison.
- The corresponding generated data can be found in `Data/`. 

### Included Functions
We list the included functions alphabetically and give a short overview of their usage.
- `add_kernel_columns.py`: Adds the number of evaluated kernel columns to already generated data.
- `core.py`: Core functions to produce the results given in the paper. 
- `data_handling.py`: Loads and prepares the datasets (Abalone, QM7).
- `delta_vfe.py`: Realization of the $\Delta$-VFE Pivoted Cholesky algorithm as found in our paper (batched version). Naive implementation.
- `delta_vfe_fast.py`: Faster realization of the previous method by reusing elements.
- `exhaustive_vfe.py`: Realization for the full, greedy $\Delta$-VFE by settint $s=n$. Same effect as if setting $s=n$ manually on the other methods.
- `full_gpr.py`: Creates the baseline reference, i.e. runs GPR on the full (training) dataset using the original kernel matrix.
- `greedy_cholesky.py`: Realization of classical pivoted Cholesky.
- `helpers.py`: Several helper functions. 
- `hyperparameters.py`: Computation and handling of hyperparameters. 
- `kernels.py`: Used to construct kernel matrices, i.e. Gaussian and Laplacian kernel matrices. 
- `main.py`: Runs the experiments on the available dataset.
- `metrics.py`: Includes the metrics of interest, i.e. predicitve errors (RMSE, MAE), VFE evaluation, predictive mean.
- `motivating_example.py`: Creates the artificial example and generates the corresponding plot shown in the paper.
- `rpcholesky.py`: Realization of randomly pivoted Cholesky.
- `run_abalone.py`: Runs the experiment on the Abalone dataset.
- `run_kin40k.py`: Runs the experiment on the KIN40K dataset.
- `run_qm7.py`: Runs the experiment on the QM7 dataset.
- `uniform_cholesky.py`: Realization of uniform pivot selection for pivoted Cholesky. This corresponds to the classical Nyström approximation with random subset selection.
In order to reproduce the plots found in the paper, we have included the following files:
- `plot_by_metric.py`: Plots the results for the regression datasets. This will generate plots for the comparison of the approximation error, the VFE gap, the test error against the rank. Additionally, it produces the plot, where we plot the VFE gap against the number of evaluated kernel entries.
- `plot_results.py`: Plots the results for the datasets individually. Each plot then shows trace norm error, VFE gap, prediction error and evaluated kernel columns per dataset.
- `plot_s_comparison`: Generates the plot that compares RPCholesky to different batch size choices $s$ for $\Delta$-VFE pivoted Cholesky on QM7. 
- `plot_utils.py`: utility functions used for plotting. This is shared across all plotting routines.
### Data
You can recreate the data from our experiments by using the `run_*.py` files for the regression datasets or `adversarial_scaled.py`. If you want to compute everything from scratch make sure to set `OVERWRITE = True` at the beginning of each of these scripts. Otherwise the plotting routines will use the data that has been provided with this repository.

### Hyperparameters & Baseline Reference Values
The hyperparameters used for the respective experiments, can be found in the corresponding folder `Data/Abalone/Full/` and 
`Data/QM7/Full/`. Additionally, these files contain the MAEs and RMSEs (original and standardized) of the original problem, i.e. using the entire (training) dataset, as well as the seeds used for the experiments. 

### The $\Delta$-VFE Pivoted Cholesky Algorithm
... is included in `delta_vfe.py` and is implemented in a batched manner. The file includes all necessary helpers to use the method $\Delta$-VFE pivoted Cholesky can be called as 
```
delta_vfe_pivots_batched(K, y, m, sigma2, s)
```
where `K`: kernel matrix $K$, y: output data vector $\mathbf{y}$, `m`: target-rank $r$, `sigma2`:squared noise variance $\sigma_\varepsilon^2$ and `s`: batch factor $s$.
This routine currently returns only the list of pivotts. If you want the approximate Cholesky factor $L$ such that $K \approx LL^\top$, add `L` to the return-statement.

## Reproducing the Results from the Paper
After having installed all the necessary packages, you can easily reproduce the results found in the paper, by simply using `main.py`. 
This will generate the results for `Abalone` `QM7` and `KIN40K` datasets. If you want to run a specific dataset, then execute the respective `run_*.py` file.
There you can further specify `s_values`, which is a list of batch sizes $s$, that will be used for $\Delta$-VFE pivoted Cholesky.


### Declaration of AI usage 
In preparation of this code AI (Claude Opus 5.5 (high effort)) has been used to optimize and reformat code. This is to ensure accessibility and usability of the repository. All modifications have been checked by the authors and the authors take full responsibilty for.
