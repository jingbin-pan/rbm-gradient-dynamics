# rbm-gradient-dynamics

Code and results of the numerical experiments (Section 5) of the paper

> Yuehaw Khoo and Jingbin Pan, *Understanding Gradient Dynamics of Restricted Boltzmann Machines for Variational Inference*.

A restricted Boltzmann machine (RBM) with zero biases is trained to approximate an Ising model `p_*`, by the two
schemes analysed in the paper:

| Figure | Scheme | Target `p_*` |
|---|---|---|
| 1 (Section 5.1) | one-step gradient descent (Algorithm 1) | Curie–Weiss model with m = 50, 100, 200 spins |
| 2 (Section 5.2) | coordinate natural gradient descent (Algorithm 2) | two-dimensional Ising model on the 9 × 9 lattice with periodic boundary conditions |
| 3 (Section 5.2) | coordinate natural gradient descent (Algorithm 2) | the same model on the 7 × 7, 10 × 10 and 12 × 12 lattices |

The repository contains the code that produced the results and the merged results behind the three figures, so
the figures can be redrawn without repeating the runs.

## Requirements

Python 3 with PyTorch, NumPy and Matplotlib. The results were produced with Python 3.11.5, PyTorch 2.0.0,
NumPy 1.24.4 and Matplotlib 3.7.2, on the CPUs of a 40-core Linux workstation (no GPU is used).

## Redrawing the figures

```
python plot_figure1.py          # figures/figure1.pdf and .png
python plot_figures23.py        # figures/figure2 and figures/figure3, and the average loss at the start and end of every curve
```

Both scripts read the merged results in `results/`.

## Repeating the experiments

```
python tests.py                       # optional: checks of the code, one to two minutes
python targets.py                     # target data, once: about 2.5 hours on 8 threads, 640 MB in targets/
python run_figure1.py --workers 40    # one process per run; see the table below for the cost
python run_figure2.py --workers 40
python run_figure3.py --workers 40
python merge.py                       # combines the files of the single runs into the two files in results/
python plot_figure1.py
python plot_figures23.py
```

`--workers` is the number of runs executed at a time (each run uses one CPU core). The launch scripts skip the runs
whose result file exists, so they can be interrupted and started again. `--dry` lists the runs without starting them,
`--only REGEX` restricts to the runs whose name matches, and `--cores LIST` pins the runs to given CPU cores; see
`scheduler.py`.

| Script | Runs | Cost on the workstation of the paper |
|---|---|---|
| `run_figure1.py` | 1080 runs of Algorithm 1 (3 values of m × 3 of β × 6 of n × 20 runs), each for all sample sizes N; then 360 continuations of the runs with m = 200 to N = 204800 | 880 + 790 core-hours; 3 minutes to 7 hours per run |
| `run_figure2.py` | 225 runs of Algorithm 2 (3 values of N × 3 of β × 5 of n × 5 runs) | 1600 core-hours; 4 minutes to 28 hours per run |
| `run_figure3.py` | 225 runs of Algorithm 2 (3 lattices × 3 values of β × 5 of n × 5 runs) | 2000 core-hours; 6 minutes to 32 hours per run |

## Files

| File | Content |
|---|---|
| `config.py` | all parameters of the experiments |
| `one_step.py` | Section 5.1: the RBM, the gradient estimate and the loss in their plain form; the Curie–Weiss target |
| `cngd_2d.py` | Section 5.2: the lattice target with exact sampling by the transfer matrix; the least squares problem of Algorithm 2 |
| `fastkern.py` | the fast versions of the samplers that the runs use |
| `targets.py` | writes the target files: interaction matrix, evaluation samples and exact constants of every target |
| `worker_onestep.py` | one run of Algorithm 1 for all sample sizes N |
| `worker_onestep_ext.py` | continues a finished run of Algorithm 1 to a larger sample size |
| `worker_cngd.py` | one run of Algorithm 2 |
| `scheduler.py` | the job queue behind the launch scripts |
| `run_figure1.py`, `run_figure2.py`, `run_figure3.py` | the launch scripts: the list of runs behind each figure |
| `merge.py` | merges the result files of the single runs |
| `plot_figure1.py`, `plot_figures23.py` | draw the figures |
| `tests.py` | checks of the fast code against the plain code and against exact values on small systems |
| `results/onestep_results.json` | Figure 1: the loss of every run for every (m, β, n, N) |
| `results/cngd_results.json` | Figures 2 and 3: the record of every step of every run |

## Notation

* The paper writes the interaction matrix of the target as (β/2) A. The code uses `mu` = β/2, in the function
  arguments, in the file names and in the keys of the result files: β = 0.6, 1, 2 is `mu` = 0.3, 0.5, 1.0 in
  Section 5.1, and β = 0.22, 0.44, 0.66 is `mu` = 0.11, 0.22, 0.33 in Section 5.2.
* In Section 5.2 the code uses the side `L` of the lattice (m = L² visible units) and `k`, with n = k³ hidden units
  per block, T = 3k blocks and step size 1/k.
* `lc` is log f_θ(σ) − n log 2 = Σ_j log cosh(σᵀw_j), the logarithm of the unnormalised RBM density up to a constant.
* One sweep of Glauber dynamics is m single-site updates.

## The result files

`results/onestep_results.json` maps the key `"m|mu|n|N"` to the lists `"Lc"`, `"L"`, `"time"` and `"trial"`, with one
entry per run: `"Lc"` is the loss of the paper, Loss(θ⁽¹⁾); `"L"` is a variant of the error without centring, which
the paper does not use; `"time"` is the duration of the run in seconds and `"trial"` its number.

`results/cngd_results.json` maps the key `"L|mu|k|N"` to the lists `"hist"`, `"time"` and `"trial"`, with one entry
per run. `"hist"` holds one record for every step t = 0, …, T; its field `"Lc"` is the loss of the paper,
Loss(θ⁽ᵗ⁾). The other fields are described at the top of `worker_cngd.py`; the paper does not use them, except for
`"pgd"`, which records whether the constraint of the least squares problem was active (it never was).

## Reproducibility

Every run draws its random numbers from a seed that is computed from its parameters (see the worker scripts), and
every target file from a seed of its own. On the workstation and with the software versions given above, repeating
a run gives exactly the stored numbers, and `targets.py` writes exactly the target files that the runs used. This was
checked when the repository was prepared: twelve of the runs (five for Figure 1, seven for Figures 2 and 3) were
repeated and all 21 target files were regenerated, and each was identical to the original. On other hardware or with
other versions, rounding can differ; the Markov chains then take different paths, and the results agree only
statistically.

Three details of how the runs were made are kept in the code because exact reproduction depends on them:

* **Figure 1, nested samples.** A run draws its samples once and uses the first N of them for every sample size N.
  The runs with m = 50, 100, 200 draw 409600, 204800 and 102400 samples (`N_MAX` in `config.py`). The figure shows N
  up to 204800 for every m: the runs with m = 200 are continued to 204800 samples by `worker_onestep_ext.py`, which
  regenerates the run from its seed and checks that it reproduces the stored values, and the values of the runs
  with m = 50 at N = 409600 are not used.
* **Figures 2 and 3, a diagnostic that the paper does not use.** The runs with n ≤ 1000 and N ≥ 2000 also estimated
  the KL divergence between the RBM and the target by annealed importance sampling. The estimate draws from the
  random stream of the run, so these runs are reproduced exactly only with it. The launch scripts switch it on and
  off as it was for each run (`kl_diagnostic` in `config.py`).
* **Figures 2 and 3, number of chains.** A run simulates max(N, 2000) Glauber chains and uses the first N of them as
  the N samples of the algorithm.

## License

MIT, see `LICENSE`.
