"""Start the runs behind Figure 3 (Section 5.2, coordinate natural gradient descent on lattices of three sizes).
Needs the target files.

  python run_figure3.py [--workers W] [--cores LIST] [--only REGEX] [--dry]          (options: see scheduler.py)

225 runs of worker_cngd.py with N = 2000: L in {7, 10, 12} (m = 49, 100, 144), mu in {0.11, 0.22, 0.33},
k in {4, 6, 8, 10, 12} (n = k^3, T = 3k), 5 runs each (trial = 0, ..., 4).

Results: results/cngd/, one file per run. On the workstation of the paper: about 2000 core-hours; 6 minutes
(m = 49, n = 64) to 32 hours (m = 144, n = 1728) per run.
"""
import sys

import config as cf
import scheduler


def jobs():
    return [scheduler.cngd_job(L, mu, k, cf.N_FIG3, trial)
            for L in cf.LS_FIG3 for mu in cf.MUS_CNGD for k in cf.KS for trial in range(cf.TRIALS_CNGD)]


if __name__ == "__main__":
    sys.exit(0 if scheduler.run("figure3", jobs()) else 1)
