"""Start the runs behind Figure 2 (Section 5.2, coordinate natural gradient descent on the 9 x 9 lattice). Needs the
target files.

  python run_figure2.py [--workers W] [--cores LIST] [--only REGEX] [--dry]          (options: see scheduler.py)

225 runs of worker_cngd.py with L = 9: N in {1000, 2000, 4000}, mu in {0.11, 0.22, 0.33}, k in {4, 6, 8, 10, 12}
(n = k^3, T = 3k), 5 runs each (trial = 0, ..., 4).

Results: results/cngd/, one file per run. On the workstation of the paper: about 1600 core-hours; 4 minutes
(n = 64, N = 1000) to 28 hours (n = 1728, N = 4000) per run.
"""
import sys

import config as cf
import scheduler


def jobs():
    return [scheduler.cngd_job(cf.L_FIG2, mu, k, N, trial)
            for N in cf.NS_FIG2 for mu in cf.MUS_CNGD for k in cf.KS for trial in range(cf.TRIALS_CNGD)]


if __name__ == "__main__":
    sys.exit(0 if scheduler.run("figure2", jobs()) else 1)
