"""Start the runs behind Figure 1 (Section 5.1, one-step gradient descent). Needs the target files.

  python run_figure1.py [--workers W] [--cores LIST] [--only REGEX] [--dry]          (options: see scheduler.py)

  * 1080 runs of worker_onestep.py: m in {50, 100, 200}, mu in {0.3, 0.5, 1.0}, n in {400, 800, ..., 12800}, 20 runs
    each (trial = 0, ..., 19). One run covers all sample sizes N = 400, ..., N_MAX[m].
  * 360 runs of worker_onestep_ext.py, which continue the runs with m = 200 from N = 102400 to N = 204800.

Results: results/onestep/ and results/onestep_ext/, one file per run. On the workstation of the paper: about 880 and
790 core-hours; 3 minutes to 3 hours per run, up to 7 hours per continuation.
"""
import sys

import config as cf
import scheduler


def jobs():
    out = []
    for m in cf.MS:
        for mu in cf.MUS_ONESTEP:
            for n in cf.NS_HIDDEN:
                for trial in range(cf.TRIALS_ONESTEP):
                    out.append(scheduler.onestep_job(m, mu, n, trial))
                    if cf.N_MAX[m] < cf.N_SHOWN:
                        out.append(scheduler.onestep_ext_job(m, mu, n, trial, cf.N_SHOWN))
    return out


if __name__ == "__main__":
    sys.exit(0 if scheduler.run("figure1", jobs()) else 1)
