"""Merge the result files of the single runs into the two files from which the figures are drawn.

  python merge.py

results/onestep_results.json (Section 5.1): key "m|mu|n|N" -> {"Lc", "L", "time", "trial"}, each a list with one
    entry per run: the loss of the paper, the uncentred error (not used in the paper), the seconds and the number of
    the run. Only N <= config.N_SHOWN is merged; the continued runs (m = 200) supply their added sample sizes.
results/cngd_results.json (Section 5.2): key "L|mu|k|N" -> {"hist", "time", "trial"}, one entry per run: the records
    of the steps t = 0, ..., 3k (see worker_cngd.py; the loss is the field "Lc"), the seconds and the number of the run.
"""
import glob
import json
import os

import config as cf


def load(path):
    with open(path) as f:
        return json.load(f)


def merge_cngd():
    out = {}
    for f in sorted(glob.glob(os.path.join(cf.RDIR, "cngd", "*.json"))):
        d = load(f)
        cell = out.setdefault(f"{d['L']}|{d['mu']}|{d['k']}|{d['N']}", {"hist": [], "time": [], "trial": []})
        cell["hist"].append(d["hist"])
        cell["time"].append(d["time"])
        cell["trial"].append(d["trial"])
    path = os.path.join(cf.RDIR, "cngd_results.json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"cngd: {sum(len(c['hist']) for c in out.values())} runs in {len(out)} cells -> {path}")
    return out


def merge_onestep():
    out = {}
    files = sorted(glob.glob(os.path.join(cf.RDIR, "onestep", "*.json")))
    ext = {os.path.basename(f): f for f in glob.glob(os.path.join(cf.RDIR, "onestep_ext", "*.json"))}
    # Runs that stop below N_SHOWN need their continuation; it is merged only when all of them have it.
    wanted = [os.path.basename(f) for f in files if load(f)["N_list"][-1] < cf.N_SHOWN]
    use_ext = bool(wanted) and all(name in ext for name in wanted)
    if wanted and not use_ext:
        print(f"onestep: {sum(name in ext for name in wanted)} of the {len(wanted)} runs that stop below "
              f"N = {cf.N_SHOWN} have been continued -> the continuations are not merged")
    added = 0
    for f in files:
        d = load(f)
        rows = [(N, r, d["time"]["total"]) for N, r in d["results"].items()]
        name = os.path.basename(f)
        if use_ext and name in ext:
            e = load(ext[name])
            if not e["check"]["identical"] or (e["m"], e["mu"], e["n"], e["trial"], e["seed"]) != (
                    d["m"], d["mu"], d["n"], d["trial"], d["seed"]):
                raise SystemExit(f"{name}: the continuation does not reproduce the stored run")
            for N, r in e["results"].items():
                if N in d["results"]:
                    if r != d["results"][N]:
                        raise SystemExit(f"{name}: value at N = {N} differs from the stored one")
                else:
                    rows.append((N, r, e["time"]["total"]))
                    added += 1
        for N, r, total in rows:
            if int(N) > cf.N_SHOWN:
                continue
            cell = out.setdefault(f"{d['m']}|{d['mu']}|{d['n']}|{N}", {"L": [], "Lc": [], "time": [], "trial": []})
            cell["L"].append(r["L"])
            cell["Lc"].append(r["Lc"])
            cell["time"].append(total)
            cell["trial"].append(d["trial"])
    path = os.path.join(cf.RDIR, "onestep_results.json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"onestep: {len(out)} cells -> {path}" + (f" ({added} values from the continued runs)" if use_ext else ""))
    return out


if __name__ == "__main__":
    merge_cngd()
    merge_onestep()
