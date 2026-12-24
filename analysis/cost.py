"""Cost of the paper's runs (Table III): seg_eme per wavelength from its logs, Meep per run from the scheduler.

seg_eme, production runs: each log in runs/logs/seg-eme_*.out (slurm/run_bend*.sbatch) names its run family and
prints the wall time of every wavelength on its cores; peak memory comes from Slurm accounting (sacct MaxRSS of the
job), where available. A wavelength's cost is the mean over the family's wavelengths. These runs used SuperLU.

seg_eme, default factorization (MKL PARDISO): one wavelength of each family, rerun by slurm/submit_cost_benchmark.sh
on one node as MPI ranks x threads (runs/logs/cost-bench_*.out); analysis/backend_check.py compares them with the
production runs.

Meep: wall time, cores and peak memory of the reference runs listed in runs/manifest.json, from sacct (per-node peak
times nodes). Each Meep run covers the whole band (a broadband pulse), the EME one wavelength at a time.

The scheduler is BYU's (Slurm, 128-core AMD nodes); outside it, data/cost.json keeps the numbers used in the paper.

    python -m analysis.cost      ->  data/cost.json
"""
import glob
import json
import re
import subprocess
from collections import defaultdict

import numpy as np

from .common import DATA, RUNS

MEEP_RUNS = {   # paper name: (structure, discretization) -- the job ids come from runs/manifest.json
    "meep/bend_R100_res30.npz": ("R = 100 um bend, constant", "30 px/um"),
    "meep/bend_R100_dispersive_res30.npz": ("R = 100 um bend, dispersive", "30 px/um"),
    "meep/turn_R30_res20.npz": ("R = 30 um turn, x-cut", "20 px/um"),
    "meep/turn_R30_res30.npz": ("R = 30 um turn, x-cut", "30 px/um"),
    "meep/turn_R30_res40.npz": ("R = 30 um turn, x-cut", "40 px/um"),
    "meep/turn_R30_dispersive_res30.npz": ("R = 30 um turn, dispersive", "30 px/um"),
    "meep/turn_R30_dispersive_res40.npz": ("R = 30 um turn, dispersive", "40 px/um"),
}


def sacct(job_ids):
    """{job id: dict(cores, nodes, hours, max_rss_gb)} from Slurm accounting; {} without sacct."""
    if not job_ids:
        return {}
    cmd = ["sacct", "-n", "-P", "-j", ",".join(job_ids), "--format=JobID,NCPUS,NNodes,ElapsedRaw,MaxRSS,NTasks"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    jobs = defaultdict(dict)
    for line in out.splitlines():
        jid, ncpus, nodes, elapsed, rss, ntasks = line.split("|")
        base = jid.split(".")[0]          # a job, or one task of an array (<array>_<task>)
        if "." not in jid:
            jobs[base].update(cores=int(ncpus), nodes=int(nodes), hours=int(elapsed) / 3600)
        elif rss:
            gb = float(rss.rstrip("K")) / 1024 ** 2 if rss.endswith("K") else float(rss.rstrip("M")) / 1024
            # MPI steps report the largest per-node (per-task) peak: scale by the step's task count.
            total = gb * (int(ntasks) if ntasks else 1)
            jobs[base]["max_rss_gb"] = max(jobs[base].get("max_rss_gb", 0.0), total)
    return dict(jobs)


def array_core_hours(job_ids):
    """Total allocated core-hours of Slurm jobs or job arrays (every task, including any that timed out)."""
    if not job_ids:
        return None
    cmd = ["sacct", "-n", "-P", "-X", "-j", ",".join(job_ids), "--format=JobID,NCPUS,ElapsedRaw"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return sum(int(n) * int(t) / 3600 for _, n, t in (line.split("|") for line in out.splitlines() if line))


def seg_eme_costs():
    per = defaultdict(lambda: dict(seconds={}, cores=set(), jobs=set()))
    for path in sorted(glob.glob(str(RUNS / "logs" / "seg-eme_*.out"))):
        text = open(path).read()
        head = re.search(r"(?:cpus|ranks)=(\d+).*--out runs/seg_eme/(\S+?)_w[\d.]+\.npz", text)
        if not head:
            continue
        cores, family = int(head.group(1)), head.group(2)
        job = re.search(r"seg-eme_(\d+(?:_\d+)?)\.out", path).group(1)     # job, or array_task
        for wl, sec in re.findall(r"^wl ([\d.]+): (\d+) s", text, re.M):
            per[family]["seconds"][wl] = float(sec)
            per[family]["cores"].add(cores)
            per[family]["jobs"].add(job)
    acct = sacct(sorted({j for v in per.values() for j in v["jobs"]}))
    out = {}
    for family, v in sorted(per.items()):
        if not v["seconds"]:
            continue
        sec = np.array(list(v["seconds"].values()))
        cores = max(v["cores"])
        rss = [acct[j]["max_rss_gb"] for j in v["jobs"] if j in acct and "max_rss_gb" in acct[j]]
        out[family] = dict(wavelengths=len(sec), cores=cores, seconds_per_wavelength=float(sec.mean()),
                           seconds_range=[float(sec.min()), float(sec.max())],
                           core_hours_per_wavelength=float(sec.mean() * cores / 3600),
                           max_rss_gb=float(max(rss)) if rss else None)
    return out


def bench_costs():
    """Per-wavelength cost of the PARDISO reruns (slurm/submit_cost_benchmark.sh)."""
    rows = {}
    for path in sorted(glob.glob(str(RUNS / "logs" / "cost-bench_*.out"))):
        text = open(path).read()
        head = re.search(r"ranks=(\d+) threads=(\d+).*--out runs/seg_eme_bench/(?:\S+/)?(\S+?)_w[\d.]+\.npz", text)
        times = re.findall(r"^wl ([\d.]+): (\d+) s", text, re.M)
        if not head or not times:
            continue
        ranks, threads, family = int(head.group(1)), int(head.group(2)), head.group(3)
        job = re.search(r"cost-bench_(\d+)\.out", path).group(1)
        rows[f"{family} {ranks}x{threads}"] = dict(job=job, family=family, ranks=ranks, threads=threads,
                                                   cores=ranks * threads,
                            seconds_per_wavelength=float(np.mean([float(t) for _, t in times])))
    acct = sacct(sorted(r["job"] for r in rows.values()))
    for r in rows.values():
        a = acct.get(r["job"], {})
        r["nodes"] = a.get("nodes")
        r["core_hours_per_wavelength"] = r["seconds_per_wavelength"] * r["cores"] / 3600
        r["max_rss_gb"] = a.get("max_rss_gb")
    return rows


def meep_costs():
    manifest = json.load(open(RUNS / "manifest.json"))
    ids = {}
    for name in MEEP_RUNS:
        sources = manifest.get(name, {}).get("sources", [])
        found = [re.search(r"_?(\d{7,})(?:_\d+)?_final|_(\d{7,})\.npz$", s) for s in sources]
        found = [m.group(1) or m.group(2) for m in found if m]
        if found:
            ids[name] = found[0]
    acct = sacct(sorted(set(ids.values())))
    out = {}
    for name, (structure, disc) in MEEP_RUNS.items():
        jid = ids.get(name)
        # A single-task array (the R = 100 runs) is accounted as <job>_0.
        a = acct.get(jid) or next((v for k, v in acct.items() if jid and k.startswith(f"{jid}_")), {})
        if "hours" in a:
            out[name] = dict(structure=structure, discretization=disc, job=ids[name], cores=a["cores"],
                             nodes=a["nodes"], hours=a["hours"], core_hours=a["hours"] * a["cores"],
                             max_rss_gb=a.get("max_rss_gb"))
    for name, label in (("meep/bloch_cells.jsonl", "Bloch cells, constant"),
                        ("meep/bloch_cells_dispersive.jsonl", "Bloch cells, dispersive")):
        sources = manifest.get(name, {}).get("sources", [])
        jobs = sorted({m.group(1) for m in (re.search(r"_(\d{7,})_\d+\.jsonl$", x) for x in sources) if m})
        total = array_core_hours(jobs)
        if total is not None:
            out[name] = dict(structure=label + " (grid correction)", discretization="30 px/um", job=",".join(jobs),
                             core_hours=total)
    return out


def main():
    seg = seg_eme_costs()
    bench = bench_costs()
    meep = meep_costs()
    print(f"{'seg_eme family':40s} {'wl':>3} {'cores':>5} {'s/wl':>7} {'core-h/wl':>9} {'peak GB':>8}")
    for family, v in seg.items():
        rss = f"{v['max_rss_gb']:8.0f}" if v["max_rss_gb"] else "       -"
        print(f"{family:40s} {v['wavelengths']:3d} {v['cores']:5d} {v['seconds_per_wavelength']:7.0f} "
              f"{v['core_hours_per_wavelength']:9.2f} {rss}")
    print(f"\n{'seg_eme, PARDISO (default)':40s} {'ranks x threads':>15} {'s/wl':>7} {'core-h/wl':>9} {'peak GB':>8}")
    for family, v in bench.items():
        rss = f"{v['max_rss_gb']:8.0f}" if v["max_rss_gb"] else "       -"
        print(f"{family:40s} {v['ranks']:>9d} x {v['threads']:<3d} {v['seconds_per_wavelength']:7.0f} "
              f"{v['core_hours_per_wavelength']:9.2f} {rss}")
    print(f"\n{'Meep run':40s} {'job':>9} {'nodes':>5} {'cores':>5} {'hours':>6} {'core-h':>7} {'peak GB':>8}")
    for name, v in meep.items():
        if "hours" not in v:
            print(f"{name:40s} {'arrays':>9} {'':5s} {'':5s} {'':6s} {v['core_hours']:7.0f}")
            continue
        rss = f"{v['max_rss_gb']:8.0f}" if v["max_rss_gb"] else "       -"
        print(f"{name:40s} {v['job']:>9} {v['nodes']:5d} {v['cores']:5d} {v['hours']:6.1f} {v['core_hours']:7.0f} {rss}")
    if not seg and not meep:
        print("no logs or no scheduler accounting: data/cost.json left as it is")
        return
    DATA.mkdir(exist_ok=True)
    with open(DATA / "cost.json", "w") as f:
        json.dump(dict(seg_eme=seg, seg_eme_pardiso=bench, meep=meep), f, indent=1)
    print(f"\nsaved {DATA / 'cost.json'}")


if __name__ == "__main__":
    main()
