#!/usr/bin/env python
"""Atelier W reproduction manifest.

Frozen record: Experiments 1–9 (`exp9-frozen` tag).  The scripts in `experiments/` were NOT
edited by the Phase-0 refactor; this manifest verifies their committed artifacts and can rerun
any experiment into a temporary directory and diff its summary CSV against the committed one.

Usage (from the Atelier W folder):
  python reproduce.py --check                 # verify artifact checksums against the manifest
  python reproduce.py --list                  # list experiments, commands, artifacts
  python reproduce.py --tests                 # run the package golden/smoke tests
  python reproduce.py --run exp6              # rerun one experiment + diff its summary CSV
  python reproduce.py --all                   # rerun all experiments (long!)
  python reproduce.py --write-manifest        # regenerate reproduce_manifest.json checksums

Exit code 0 on success, 1 on any mismatch / failure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "reproduce_manifest.json"

EXPERIMENTS = [
    {"id": "exp1", "title": "Exp 1 — The Written Hand (Studio PACS, requires ../atelier)", "script": "experiments/written_hand.py",
     "args": ["--seeds", "0", "1", "2", "3", "4"], "summary": "written_hand_summary.csv",
     "artifacts": ["written_hand_report.json", "written_hand_summary.csv", "run_5seeds.log", "fig_written_hand.png",
                   "written_bases_probe.log", "written_knn_probe.log", "written_anchor_probe.log"],
     "probes": ["written_bases_probe.py", "written_knn_probe.py", "written_anchor_probe.py"]},
    {"id": "exp2", "title": "Exp 2 — Written dynamics (puck, one-step)", "script": "experiments/written_dynamics.py",
     "args": ["--seeds", "0", "1", "2"], "summary": "written_dynamics_summary.csv",
     "artifacts": ["written_dynamics_report.json", "written_dynamics_summary.csv", "run_dynamics_3seeds.log",
                   "fig_written_dynamics.png", "written_dynamics_probe.log"],
     "probes": ["written_dynamics_probe.py"]},
    {"id": "exp3", "title": "Exp 3 — Written dynamics under rollout + CEM control", "script": "experiments/written_control.py",
     "args": ["--seeds", "0", "1", "2"], "summary": "written_control_summary.csv",
     "artifacts": ["written_control_report.json", "written_control_summary.csv", "run_control_3seeds.log",
                   "fig_written_control.png"],
     "probes": ["written_control_probe.py"]},
    {"id": "exp4", "title": "Exp 4 — Rollout-coherent writes (shrinkage + anchoring)", "script": "experiments/written_coherence.py",
     "args": ["--seeds", "0", "1", "2"], "summary": "written_coherence_summary.csv",
     "artifacts": ["written_coherence_report.json", "written_coherence_summary.csv", "run_coherence_3seeds.log",
                   "fig_written_coherence.png", "written_coherence_probe.log"],
     "probes": ["written_coherence_probe.py"]},
    {"id": "exp5", "title": "Exp 5 — Sequential regimes A→B→C, online surprise key (prediction)", "script": "experiments/written_sequence.py",
     "args": ["--seeds", "0", "1", "2"], "summary": "written_sequence_summary.csv",
     "artifacts": ["written_sequence_report.json", "written_sequence_summary.csv", "run_sequence_3seeds.log",
                   "fig_written_sequence.png"],
     "probes": []},
    {"id": "exp6", "title": "Exp 6 — Longer-horizon control with a real CEM budget", "script": "experiments/written_longhorizon.py",
     "args": ["--seeds", "0", "1", "2", "--horizons", "8", "12", "--episodes", "30", "--terminal-diag", "--terminal-episodes", "14"],
     "summary": "written_longhorizon_summary.csv",
     "artifacts": ["written_longhorizon_report.json", "written_longhorizon_summary.csv", "run_longhorizon_3seeds.log",
                   "fig_written_longhorizon.png", "written_longhorizon_probe.log"],
     "probes": ["written_longhorizon_probe.py"]},
    {"id": "exp7", "title": "Exp 7 — Closed-loop control on the A→B→C stream", "script": "experiments/written_stream_control.py",
     "args": ["--seeds", "0", "1", "2", "--episodes-per-chunk", "12", "--cycles", "3"],
     "summary": "written_stream_control_summary.csv",
     "artifacts": ["written_stream_control_report.json", "written_stream_control_summary.csv", "run_stream_control_3seeds.log",
                   "fig_written_stream_control.png"],
     "probes": []},
    {"id": "exp8", "title": "Exp 8 — Choosing a model for control (key rules)", "script": "experiments/written_key_rules.py",
     "args": ["--seeds", "0", "1", "2", "--episodes-per-chunk", "12", "--cycles", "3"],
     "summary": "written_key_rules_summary.csv",
     "artifacts": ["written_key_rules_report.json", "written_key_rules_summary.csv", "run_key_rules_3seeds.log",
                   "fig_written_key_rules.png", "written_key_rules_probe.log"],
     "probes": ["written_key_rules_probe.py"]},
    {"id": "exp9", "title": "Exp 9 — Ensemble of written hands + pessimistic CEM at H = 12", "script": "experiments/written_ensemble.py",
     "args": ["--seeds", "0", "1", "2", "--horizons", "12", "--episodes", "30", "--betas", "0", "1", "--include-baselines"],
     "summary": "written_ensemble_summary.csv",
     "artifacts": ["written_ensemble_report.json", "written_ensemble_summary.csv", "run_ensemble_3seeds.log",
                   "fig_written_ensemble.png", "written_ensemble_probe.log"],
     "probes": ["written_ensemble_probe.py"]},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_paths(exp) -> list[Path]:
    return [ROOT / "results" / a for a in exp["artifacts"]]


def write_manifest():
    data = {"frozen_tag": "exp9-frozen", "python": "../atelier/.venv/bin/python",
            "checksums": {}, "scripts": {}}
    for exp in EXPERIMENTS:
        for p in artifact_paths(exp):
            if not p.exists():
                raise SystemExit(f"missing artifact {p}")
            data["checksums"][str(p.relative_to(ROOT))] = sha256(p)
        sp = ROOT / exp["script"]
        data["scripts"][exp["script"]] = sha256(sp)
    MANIFEST.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {MANIFEST.name}: {len(data['checksums'])} artifacts, {len(data['scripts'])} scripts")


def check_manifest() -> bool:
    if not MANIFEST.exists():
        print("manifest missing — run --write-manifest")
        return False
    data = json.loads(MANIFEST.read_text())
    ok = True
    for rel, want in data["checksums"].items():
        p = ROOT / rel
        if not p.exists():
            print(f"MISSING artifact {rel}")
            ok = False
            continue
        got = sha256(p)
        if got != want:
            print(f"CHANGED artifact {rel}")
            ok = False
    for rel, want in data.get("scripts", {}).items():
        p = ROOT / rel
        if not p.exists() or sha256(p) != want:
            print(f"CHANGED script {rel}")
            ok = False
    for exp in EXPERIMENTS:
        for probe in exp.get("probes", []):
            if not (ROOT / "experiments" / probe).exists():
                print(f"MISSING probe script experiments/{probe}")
                ok = False
    if ok:
        print(f"OK — {len(data['checksums'])} frozen artifacts and {len(data.get('scripts', {}))} scripts match the manifest")
    return ok


def run_tests() -> bool:
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    print("+", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def _read_summary(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows


def compare_summaries(committed: Path, fresh: Path, tol: float = 1e-4):
    a, b = _read_summary(committed), _read_summary(fresh)
    problems = []
    if len(a) != len(b):
        problems.append(f"row count {len(a)} vs {len(b)}")
    mism = 0
    for i, (ra, rb) in enumerate(zip(a, b)):
        if len(ra) != len(rb):
            problems.append(f"row {i}: column count {len(ra)} vs {len(rb)}")
            continue
        for j, (xa, xb) in enumerate(zip(ra, rb)):
            if xa == xb:
                continue
            try:
                fa, fb = float(xa), float(xb)
                if math.isclose(fa, fb, rel_tol=tol, abs_tol=1e-7):
                    continue
            except ValueError:
                pass
            problems.append(f"row {i} col {j}: {xa!r} vs {xb!r}")
            mism += 1
    return problems, len(a) - 1, mism


def run_experiment(exp, keep_tmp: bool = False) -> bool:
    script = ROOT / exp["script"]
    print(f"\n=== {exp['id']}: {exp['title']} ===")
    print("+", sys.executable, exp["script"], *exp["args"], "--results", "<tmp>")
    tmp = Path(tempfile.mkdtemp(prefix=f"atelierw_{exp['id']}_"))
    t0 = time.time()
    cmd = [sys.executable, str(script), *exp["args"], "--results", str(tmp)]
    res = subprocess.run(cmd, cwd=ROOT)
    print(f"exit {res.returncode} in {time.time()-t0:.1f}s")
    ok = res.returncode == 0
    fresh = tmp / exp["summary"]
    committed = ROOT / "results" / exp["summary"]
    if ok and fresh.exists():
        problems, nrows, nmism = compare_summaries(committed, fresh)
        if problems:
            ok = False
            print(f"SUMMARY DIFF in {exp['summary']} ({nmism} mismatched cells):")
            for p in problems[:20]:
                print("  ", p)
        else:
            print(f"summary matches committed ({nrows} rows, tol 1e-4)")
    else:
        if ok:
            print(f"fresh summary not found: {fresh.name}")
            ok = False
    if keep_tmp:
        print("kept temp dir:", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Atelier W reproduce manifest")
    ap.add_argument("--check", action="store_true", help="verify frozen artifact checksums")
    ap.add_argument("--list", action="store_true", help="list experiments")
    ap.add_argument("--tests", action="store_true", help="run package tests")
    ap.add_argument("--run", nargs="+", metavar="ID", help="rerun experiment(s) and diff summary CSV")
    ap.add_argument("--all", action="store_true", help="rerun every listed experiment (long)")
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args(argv)
    by_id = {e["id"]: e for e in EXPERIMENTS}

    if args.write_manifest:
        write_manifest()
        return 0
    if args.list:
        for e in EXPERIMENTS:
            print(f"{e['id']:<5} {e['title']}")
            print(f"      script: {e['script']} {' '.join(e['args'])}")
            print(f"      summary: results/{e['summary']}   artifacts: {len(e['artifacts'])}")
        return 0
    ok = True
    did = False
    if args.check:
        did = True
        ok &= check_manifest()
    if args.tests:
        did = True
        ok &= run_tests()
    if args.run:
        did = True
        for eid in args.run:
            if eid not in by_id:
                print(f"unknown experiment {eid}; see --list")
                ok = False
                continue
            ok &= run_experiment(by_id[eid], keep_tmp=args.keep_tmp)
    if args.all:
        did = True
        for e in EXPERIMENTS:
            ok &= run_experiment(e, keep_tmp=args.keep_tmp)
    if not did:
        ap.print_help()
        return 0
    print("\nRESULT:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
