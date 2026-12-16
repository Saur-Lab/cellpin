"""Freeze a reviewable source snapshot and submit a dependency-safe Slurm graph."""

from __future__ import annotations

import argparse
import importlib.metadata
import shutil
import subprocess
import sys
from pathlib import Path

from common import digest, dump, load


def submit(config_path, root, execute):
    repo = Path(__file__).resolve().parents[2]
    root = Path(root).resolve()
    snapshot = root / "snapshot"
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    c = load(config_path)
    if execute:
        if not (root / "submission_plan.json").exists() or not snapshot.exists():
            raise RuntimeError("Run without --submit first to freeze and review the job plan")
        if (root / "jobs.json").exists():
            raise FileExistsError("Jobs already recorded; do not duplicate submissions")
        for name, expected in load(root / "snapshot_sha256.json").items():
            if digest(snapshot / name) != expected:
                raise RuntimeError(f"Snapshot changed: {name}")
        c = load(snapshot / "config.json")
    else:
        if snapshot.exists():
            raise FileExistsError("Snapshot exists; use a fresh directory to change a submitted protocol")
        shutil.copytree(repo / "src", snapshot / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(
            repo / "scripts/atlas_shift", snapshot / "scripts/atlas_shift", ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copytree(
            repo / "tests/atlas_shift", snapshot / "tests/atlas_shift", ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copy2(config_path, snapshot / "config.json")
        shutil.copy2(repo / "docs/studies/atlas_shift_lung.md", snapshot / "protocol.md")
        versions = sorted(
            {f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata["Name"]}
        )
        (snapshot / "environment.txt").write_text("\n".join(versions) + "\n")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        dump(
            root / "snapshot_sha256.json",
            {str(p.relative_to(snapshot)): digest(p) for p in snapshot.rglob("*") if p.is_file()},
        )
        dump(
            root / "provenance.json",
            {
                "git_commit": commit,
                "python": sys.executable,
                "config": c,
                "working_tree_snapshot_is_authoritative": True,
            },
        )
    python = str(repo / ".venv/bin/python")
    script = str(snapshot / "scripts/atlas_shift/job.sh")
    common = ["sbatch", "--parsable", "--chdir=" + str(root), "--export=ALL"]
    plans = {
        "preflight": ["--partition=GPU", "--gres=gpu:1", "--cpus-per-task=4", "--mem=8G", "--time=00:20:00"],
        "prepare": ["--partition=CPU", "--cpus-per-task=8", "--mem=32G", "--time=04:00:00"],
        "train": [
            "--partition=GPU",
            "--gres=gpu:1",
            "--cpus-per-task=4",
            "--mem=24G",
            "--time=08:00:00",
            f"--array=0-{len(c['arms']) * len(c['seeds']) - 1}%2",
        ],
        "report": ["--partition=CPU", "--cpus-per-task=8", "--mem=16G", "--time=02:00:00"],
    }
    commands = {}
    for stage, flags in plans.items():
        commands[stage] = (
            common
            + flags
            + [
                "--job-name=cp-shift-" + stage,
                "--output=" + str(root / "logs" / (stage + "-%A_%a.log")),
                script,
                stage,
                str(root),
                python,
            ]
        )
    if not execute:
        dump(
            root / "submission_plan.json",
            {
                "commands": commands,
                "dependencies": "preflight -> prepare_and_calibrate -> train_array_18 -> report",
                "gpu_concurrency": 2,
                "training_runs": len(c["arms"]) * len(c["seeds"]),
            },
        )
        print(root / "submission_plan.json")
        return
    jobs = {}
    previous = None
    for stage, cmd in commands.items():
        if previous:
            cmd.insert(1, "--dependency=afterok:" + previous)
            cmd.insert(2, "--kill-on-invalid-dep=yes")
        result = subprocess.check_output(cmd, text=True).strip()
        job = result.split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected sbatch result: {result}")
        jobs[stage] = {"job_id": job, "command": cmd}
        dump(root / "jobs.json", jobs)
        previous = job
        print(stage, job, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    submit(a.config, a.root, a.submit)
