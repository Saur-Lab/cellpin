"""Freeze the spatial-noise campaign under /data and submit fail-closed stages."""
import argparse
import importlib.metadata
import shutil
import subprocess
from pathlib import Path

from common import digest, dump, load


def freeze(config, root):
    repo = Path(__file__).resolve().parents[2]
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(root)
    if not str(root).startswith("/data/"):
        raise ValueError("Campaign outputs must live under /data, not home")
    root.mkdir(parents=True)
    for name in ("logs", "summaries", "run_status", "noise", "cache"):
        (root / name).mkdir()
    snap = root / "snapshot"
    cfg = load(config)
    for name in ("src", "scripts/atlas_shift", "tests/atlas_shift"):
        shutil.copytree(repo / name, snap / name, ignore=shutil.ignore_patterns("__pycache__"))
    dump(snap / "followup.json", cfg)
    shutil.copy2(repo / "docs/studies/atlas_shift_lung.md", snap / "protocol.md")
    (snap / "environment.txt").write_text("\n".join(sorted(
        f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata["Name"])) + "\n")
    for name in ("prepared", "control"):
        (root / name).symlink_to(Path(cfg["baseline_root"]) / name, target_is_directory=True)
    tasks = []
    for v in cfg["variants"]:
        for seed in cfg["seeds"]:
            rid = f"{v['name']}_seed{seed}"
            tasks.append(dict(id=rid, model=v["name"], seed=seed, run=str(root / "runs" / rid),
                              evaluation_base=str(root / "evaluations"), evaluation_model=v["name"],
                              data=str(Path(cfg["original"]) / "data"), checkpoints=["best", "target", "spatial", "last"],
                              group=v["family"], variant=v, figure_root=str(root)))
    dump(root / "records.json", tasks)
    dump(root / "tasks.json", tasks)
    dump(root / "snapshot_sha256.json", {str(p.relative_to(snap)): digest(p) for p in snap.rglob("*") if p.is_file()})
    dump(root / "manifest_sha256.json", {n: digest(root / n) for n in ("records.json", "tasks.json")})
    dump(root / "provenance.json", dict(snapshot_authoritative=True,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        git_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()),
        prepared_manifest_sha256=digest(root / "prepared/manifest.json")))
    job = str(snap / "scripts/atlas_shift/noise_campaign_job.sh")
    python = str(repo / ".venv/bin/python")
    common = ["sbatch", "--parsable", "--chdir=" + str(root), "--export=ALL"]
    commands = {
        "noise": common + ["--partition=CPU", "--cpus-per-task=8", "--mem=48G", "--time=03:00:00",
                           "--job-name=cp-noise-fit", "--output=" + str(root / "logs/noise-%j.log"), job, "noise", str(root), python],
        "train": common + ["--partition=GPU", "--gres=gpu:1", "--cpus-per-task=4", "--mem=32G", "--time=06:00:00",
                           f"--array=0-{len(tasks) - 1}%{cfg['gpu_concurrency']}", "--job-name=cp-noise-run",
                           "--output=" + str(root / "logs/run-%A_%a.log"), job, "run", str(root), python],
        "figures": common + ["--partition=CPU", "--cpus-per-task=4", "--mem=24G", "--time=03:00:00",
                             f"--array=0-{len(tasks) - 1}%4", "--job-name=cp-noise-fig",
                             "--output=" + str(root / "logs/figures-%A_%a.log"), job, "figures", str(root), python],
        "report": common + ["--partition=CPU", "--cpus-per-task=4", "--mem=24G", "--time=01:00:00",
                            "--job-name=cp-noise-report", "--output=" + str(root / "logs/report-%j.log"), job, "report", str(root), python],
    }
    # Training must not start without fitted noise tables (fail closed); later
    # stages use afterany so a failed run never suppresses reporting.
    dependencies = {"noise": None, "train": ("afterok", "noise"), "figures": ("afterany", "train"), "report": ("afterany", "figures")}
    dump(root / "submission_plan.json", dict(commands=commands, dependencies=dependencies, training_runs=len(tasks),
                                             gpu_concurrency=cfg["gpu_concurrency"]))
    print(root / "submission_plan.json", flush=True)


def submit(root):
    root = Path(root).resolve()
    if (root / "jobs.json").exists():
        raise FileExistsError("Already submitted; inspect jobs.json")
    for filename, base in [("snapshot_sha256.json", root / "snapshot"), ("manifest_sha256.json", root)]:
        for path, expected in load(root / filename).items():
            if digest(base / path) != expected:
                raise RuntimeError(f"Changed frozen artifact: {path}")
    plan = load(root / "submission_plan.json")
    jobs = {}
    for stage, cmd in plan["commands"].items():
        dep = plan["dependencies"][stage]
        if dep:
            cmd[1:1] = [f"--dependency={dep[0]}:{jobs[dep[1]]['job_id']}"]
        job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError(job)
        jobs[stage] = dict(job_id=job, command=cmd)
        dump(root / "jobs.json", jobs)
        print(stage, job, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--config")
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    submit(a.root) if a.submit else freeze(a.config, a.root)
