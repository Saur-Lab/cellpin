"""Freeze and queue the full schedule sweep and complete projection/joint figures."""

from __future__ import annotations

import argparse
import importlib.metadata
import shutil
import subprocess
from pathlib import Path

from common import digest, dump, load


def build_records(cfg, root):
    original, baseline = Path(cfg["original"]), Path(cfg["baseline_root"])
    records = []
    def add(model, seed, run, evaluation_base, evaluation_model, data, checkpoints, group, variant=None, reused=True):
        record = {"id": f"{model}_seed{seed}", "model": model, "seed": seed, "run": str(run),
            "evaluation_base": str(evaluation_base), "evaluation_model": evaluation_model, "data": str(data),
            "checkpoints": checkpoints, "group": group, "reused": reused}
        if variant is not None: record["variant"] = variant
        records.append(record)
    for variant in cfg["variants"]:
        for seed in cfg["seeds"]:
            reused = variant["reuse"]
            model = "A2clean_cap1" if reused else variant["name"]
            owner = baseline if reused else root
            add(variant["name"], seed, owner / f"runs/{model}_seed{seed}", owner / "evaluations", model,
                original / "data", ["best", "robust", "last"], "sweep", variant, reused)
    # Complete the requested figure coverage for all already queued comparisons.
    for arm in ("A0", "A1", "A2", "A3", "A4", "A5"):
        for seed in cfg["seeds"]:
            add(arm, seed, original / f"runs/{arm}_seed{seed}", baseline / "evaluations", arm,
                original / "data", ["best", "last"], "historical")
    for cap in (.25, .5):
        for seed in cfg["seeds"]:
            model = f"A2clean_cap{cap:g}"
            add(model, seed, baseline / f"runs/{model}_seed{seed}", baseline / "evaluations", model,
                original / "data", ["best", "robust", "last"], "clean_caps")
    for size in (100, 200, 351):
        for seed in cfg["seeds"]:
            model = f"panel{size}"
            add(model, seed, baseline / f"runs/{model}_seed{seed}", baseline / "panel_evaluations", model,
                baseline / f"prepared/panel{size}", ["best", "robust", "last"], "panels")
    for seed in cfg["seeds"]:
        add("untrained", seed, baseline / "control", baseline / "evaluations", "untrained",
            original / "data", ["initial"], "control")
    add("ridge", cfg["seeds"][0], baseline / "ridge", baseline / "evaluations", "ridge",
        original / "data", ["selected"], "control")
    return records


def main(config_path, root, execute=False):
    root, repo = Path(root).resolve(), Path(__file__).resolve().parents[2]
    snapshot = root / "snapshot"
    if not execute:
        if snapshot.exists(): raise FileExistsError(snapshot)
        root.mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)
        for name in ("src", "scripts/atlas_shift", "tests/atlas_shift"):
            shutil.copytree(repo / name, snapshot / name, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(config_path, snapshot / "followup.json")
        shutil.copy2(repo / "docs/studies/atlas_shift_lung.md", snapshot / "protocol.md")
        (snapshot / "environment.txt").write_text("\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata["Name"]))+"\n")
    cfg = load(snapshot / "followup.json")
    baseline = Path(cfg["baseline_root"])
    parent = load(baseline / "snapshot/followup.json")
    for key in ("original", "seeds", "draws", "corruption_seed", "selection_retentions", "clean_tolerance", "view_mode"):
        if cfg[key] != parent[key]: raise ValueError(f"Incompatible reuse: {key}")
    if cfg["view_mode"] != "clean_corrupted": raise ValueError("This sweep requires a shared clean/corrupted mapper")
    initial_dependency = load(baseline / "jobs.json")["panel_evaluate"]["job_id"]
    if not execute:
        for name in ("prepared", "control"):
            (root / name).symlink_to(baseline / name, target_is_directory=True)
        records = build_records(cfg, root)
        tasks = [r for r in records if r["group"] == "sweep" and not r["reused"]]
        figure_tasks = {"existing_figures": [r for r in records if r["reused"]], "new_figures": tasks}
        dump(root / "records.json", records)
        dump(root / "tasks.json", tasks)
        dump(root / "figure_tasks.json", figure_tasks)
        dump(root / "snapshot_sha256.json", {str(p.relative_to(snapshot)): digest(p) for p in snapshot.rglob("*") if p.is_file()})
        dump(root / "manifest_sha256.json", {name: digest(root / name) for name in ("records.json", "tasks.json", "figure_tasks.json")})
        dump(root / "provenance.json", {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
             "snapshot_authoritative": True, "baseline_root": str(baseline), "initial_dependency": initial_dependency,
             "prepared_manifest_sha256": digest(root / "prepared/manifest.json"),
             "reference_transform_sha256": digest(root / "control/reference_umap.pkl")})
    else:
        if (root / "jobs.json").exists(): raise FileExistsError("Do not duplicate submissions")
        for name, expected in load(root / "snapshot_sha256.json").items():
            if digest(snapshot / name) != expected: raise RuntimeError(f"Changed snapshot: {name}")
        for name, expected in load(root / "manifest_sha256.json").items():
            if digest(root / name) != expected: raise RuntimeError(f"Changed task manifest: {name}")
    tasks, figure_tasks = load(root / "tasks.json"), load(root / "figure_tasks.json")
    gpu = ["--partition=GPU", "--gres=gpu:1", "--cpus-per-task=4", "--mem=24G"]
    cpu = ["--partition=CPU", "--cpus-per-task=4", "--mem=20G"]
    plans = {
        "existing_figures": cpu+["--time=04:00:00", f"--array=0-{len(figure_tasks['existing_figures'])-1}%4"],
        "train": gpu+["--time=08:00:00", f"--array=0-{len(tasks)-1}%2"],
        "evaluate": gpu+["--time=04:00:00", f"--array=0-{len(tasks)-1}%2"],
        "new_figures": cpu+["--time=04:00:00", f"--array=0-{len(figure_tasks['new_figures'])-1}%4"],
        "report": ["--partition=CPU", "--cpus-per-task=8", "--mem=32G", "--time=04:00:00"],
    }
    commands = {stage: ["sbatch", "--parsable", "--chdir="+str(root), "--export=ALL"]+flags+
                ["--job-name=cp-schedule-"+stage, "--output="+str(root / "logs" / (stage+"-%A_%a.log")),
                 str(snapshot / "scripts/atlas_shift/schedule_job.sh"), stage, str(root), str(repo / ".venv/bin/python")]
                for stage, flags in plans.items()}
    dependencies = {"existing_figures": ["parent"], "train": ["parent"], "evaluate": ["train"],
                    "new_figures": ["evaluate", "existing_figures"], "report": ["new_figures"]}
    # Serial CPU figure arrays keep the figure workers bounded at four total;
    # training/evaluation arrays are also serial, bounded at two GPUs total.
    if not execute:
        dump(root / "submission_plan.json", {"commands": commands, "dependencies": dependencies,
             "initial_dependency": initial_dependency, "sweep_configurations": len(cfg["variants"]),
             "sweep_runs": len(cfg["variants"])*len(cfg["seeds"]), "new_training_runs": len(tasks),
             "reused_training_runs": len(cfg["variants"])*len(cfg["seeds"])-len(tasks),
             "figure_run_count": sum(map(len, figure_tasks.values())), "gpu_concurrency": 2, "figure_concurrency": 4})
        print(root / "submission_plan.json")
        return
    jobs = {}
    for stage, command in commands.items():
        dep_ids = [initial_dependency if dep == "parent" else jobs[dep]["job_id"] for dep in dependencies[stage]]
        command[1:1] = ["--dependency=afterok:"+":".join(dep_ids), "--kill-on-invalid-dep=yes"]
        job_id = subprocess.check_output(command, text=True).strip().split(";")[0]
        if not job_id.isdigit(): raise RuntimeError(job_id)
        jobs[stage] = {"job_id": job_id, "command": command}
        dump(root / "jobs.json", jobs)
        print(stage, job_id, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    main(a.config, a.root, a.submit)
