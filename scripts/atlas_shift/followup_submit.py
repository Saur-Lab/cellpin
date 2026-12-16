"""Freeze the follow-up protocol and submit its bounded Slurm dependency graph."""

import argparse
import importlib.metadata
import shutil
import subprocess
from pathlib import Path

from common import digest, dump, load


def main(config_path, root, execute=False):
    root = Path(root).resolve()
    repo = Path(__file__).resolve().parents[2]
    snapshot = root / "snapshot"
    if not execute:
        root.mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)
        if snapshot.exists(): raise FileExistsError(snapshot)
        shutil.copytree(repo / "src", snapshot / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(repo / "scripts/atlas_shift", snapshot / "scripts/atlas_shift", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(repo / "tests/atlas_shift", snapshot / "tests/atlas_shift", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(config_path, snapshot / "followup.json")
        shutil.copy2(repo / "docs/studies/atlas_shift_lung.md", snapshot / "protocol.md")
        (snapshot / "environment.txt").write_text("\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata["Name"]))+"\n")
        dump(root / "snapshot_sha256.json", {str(p.relative_to(snapshot)): digest(p) for p in snapshot.rglob("*") if p.is_file()})
        dump(root / "provenance.json", {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(), "snapshot_authoritative": True, "control_prediction_job": "10825", "control_plot_job": "10831"})
    else:
        if (root / "jobs.json").exists(): raise FileExistsError("Do not duplicate jobs")
        for relative, expected in load(root / "snapshot_sha256.json").items():
            if digest(snapshot / relative) != expected: raise RuntimeError(f"Snapshot changed: {relative}")
        if load(root / "control/status.json")["status"] != "complete": raise RuntimeError("Control has not finished")
    c = load(snapshot / "followup.json")
    reused = Path(c["reuse_followup"]) if c.get("reuse_followup") else None
    previous = None
    if reused:
        old_config = load(reused / "snapshot/followup.json")
        for key in ("original", "seeds", "draws", "corruption_seed", "selection_retentions", "clean_tolerance"):
            if c[key] != old_config[key]:
                raise ValueError(f"Cannot reuse results after changing {key}")
        previous = load(reused / "jobs.json")["evaluate_existing"]["job_id"]
        if not execute:
            for name in ("prepared", "control", "ridge"):
                (root / name).symlink_to(reused / name, target_is_directory=True)
            (root / "evaluations").mkdir()
            for seed in c["seeds"]:
                names = [f"{arm}_seed{seed}_{checkpoint}" for arm in ("A0", "A1", "A2", "A3", "A4", "A5") for checkpoint in ("best", "last")]
                names.append(f"untrained_seed{seed}_initial")
                if seed == 11: names.append("ridge_seed11_selected")
                for name in names:
                    (root / "evaluations" / name).symlink_to(reused / "evaluations" / name, target_is_directory=True)
            dump(root / "reuse.json", {"root": str(reused), "dependency": previous,
                 "prepared_manifest_sha256": digest(reused / "prepared/manifest.json"),
                 "view_mode": c["view_mode"], "original_results_remain_historical": True})
    gpu = ["--partition=GPU", "--gres=gpu:1", "--cpus-per-task=4", "--mem=24G"]
    cpu = ["--partition=CPU", "--cpus-per-task=8", "--mem=24G"]
    stages = {
        "prepare": cpu+["--time=01:00:00"],
        "ridge": gpu+["--time=01:00:00"],
        "evaluate_existing": gpu+["--time=24:00:00", f"--array=0-{len(c['seeds'])-1}%2"],
        "train": gpu+["--time=08:00:00", f"--array=0-{len(c['caps'])*len(c['seeds'])-1}%2"],
        "evaluate": gpu+["--time=24:00:00", f"--array=0-{len(c['seeds'])-1}%2"],
        "select": cpu+["--time=00:30:00"],
        "panel_train": gpu+["--time=08:00:00", f"--array=0-{len(c['panels'])*len(c['seeds'])-1}%2"],
        "panel_evaluate": gpu+["--time=24:00:00", f"--array=0-{len(c['seeds'])-1}%2"],
        "report": cpu+["--time=04:00:00"],
    }
    if reused:
        for stage in ("prepare", "ridge", "evaluate_existing"):
            stages.pop(stage)
    commands = {stage: ["sbatch", "--parsable", "--chdir="+str(root), "--export=ALL"]+flags+
                ["--job-name=cp-follow-"+stage, "--output="+str(root / "logs" / (stage+"-%A_%a.log")),
                 str(snapshot / "scripts/atlas_shift/followup_job.sh"), stage, str(root), str(repo / ".venv/bin/python")]
                for stage, flags in stages.items()}
    if not execute:
        dump(root / "submission_plan.json", {"commands": commands, "dependency_order": list(stages),
             "gpu_concurrency": 2, "new_training_runs": (len(c["caps"])+len(c["panels"]))*len(c["seeds"]),
             "reused_original_runs": 18, "initial_dependency": previous,
             "view_mode": c.get("view_mode", "clean_corrupted"),
             "note": "Corruption caps are trained across paired seeds; panel runs follow validation selection."})
        print(root / "submission_plan.json")
        return
    jobs = {}
    for stage, command in commands.items():
        if previous: command[1:1] = ["--dependency=afterok:"+previous, "--kill-on-invalid-dep=yes"]
        result = subprocess.check_output(command, text=True).strip().split(";")[0]
        if not result.isdigit(): raise RuntimeError(result)
        jobs[stage] = {"job_id": result, "command": command}
        dump(root / "jobs.json", jobs)
        previous = result
        print(stage, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    main(args.config, args.root, args.submit)
