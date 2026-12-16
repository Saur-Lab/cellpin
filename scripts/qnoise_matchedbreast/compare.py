"""Paired per-gene comparison of noise arms against the baseline rerun."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

BENCH = Path("/data/philipp/cellpin_5fold/experiments/MatchedBreast_5fold/all_folds_metrics.csv")


def main(root: Path) -> None:
    frames = [pd.read_csv(p) for p in sorted(root.glob("*/fold_*/metrics_per_gene.csv"))]
    if not frames:
        print("No finished folds yet")
        return
    m = pd.concat(frames)
    infos = [json.loads(p.read_text()) for p in sorted(root.glob("*/fold_*/info.json"))]
    print(pd.DataFrame(infos)[["arm", "fold", "realism_auc_clean", "realism_auc_noised", "mean_pearson", "train_seconds"]]
          .sort_values(["fold", "arm"]).to_string(index=False))

    old = pd.read_csv(BENCH)
    old = old[old.method == "CellPin"].groupby("fold").Pearson.mean().rename("march_cellpin")
    per_fold = m.groupby(["fold", "arm"]).Pearson.mean().unstack().join(old)
    print("\nMean Pearson per fold (march_cellpin = original benchmark run):\n", per_fold.round(4).to_string())

    wide = m.pivot_table(index=["fold", "gene"], columns="arm", values=["Pearson", "CCC", "RMSE"])
    rows = []
    for arm in [a for a in ("q_global", "q_cluster") if ("Pearson", a) in wide.columns]:
        for metric, better in (("Pearson", 1), ("CCC", 1), ("RMSE", -1)):
            pair = wide[metric][["baseline", arm]].dropna()
            if len(pair) < 10:
                continue
            delta = pair[arm] - pair["baseline"]
            rows.append(dict(arm=arm, metric=metric, genes=len(pair), folds=pair.index.get_level_values(0).nunique(),
                             baseline=pair["baseline"].mean(), noise=pair[arm].mean(), mean_delta=delta.mean(),
                             median_delta=delta.median(), genes_improved=float((better * delta > 0).mean()),
                             wilcoxon_p=wilcoxon(delta).pvalue))
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(root / "comparison.csv", index=False)
        print("\nPaired per-gene comparison vs baseline:\n", table.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/data/philipp/match_emb/cellpin-qnoise-matchedbreast-20261006"))
    main(p.parse_args().root)
