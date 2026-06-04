# Run Shapley residual alpha sweep: alpha=0 is pure weighted baseline, alpha=1 is pure softmax Shapley.
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse, os
import pandas as pd
from src.experiment_utils import extract_query_gallery
from src.fusion import ShapleyFusion, WeightedFusion
from src.metrics import evaluate_embeddings
from src.utils import ensure_dir, load_config, load_records_from_config, set_seed
from src.visualize import save_metrics_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/prcc_config.yaml")
    ap.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.7,1.0")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["project"].get("seed", 42))
    qrec = load_records_from_config(cfg, "query")
    grec = load_records_from_config(cfg, "gallery")
    qf, gf, qids, gids, _, _ = extract_query_gallery(cfg, qrec, grec)
    topk = tuple(cfg["evaluation"].get("topk", [1, 5, 10]))
    sf = ShapleyFusion(cfg["features"]["names"])
    vals = sf.exact_global_shapley(qf, gf, qids, gids, cfg["shapley"].get("max_gallery_negatives", 20))
    temp = cfg["shapley"].get("temperature", 0.05)
    rows = []
    for alpha in [float(x) for x in args.alphas.split(",")]:
        qw = sf.fuse_with_global_weights(qf, vals, mode="residual", base_weights=cfg["weighted_fusion"], alpha=alpha, temperature=temp)
        gw = sf.fuse_with_global_weights(gf, vals, mode="residual", base_weights=cfg["weighted_fusion"], alpha=alpha, temperature=temp)
        r = evaluate_embeddings(qw, gw, qids, gids, topk)
        rows.append({"alpha": alpha, "method": f"shapley_residual_alpha_{alpha:.2f}", **r})
        print(rows[-1])
    ensure_dir("results")
    save_metrics_csv(rows, "results/alpha_sweep_results.csv")
    pd.DataFrame([{"feature": k, "shapley_value": v} for k, v in vals.items()]).to_csv("results/alpha_sweep_shapley_values.csv", index=False)
    print("Saved: results/alpha_sweep_results.csv")

if __name__ == "__main__":
    main()
