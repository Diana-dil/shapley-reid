# PRCC camera stress tests.
# Camera mapping from prepare_prcc_annotations.py: A=1, B=2, C=3.
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import pandas as pd
from src.experiment_utils import extract_query_gallery, filter_by_cams, load_all_records_from_csv_config
from src.fusion import ShapleyFusion, WeightedFusion
from src.metrics import evaluate_embeddings
from src.utils import ensure_dir, load_config, set_seed
from src.visualize import save_metrics_csv


def run_one(cfg, all_records, name, query_cams, gallery_cams):
    qrec = filter_by_cams(all_records, query_cams)
    grec = filter_by_cams(all_records, gallery_cams)
    # Keep only IDs present in both sides for a fair Re-ID evaluation.
    qids_set = {r.pid for r in qrec}
    gids_set = {r.pid for r in grec}
    common = qids_set & gids_set
    qrec = [r for r in qrec if r.pid in common]
    grec = [r for r in grec if r.pid in common]
    if not qrec or not grec:
        raise RuntimeError(f"Empty split for {name}. Check PRCC cam IDs in annotations.csv")
    print(f"\n=== {name}: query cams={query_cams}, gallery cams={gallery_cams}, common IDs={len(common)} ===")
    qf, gf, qids, gids, _, _ = extract_query_gallery(cfg, qrec, grec)
    topk = tuple(cfg["evaluation"].get("topk", [1, 5, 10]))
    rows = []

    r = evaluate_embeddings(qf["appearance"], gf["appearance"], qids, gids, topk)
    rows.append({"test": name, "method": "appearance_only", **r})
    print(rows[-1])

    wf = WeightedFusion(cfg["weighted_fusion"])
    r = evaluate_embeddings(wf.fuse(qf), wf.fuse(gf), qids, gids, topk)
    rows.append({"test": name, "method": "weighted_fusion", **r})
    print(rows[-1])

    sf = ShapleyFusion(cfg["features"]["names"])
    vals = sf.exact_global_shapley(qf, gf, qids, gids, cfg["shapley"].get("max_gallery_negatives", 20))
    alpha = cfg["shapley"].get("alpha", 0.30)
    temp = cfg["shapley"].get("temperature", 0.05)
    r = evaluate_embeddings(
        sf.fuse_with_global_weights(qf, vals, mode="residual", base_weights=cfg["weighted_fusion"], alpha=alpha, temperature=temp),
        sf.fuse_with_global_weights(gf, vals, mode="residual", base_weights=cfg["weighted_fusion"], alpha=alpha, temperature=temp),
        qids, gids, topk,
    )
    rows.append({"test": name, "method": "shapley_fusion", **r})
    print("shapley_values", vals)
    print(rows[-1])
    return rows, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/prcc_config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["project"].get("seed", 42))
    all_records = load_all_records_from_csv_config(cfg)
    print("All parsed records:", len(all_records))
    print("Camera counts:", pd.Series([r.camid for r in all_records]).value_counts().sort_index().to_dict())

    all_rows = []
    all_shapley_rows = []
    tests = [
        ("same_clothes_A_to_B", [1], [2]),
        ("same_clothes_B_to_A", [2], [1]),
        ("clothes_change_C_to_AB", [3], [1, 2]),
        ("clothes_change_AB_to_C", [1, 2], [3]),
    ]
    for test_name, qcams, gcams in tests:
        rows, vals = run_one(cfg, all_records, test_name, qcams, gcams)
        all_rows += rows
        for k, v in vals.items():
            all_shapley_rows.append({"test": test_name, "feature": k, "shapley_value": v})

    ensure_dir("results")
    save_metrics_csv(all_rows, "results/prcc_camera_stress_results.csv")
    pd.DataFrame(all_shapley_rows).to_csv("results/prcc_camera_stress_shapley_values.csv", index=False)
    print("Saved: results/prcc_camera_stress_results.csv")

if __name__ == "__main__":
    main()
