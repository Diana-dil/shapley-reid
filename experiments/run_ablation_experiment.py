# Feature ablation: evaluates single features and selected coalitions.
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse, itertools
from src.experiment_utils import extract_query_gallery, subset_feature_dict
from src.fusion import ShapleyFusion, WeightedFusion
from src.metrics import evaluate_embeddings
from src.utils import ensure_dir, load_config, load_records_from_config, set_seed
from src.visualize import save_metrics_csv


def equal_weights(names):
    return {n: 1.0 / len(names) for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/prcc_config.yaml")
    ap.add_argument("--all-combinations", action="store_true", help="Evaluate all non-empty feature coalitions")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["project"].get("seed", 42))
    qrec = load_records_from_config(cfg, "query")
    grec = load_records_from_config(cfg, "gallery")
    qf, gf, qids, gids, _, _ = extract_query_gallery(cfg, qrec, grec)
    topk = tuple(cfg["evaluation"].get("topk", [1, 5, 10]))
    names = cfg["features"]["names"]

    coalitions = []
    if args.all_combinations:
        for r in range(1, len(names) + 1):
            coalitions += list(itertools.combinations(names, r))
    else:
        coalitions = [
            ("appearance",), ("geometry",), ("local_upper",), ("local_lower",),
            ("appearance", "geometry"),
            ("appearance", "local_upper"),
            ("appearance", "local_lower"),
            ("appearance", "local_upper", "local_lower"),
            tuple(names),
        ]

    rows = []
    for coal in coalitions:
        qsub = subset_feature_dict(qf, coal)
        gsub = subset_feature_dict(gf, coal)
        fused = WeightedFusion(equal_weights(coal))
        res = evaluate_embeddings(fused.fuse(qsub), fused.fuse(gsub), qids, gids, topk)
        row = {"method": "+".join(coal), "num_features": len(coal), **res}
        rows.append(row)
        print(row)

    # Compare fixed weighted and Shapley all on the same run
    wf = WeightedFusion(cfg["weighted_fusion"])
    res = evaluate_embeddings(wf.fuse(qf), wf.fuse(gf), qids, gids, topk)
    rows.append({"method": "weighted_all_config", "num_features": len(names), **res})
    print(rows[-1])

    sf = ShapleyFusion(names)
    vals = sf.exact_global_shapley(qf, gf, qids, gids, cfg["shapley"].get("max_gallery_negatives", 20))
    alpha = cfg["shapley"].get("alpha", 0.30)
    temp = cfg["shapley"].get("temperature", 0.05)
    qs = sf.fuse_with_global_weights(qf, vals, mode="residual", base_weights=cfg["weighted_fusion"], alpha=alpha, temperature=temp)
    gs = sf.fuse_with_global_weights(gf, vals, mode="residual", base_weights=cfg["weighted_fusion"], alpha=alpha, temperature=temp)
    res = evaluate_embeddings(qs, gs, qids, gids, topk)
    rows.append({"method": "shapley_all_residual", "num_features": len(names), **res})
    print("shapley_values", vals)
    print(rows[-1])

    ensure_dir("results")
    save_metrics_csv(rows, "results/ablation_results.csv")
    print("Saved: results/ablation_results.csv")

if __name__ == "__main__":
    main()
