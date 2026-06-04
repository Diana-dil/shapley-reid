import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def save_shapley_bar(vals, out):
    plt.figure(figsize=(8, 5))
    plt.bar(list(vals.keys()), [vals[k] for k in vals])
    plt.ylabel("Shapley value")
    plt.title("Mean feature contribution")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def save_metrics_csv(rows, out):
    pd.DataFrame(rows).to_csv(out, index=False)
