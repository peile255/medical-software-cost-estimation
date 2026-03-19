import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Paths
# =========================
BASE_DIR = Path(".")
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"

FOLD_FILE = RESULTS_DIR / "fold_results.csv"
SUMMARY_FILE = RESULTS_DIR / "model_summary.csv"
CONFIG_FILE = RESULTS_DIR / "best_configurations.json"

FIG_DIR.mkdir(exist_ok=True)


# =========================
# Helpers
# =========================
def canonical_model_name(name: str) -> str:
    mapping = {
        "LinearRegression": "Linear Regression",
        "RandomForest": "Random Forest",
        "GradientBoosting": "Gradient Boosting",
        "ManualBP": "BP (manual)",
        "GA_BP_no_XAI": "GA--BP (no XAI)",
        "Proposed_GA_BP": "Proposed GA--BP",
    }
    return mapping.get(name, name)


def config_to_str(cfg: dict) -> str:
    hidden = cfg["hidden_layer_sizes"]
    if isinstance(hidden, list):
        hidden_str = "-".join(str(x) for x in hidden)
    else:
        hidden_str = str(hidden)
    return f"{cfg['activation']} | {hidden_str} | alpha={cfg['alpha']} | lr={cfg['learning_rate_init']}"


def complexity_score(cfg: dict) -> float:
    """
    Match the spirit of your current method section:
    shallow / smaller / smoother configurations are preferred.
    """
    hidden = cfg["hidden_layer_sizes"]
    if not isinstance(hidden, list):
        hidden = list(hidden)

    depth = len(hidden)
    width = sum(hidden)

    score = 0.0
    score += depth * 0.8
    score += width / 20.0
    score += 1.0 if cfg["activation"] == "relu" else 0.2
    score += abs(np.log10(cfg["alpha"]) + 3) * 0.15
    return score


# =========================
# Load data
# =========================
fold_df = pd.read_csv(FOLD_FILE)
summary_df = pd.read_csv(SUMMARY_FILE)

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config_data = json.load(f)

fold_df["model_pretty"] = fold_df["model"].map(canonical_model_name)

# Order for plots
model_order = [
    "Linear Regression",
    "GA--BP (no XAI)",
    "Proposed GA--BP",
    "Gradient Boosting",
    "BP (manual)",
    "Random Forest",
]

# =========================
# Figure 2: MAE boxplot
# =========================
plt.figure(figsize=(11, 6))

box_data = []
labels = []
for name in model_order:
    vals = fold_df.loc[fold_df["model_pretty"] == name, "mae_pct"].values
    if len(vals) > 0:
        box_data.append(vals)
        labels.append(name)

plt.boxplot(box_data, tick_labels=labels, showmeans=True)
plt.ylabel("MAE (%)")
plt.xlabel("Model")
plt.title("Fold-wise MAE distributions under 10-fold cross-validation")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "2.png", dpi=300, bbox_inches="tight")
plt.close()


# =========================
# Prepare GA-family summaries
# =========================
ga_rows = []
for model_entry in config_data:
    model_name = canonical_model_name(model_entry["model_name"])
    for fold_info in model_entry["folds"]:
        cfg = fold_info["best_config"]
        ga_rows.append({
            "model": model_name,
            "fold": fold_info["fold"],
            "config_str": config_to_str(cfg),
            "depth": len(cfg["hidden_layer_sizes"]),
            "neurons": sum(cfg["hidden_layer_sizes"]),
            "activation": cfg["activation"],
            "alpha": cfg["alpha"],
            "learning_rate_init": cfg["learning_rate_init"],
            "complexity_score": complexity_score(cfg),
            "mae_pct": fold_info["objective_components"]["mae_pct"],
        })

ga_df = pd.DataFrame(ga_rows)

# only keep GA-family models that exist in the JSON
ga_model_order = [
    m for m in ["GA--BP (no XAI)", "Proposed GA--BP"]
    if m in ga_df["model"].unique().tolist()
]

# =========================
# Figure 3: GA-family architecture behavior
# =========================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# ---- Panel A: configuration frequency
config_counts = (
    ga_df.groupby(["model", "config_str"])
    .size()
    .reset_index(name="count")
)

# show top configs overall
top_configs = (
    config_counts.groupby("config_str")["count"]
    .sum()
    .sort_values(ascending=False)
    .head(6)
    .index.tolist()
)

plot_rows = []
for m in ga_model_order:
    sub = config_counts[(config_counts["model"] == m) & (config_counts["config_str"].isin(top_configs))]
    for _, r in sub.iterrows():
        plot_rows.append(r)

plot_df = pd.DataFrame(plot_rows)

if not plot_df.empty:
    x = np.arange(len(top_configs))
    width = 0.35 if len(ga_model_order) > 1 else 0.5

    for i, m in enumerate(ga_model_order):
        counts = []
        for cfg in top_configs:
            row = plot_df[(plot_df["model"] == m) & (plot_df["config_str"] == cfg)]
            counts.append(int(row["count"].iloc[0]) if len(row) else 0)
        axes[0].bar(x + (i - (len(ga_model_order)-1)/2)*width, counts, width=width, label=m)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"C{i+1}" for i in range(len(top_configs))])
    axes[0].set_title("Selected configuration frequency")
    axes[0].set_ylabel("Number of folds")
    axes[0].legend(fontsize=8)

# ---- Panel B: fold-level MAE for GA-family
for m in ga_model_order:
    sub = ga_df[ga_df["model"] == m].sort_values("fold")
    axes[1].plot(sub["fold"], sub["mae_pct"], marker="o", label=m)
axes[1].set_title("Fold-wise MAE of retained GA-family models")
axes[1].set_xlabel("Fold")
axes[1].set_ylabel("MAE (%)")
axes[1].set_xticks(range(1, 11))
axes[1].legend(fontsize=8)

# ---- Panel C: complexity score
comp_summary = (
    ga_df.groupby("model")["complexity_score"]
    .mean()
    .reindex(ga_model_order)
)
axes[2].bar(comp_summary.index, comp_summary.values)
axes[2].set_title("Mean structural complexity score")
axes[2].set_ylabel("Complexity score")
axes[2].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(FIG_DIR / "3.png", dpi=300, bbox_inches="tight")
plt.close()


# =========================
# Optional console summary
# =========================
print("Saved figures:")
print(FIG_DIR / "2.png")
print(FIG_DIR / "3.png")

print("\nTop GA-family configurations:")
for i, cfg in enumerate(top_configs, start=1):
    print(f"C{i}: {cfg}")