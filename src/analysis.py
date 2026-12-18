import pandas as pd
import matplotlib.pyplot as plt
import os

# Load experimental measurements
metrics = pd.read_csv("results/metrics.csv")

# Convert accuracy into percentages
metrics["accuracy_pct"] = metrics["accuracy"] * 100

# Extract baseline accuracy
baseline = metrics[metrics["features"] == 5][
    ["trial", "model", "accuracy"]
]

baseline = baseline.rename(
    columns={"accuracy": "baseline_accuracy"}
)

# Match results with their corresponding baseline
metrics = metrics.merge(
    baseline, on=["trial", "model"]
)

# Calculate accuracy loss
metrics["accuracy_loss_pp"] = (
    metrics["baseline_accuracy"] - metrics["accuracy"]
) * 100

# Calculate statistical measurements
summary = metrics.groupby(
    ["model", "features"],
    as_index=False
).agg(
    accuracy_mean_pct=("accuracy_pct", "mean"),
    accuracy_sd_pp=("accuracy_pct", "std"),
    accuracy_loss_mean_pp=("accuracy_loss_pp", "mean"),
    accuracy_loss_sd_pp=("accuracy_loss_pp", "std"),
    fit_median_ms=("fit_ms", "median"),
    predict_median_ms=("predict_ms", "median")
)

print(summary.to_string(index=False))

# Load distance concentration measurements
distance = pd.read_csv(
    "results/distance_concentration.csv"
)

# Calculate mean and standard deviation
distance_summary = distance.groupby(
    "features", as_index=False
).agg(
    contrast_mean=("relative_contrast", "mean"),
    contrast_sd=("relative_contrast", "std")
)

print(distance_summary.to_string(index=False))

# Save statistical summaries
summary.to_csv(
    "results/summary.csv", index=False
)

distance_summary.to_csv(
    "results/distance_summary.csv",
    index=False
)

# Create figures directory
os.makedirs("figures", exist_ok=True)

# Visualisation 1: Classification accuracy
plt.figure(figsize=(9, 5))

for name, group in summary.groupby("model"):

    group = group.sort_values("features")

    plt.errorbar(
        group["features"],
        group["accuracy_mean_pct"],
        yerr=group["accuracy_sd_pp"],
        marker="o",
        capsize=3,
        label=name
    )

plt.xscale("log")

plt.xticks(
    [5, 10, 20, 50, 100, 200, 500, 1000],
    [5, 10, 20, 50, 100, 200, 500, 1000]
)

plt.xlabel("Number of Features")
plt.ylabel("Mean Accuracy (%)")
plt.title("Classification Accuracy vs Dimensionality")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("figures/accuracy.png", dpi=300)
plt.close()

print("Statistical analysis and accuracy graph completed.")