
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # type: ignore[reportMissingModuleSource]


# ==========================================================
# 1. Load actual V3 experimental results
# ==========================================================

root = Path("results/phase1/comparison_pilot_v3")

reports = list(root.rglob("comparison.json"))

if not reports:
    raise FileNotFoundError("No V3 comparison.json found.")

report_path = max(
    reports,
    key=lambda p: p.stat().st_mtime
)

with report_path.open(encoding="utf-8") as f:
    report = json.load(f)

results = report["results"]

output = report_path.parent / "figures"
output.mkdir(parents=True, exist_ok=True)

print("Loaded:", report_path)

architectures = [
    "No-memory",
    "Full-history",
    "Mem0",
    "TriGate-R",
    "TriGate-W",
    "TriGate-W-Key"
]

labels = [
    "No Memory",
    "Full History",
    "Mem0",
    "TriGate-R",
    "TriGate-W",
    "TriGate-W-Key"
]

colors = [
    "#94A3B8",
    "#64748B",
    "#E69F00",
    "#56B4E9",
    "#0072B2",
    "#009E73"
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "figure.dpi": 150,
    "pdf.fonttype": 42
})


def save_figure(fig, name):
    fig.tight_layout()

    fig.savefig(
        output / f"{name}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        output / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def format_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


# ==========================================================
# FIGURE 1: Parameter grounding accuracy
# ==========================================================

accuracy = [
    results[a]["parameter_accuracy"] * 100
    for a in architectures
]

fig, ax = plt.subplots(figsize=(8, 4.5))

bars = ax.bar(
    labels,
    accuracy,
    color=colors,
    edgecolor="black",
    linewidth=0.5
)

ax.bar_label(bars, fmt="%.1f%%", padding=4)

ax.set_ylabel("Parameter Accuracy (%)")
ax.set_ylim(0, 115)
ax.tick_params(axis="x", rotation=20)

format_axes(ax)

save_figure(fig, "parameter_accuracy")


# ==========================================================
# FIGURE 2: Precision, Recall and F1-score
# ==========================================================

precision = [
    results[a]["parameter_precision"]
    for a in architectures
]

recall = [
    results[a]["parameter_recall"]
    for a in architectures
]

f1 = [
    results[a]["parameter_f1"]
    for a in architectures
]

x = np.arange(len(labels))
width = 0.25

fig, ax = plt.subplots(figsize=(9, 4.5))

ax.bar(
    x - width, precision, width,
    label="Precision", color="#0072B2"
)

ax.bar(
    x, recall, width,
    label="Recall", color="#E69F00"
)

ax.bar(
    x + width, f1, width,
    label="F1-score", color="#009E73"
)

ax.set_ylabel("Score")
ax.set_ylim(0, 1.15)
ax.set_xticks(x, labels, rotation=20)
ax.legend(ncol=3, loc="upper left")

format_axes(ax)

save_figure(fig, "precision_recall_f1")


# ==========================================================
# FIGURE 3: Computational latency
# ==========================================================

query_latency = [
    results[a]["query_ms"] / 1000
    for a in architectures
]

total_latency = [
    results[a]["ingestion_plus_query_ms"] / 1000
    for a in architectures
]

width = 0.35

fig, ax = plt.subplots(figsize=(9, 4.8))

b1 = ax.bar(
    x - width / 2,
    query_latency,
    width,
    label="Query",
    color="#56B4E9"
)

b2 = ax.bar(
    x + width / 2,
    total_latency,
    width,
    label="Ingestion + Query",
    color="#0072B2"
)

ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=8)
ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=8)

ax.set_ylabel("Latency (seconds)")
ax.set_xticks(x, labels, rotation=20)
ax.set_ylim(0, max(total_latency) * 1.2)
ax.legend()

format_axes(ax)

save_figure(fig, "latency_comparison")


# ==========================================================
# FIGURE 4: Final-reader input token consumption
# ==========================================================

tokens = [
    results[a]["reader_input_tokens"]
    for a in architectures
]

fig, ax = plt.subplots(figsize=(8, 4.5))

bars = ax.bar(
    labels,
    tokens,
    color=colors,
    edgecolor="black",
    linewidth=0.5
)

ax.bar_label(bars, padding=4)

ax.set_ylabel("Final-Reader Input Tokens")
ax.set_ylim(0, max(tokens) * 1.2)
ax.tick_params(axis="x", rotation=20)

format_axes(ax)

save_figure(fig, "reader_token_comparison")


# ==========================================================
# FIGURE 5: Original vs modified Input Gate
# ==========================================================

def get_admission_scores(architecture):
    scores = {}

    for audit in results[architecture]["audits"]:
        for decision in audit["gate_decisions"]:

            if (
                decision["gate"] == "IG"
                and decision["score"] is not None
                and decision["key"] not in scores
            ):
                scores[decision["key"]] = decision["score"]

    return scores


original = get_admission_scores("TriGate-W")
modified = get_admission_scores("TriGate-W-Key")

keys = ["destination", "travelers", "cabin_class"]

original_scores = [original[k] for k in keys]
modified_scores = [modified[k] for k in keys]

x_gate = np.arange(len(keys))

fig, ax = plt.subplots(figsize=(7, 4.5))

b1 = ax.bar(
    x_gate - width / 2,
    original_scores,
    width,
    label="Scope-based novelty",
    color="#D55E00"
)

b2 = ax.bar(
    x_gate + width / 2,
    modified_scores,
    width,
    label="Key-conditioned novelty",
    color="#009E73"
)

threshold = results["TriGate-W"]["config"]["theta_I"]

ax.axhline(
    threshold,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label=f"Admission threshold ({threshold})"
)

ax.bar_label(b1, fmt="%.3f", padding=3)
ax.bar_label(b2, fmt="%.3f", padding=3)

ax.set_xticks(
    x_gate,
    ["Destination", "Travelers", "Cabin Class"]
)

ax.set_ylabel("Input Gate Score")
ax.set_ylim(0, 1.15)
ax.legend(loc="upper center", fontsize=9)

format_axes(ax)

save_figure(fig, "input_gate_novelty")


# ==========================================================
# FIGURE 6: Accuracy-Latency trade-off
# ==========================================================

fig, ax = plt.subplots(figsize=(8, 5))

for i, architecture in enumerate(architectures):

    ax.scatter(
        total_latency[i],
        accuracy[i],
        color=colors[i],
        s=90,
        edgecolor="black",
        linewidth=0.5
    )

    ax.annotate(
        labels[i],
        (total_latency[i], accuracy[i]),
        xytext=(5, -15 if i == 5 else 8),
        textcoords="offset points",
        fontsize=9
    )

ax.set_xlabel("Ingestion + Query Latency (seconds)")
ax.set_ylabel("Parameter Accuracy (%)")
ax.set_ylim(-5, 115)
ax.set_xlim(0, max(total_latency) * 1.25)

format_axes(ax)

save_figure(fig, "accuracy_latency_tradeoff")


# ==========================================================
# Generate CSV and LaTeX results tables
# ==========================================================

rows = []

for architecture, label in zip(architectures, labels):

    r = results[architecture]

    rows.append({
        "Architecture": label,
        "Accuracy": r["parameter_accuracy"],
        "Precision": r["parameter_precision"],
        "Recall": r["parameter_recall"],
        "F1": r["parameter_f1"],
        "Exact Match": "Yes" if r["exact_match"] else "No",
        "Reader Tokens": r["reader_input_tokens"],
        "Retrieval (ms)": r["retrieval_ms"],
        "Query (s)": r["query_ms"] / 1000,
        "Total (s)": r["ingestion_plus_query_ms"] / 1000
    })

df = pd.DataFrame(rows)

df.to_csv(
    output / "comparison_table.csv",
    index=False
)

accuracy_columns = [
    "Architecture",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Exact Match"
]

efficiency_columns = [
    "Architecture",
    "Reader Tokens",
    "Retrieval (ms)",
    "Query (s)",
    "Total (s)"
]

(output / "accuracy_table.tex").write_text(
    df[accuracy_columns].to_latex(
        index=False,
        float_format="%.3f",
        escape=True
    ),
    encoding="utf-8"
)

(output / "efficiency_table.tex").write_text(
    df[efficiency_columns].to_latex(
        index=False,
        float_format="%.3f",
        escape=True
    ),
    encoding="utf-8"
)

print("\nExperimental Results:")
print(df.to_string(index=False))

print("\nAll figures and tables saved to:")
print(output.resolve())
