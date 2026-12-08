"""
Script to generate all publication-ready figures for the EverestNER paper:
1. barchart.png: F1-score comparison with 95% Bootstrap Confidence Intervals
2. heatmap2.png: Per-entity F1-score heatmap across 0-shot, 5-shot, and 10-shot
3. trainingtime.png: Latency vs F1 trade-off scatter plot
4. fig4_saturation_curve.png: Few-shot scaling curves across 0, 5, and 10 shots
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

OUTPUT_DIR = Path("assets")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set clean, high-legibility style optimized for single-column IEEE layout
plt.rcParams.update({
    "font.size": 10.5,
    "font.family": "DejaVu Sans",
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 12,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.85,
    "grid.color": "#D8D8D8",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
})


# ==========================================
# 1. BAR CHART: Overall F1 with Error Bars
# ==========================================
def plot_barchart():
    models = [
        "XLM-RoBERTa\n(Fine-tuned)",
        "mBERT\n(Fine-tuned)",
        "DistilBERT\n(Fine-tuned)",
        "Llama 3.3 70B\n(10-shot)",
        "Llama 3.3 70B\n(5-shot)",
        "Llama 3.3 70B\n(0-shot)",
        "GPT-4o-mini\n(10-shot)",
        "GPT-4o-mini\n(5-shot)",
        "GPT-4o-mini\n(0-shot)",
        "Qwen 2.5 72B\n(10-shot)",
        "Qwen 2.5 72B\n(5-shot)",
        "Qwen 2.5 72B\n(0-shot)",
        "Llama 3.1 8B\n(10-shot)",
        "Llama 3.1 8B\n(5-shot)",
        "Llama 3.1 8B\n(0-shot)",
    ]

    f1_scores = [
        90.01, 86.66, 80.89,
        68.78, 69.01, 65.87,
        64.54, 58.15, 53.38,
        62.24, 62.27, 56.35,
        29.89, 43.83, 33.61,
    ]

    margins = [
        1.09, 1.21, 1.41,
        1.97, 1.83, 1.89,
        2.01, 2.31, 2.22,
        1.93, 1.85, 1.84,
        1.97, 1.98, 1.55,
    ]

    colors = [
        "#1f77b4", "#2ca02c", "#17becf",
        "#e6550d", "#ff7f0e", "#fdae6b",
        "#b51f1f", "#d62728", "#ff9896",
        "#756bb1", "#9467bd", "#c5b0d5",
        "#6b3e26", "#8c564b", "#c49c94",
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    x = np.arange(len(models))

    bars = ax.bar(
        x, f1_scores, yerr=margins, capsize=3.0, color=colors,
        edgecolor="#333333", linewidth=0.75, alpha=0.93, width=0.76
    )

    ax.set_ylabel("Strict Entity F1-Score (%)", labelpad=5)
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.65, len(models) - 0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=36, ha="right", fontsize=8.8)
    ax.grid(axis="y", alpha=0.7)

    # Annotate values above bars
    for bar, score, err in zip(bars, f1_scores, margins):
        yval = bar.get_height() + err
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, yval + 1.4,
            f"{score:.1f}", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color="#222222"
        )

    # Divider line and clear paradigm headers
    ax.axvline(x=2.5, color="#666666", linestyle=":", linewidth=1.4)
    ax.text(
        1.0, 103.0, "Discriminative\nEncoders", ha="center", va="center",
        fontsize=9.5, fontweight="bold", color="#1f77b4",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eef7ff", edgecolor="#1f77b4", alpha=0.9)
    )
    ax.text(
        8.5, 103.5, "Generative LLM Prompting (0, 5, and 10-Shot)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="#d94801",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5eb", edgecolor="#d94801", alpha=0.9)
    )

    plt.tight_layout(pad=0.6)
    plt.savefig(OUTPUT_DIR / "barchart.png", dpi=400)
    print("Saved assets/barchart.png")
    plt.close()


# ==========================================
# 2. HEATMAP: Per-Entity Breakdown
# ==========================================
def plot_heatmap():
    model_labels = [
        "XLM-RoBERTa (Fine-tuned)",
        "mBERT (Fine-tuned)",
        "DistilBERT (Fine-tuned)",
        "Llama 3.3 70B (10-shot)",
        "Llama 3.3 70B (5-shot)",
        "Llama 3.3 70B (0-shot)",
        "GPT-4o-mini (10-shot)",
        "GPT-4o-mini (5-shot)",
        "GPT-4o-mini (0-shot)",
        "Qwen 2.5 72B (10-shot)",
        "Qwen 2.5 72B (5-shot)",
        "Qwen 2.5 72B (0-shot)",
        "Llama 3.1 8B (10-shot)",
        "Llama 3.1 8B (5-shot)",
        "Llama 3.1 8B (0-shot)",
    ]

    entities = [
        "PERSON\n(N=1,173)",
        "LOCATION\n(N=736)",
        "ORG\n(N=671)",
        "DATE\n(N=538)",
        "EVENT\n(N=49)",
    ]

    data = np.array([
        [95.2, 87.9, 88.3, 87.8, 54.2],
        [92.0, 85.7, 82.2, 86.1, 48.6],
        [86.2, 79.6, 74.5, 84.0, 30.3],
        [84.3, 69.6, 59.3, 51.6, 29.8],
        [83.3, 71.9, 60.0, 50.1, 31.2],
        [81.4, 67.1, 54.4, 45.0, 34.9],
        [78.4, 61.7, 54.5, 53.5, 35.0],
        [72.6, 52.0, 51.1, 47.4, 27.9],
        [70.4, 51.7, 35.4, 39.0, 26.2],
        [72.7, 64.8, 51.6, 58.3, 20.9],
        [72.6, 67.7, 54.4, 52.9, 15.6],
        [69.8, 63.8, 45.7, 49.6,  9.6],
        [28.2, 42.8, 31.1, 20.5,  9.6],
        [50.2, 52.5, 35.1, 25.7,  4.3],
        [43.2, 40.3, 29.6, 35.8,  2.4],
    ])

    fig, ax = plt.subplots(figsize=(7.6, 7.8))
    hm = sns.heatmap(
        data,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 9.5},
        cmap="YlGnBu",
        xticklabels=entities,
        yticklabels=model_labels,
        cbar_kws={"label": "Entity F1-Score (%)", "pad": 0.03, "shrink": 0.96},
        linewidths=0.6,
        linecolor="white",
        ax=ax,
        vmin=0,
        vmax=100,
    )

    # Add visible frame around colorbar and heatmap so 0-100 scale is attached cleanly
    cbar = hm.collections[0].colorbar
    cbar.outline.set_visible(True)
    cbar.outline.set_edgecolor("#333333")
    cbar.outline.set_linewidth(0.85)
    cbar.ax.tick_params(labelsize=9.5, length=3.5, width=0.8, color="#333333")

    for _, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_edgecolor("#333333")
        spine.set_linewidth(0.85)

    ax.set_title("Entity-Specific F1-Scores (%) on EverestNER", pad=10, fontsize=11.5, fontweight="bold")
    plt.tight_layout(pad=0.6)
    plt.savefig(OUTPUT_DIR / "heatmap2.png", dpi=400)
    print("Saved assets/heatmap2.png")
    plt.close()


# ==========================================
# 3. SCATTER PLOT: Latency vs F1-Score
# ==========================================
def plot_trainingtime():
    enc_models = ["XLM-RoBERTa", "mBERT", "DistilBERT"]
    enc_latency = [0.00368, 0.00395, 0.00276]
    enc_f1 = [90.01, 86.66, 80.89]

    llm_points = [
        # (label, latency_s, f1, xytext_offset, ha, use_leader)
        ("Llama 3.3 70B (5s)",  1.17, 69.01, (-16,  13), "right", True),
        ("Llama 3.3 70B (10s)", 1.40, 68.78, ( 16,  11), "left",  True),
        ("Llama 3.3 70B (0s)",  1.01, 65.87, (-22,   3), "right", True),
        ("GPT-4o-mini (10s)",   1.25, 64.54, (-22, -12), "right", True),
        ("Qwen 2.5 72B (5s)",   1.88, 62.27, ( 18,   8), "left",  True),
        ("Qwen 2.5 72B (10s)",  1.81, 62.24, ( 18, -11), "left",  True),
        ("GPT-4o-mini (5s)",    1.18, 58.15, (-14,  -3), "right", False),
        ("Qwen 2.5 72B (0s)",   2.22, 56.35, ( 10,  -3), "left",  False),
        ("GPT-4o-mini (0s)",    1.06, 53.38, (-14,  -3), "right", False),
        ("Llama 3.1 8B (5s)",   5.45, 43.83, ( -8,  10), "center", False),
        ("Llama 3.1 8B (0s)",   3.18, 33.61, (  0,  10), "center", False),
        ("Llama 3.1 8B (10s)",  0.45, 29.89, ( 10,  -3), "left",  False),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))

    # Plot Encoders
    ax.scatter(
        enc_latency, enc_f1, color="#1f77b4", s=125, marker="o",
        label="Fine-tuned Encoders (Local GPU)", edgecolors="black", linewidths=0.8, zorder=5
    )
    enc_offsets = {
        "XLM-RoBERTa": (9, -3),
        "mBERT": (9, -4),
        "DistilBERT": (9, -4),
    }
    for name, x, y in zip(enc_models, enc_latency, enc_f1):
        dx, dy = enc_offsets[name]
        ax.annotate(
            name, (x, y), textcoords="offset points", xytext=(dx, dy),
            fontweight="bold", fontsize=9.5, color="#1f77b4"
        )

    # Plot LLMs
    llm_lat = [p[1] for p in llm_points]
    llm_f1 = [p[2] for p in llm_points]
    ax.scatter(
        llm_lat, llm_f1, color="#ff7f0e", s=120, marker="^",
        label="Generative LLMs (0, 5, and 10-Shot API)", edgecolors="black", linewidths=0.8, zorder=5
    )
    for name, x, y, (dx, dy), align, leader in llm_points:
        arrow = dict(arrowstyle="-", color="#777777", lw=0.7, shrinkA=0, shrinkB=4) if leader else None
        ax.annotate(
            name, (x, y), textcoords="offset points", xytext=(dx, dy),
            ha=align, va="center", fontsize=8.4, color="#222222", arrowprops=arrow
        )

    ax.set_xscale("log")
    ax.set_xlabel("Average Inference Latency per Sentence (seconds, log-scale)", labelpad=5)
    ax.set_ylabel("Strict Entity F1-Score (%)", labelpad=5)
    ax.set_title("Inference Latency vs. F1-Score Trade-Off", fontweight="bold", pad=10)
    ax.grid(True, which="both", alpha=0.55)
    ax.set_ylim(23, 97)
    ax.set_xlim(0.0016, 16.0)
    ax.legend(loc="lower left", frameon=True, fontsize=9.0)

    plt.tight_layout(pad=0.6)
    plt.savefig(OUTPUT_DIR / "trainingtime.png", dpi=400)
    print("Saved assets/trainingtime.png")
    plt.close()


# ==========================================
# 4. LINE PLOT: Few-Shot Saturation Curves
# ==========================================
def plot_saturation_curve():
    shots = [0, 5, 10]

    series = [
        ("Llama 3.3 70B", [65.87, 69.01, 68.78], [1.89, 1.83, 1.97], "#1f77b4", "o"),
        ("Qwen 2.5 72B",  [56.35, 62.27, 62.24], [1.84, 1.85, 1.93], "#ff7f0e", "s"),
        ("GPT-4o-mini",   [53.38, 58.15, 64.54], [2.22, 2.31, 2.01], "#2ca02c", "^"),
        ("Llama 3.1 8B",  [33.61, 43.83, 29.89], [1.55, 1.98, 1.97], "#d62728", "v"),
    ]

    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    for label, f1, ci, color, marker in series:
        ax.errorbar(
            shots, f1, yerr=ci, label=label, color=color, marker=marker,
            markersize=7.0, linewidth=2.0, capsize=4.0, capthick=1.2
        )

    ax.set_xticks(shots)
    ax.set_xticklabels(["0", "5", "10"])
    ax.set_xlabel("Number of In-Context Examples (Shots)", labelpad=5)
    ax.set_ylabel("Strict Entity F1-Score (%)", labelpad=5)
    ax.set_title("Few-Shot Scaling Curves on EverestNER (N = 2,078)", fontweight="bold", pad=9)
    ax.set_ylim(23, 74)
    ax.set_xlim(-0.5, 10.5)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower center", ncol=2, frameon=True, fontsize=9.5, columnspacing=1.2)

    plt.tight_layout(pad=0.6)
    plt.savefig(OUTPUT_DIR / "fig4_saturation_curve.png", dpi=400)
    print("Saved assets/fig4_saturation_curve.png")
    plt.close()


if __name__ == "__main__":
    plot_barchart()
    plot_heatmap()
    plot_trainingtime()
    plot_saturation_curve()
    print("All 4 publication figures generated successfully!")
