"""
Script to generate all publication-ready figures for the EverestNER paper:
1. barchart.png: F1-score comparison with 95% Bootstrap Confidence Intervals
2. heatmap2.png: Per-entity F1-score heatmap across 0-shot, 5-shot, and 10-shot
3. trainingtime.png: Latency vs F1 trade-off scatter plot
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

OUTPUT_DIR = Path("assets")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set style
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.8,
    'grid.color': '#E0E0E0',
    'grid.linestyle': '--',
    'grid.linewidth': 0.5,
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
        29.89, 43.83, 33.61
    ]

    margins = [
        1.09, 1.21, 1.41,
        1.97, 1.83, 1.89,
        2.01, 2.31, 2.22,
        1.93, 1.85, 1.84,
        1.97, 1.98, 1.55
    ]

    colors = [
        "#1f77b4", "#2ca02c", "#17becf",
        "#e6550d", "#ff7f0e", "#fdae6b",
        "#b51f1f", "#d62728", "#ff9896",
        "#756bb1", "#9467bd", "#c5b0d5",
        "#6b3e26", "#8c564b", "#c49c94"
    ]

    fig, ax = plt.subplots(figsize=(14, 5.8))
    x = np.arange(len(models))

    bars = ax.bar(x, f1_scores, yerr=margins, capsize=3.5, color=colors, edgecolor='#333333', linewidth=0.8, alpha=0.92)

    ax.set_ylabel("Strict Entity F1-Score (%)")
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=32, ha='right')
    ax.grid(axis='y', alpha=0.7)

    # Annotate values above bars
    for bar, score in zip(bars, f1_scores):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 2.5, f"{score:.1f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    # Draw divider line between encoders and LLMs
    ax.axvline(x=2.5, color='gray', linestyle=':', linewidth=1.5)
    ax.text(1.0, 100.5, "Discriminative Encoders", ha='center', fontsize=11, fontweight='bold', color='#1f77b4', bbox=dict(boxstyle='round,pad=0.3', facecolor='#eef7ff', edgecolor='#1f77b4', alpha=0.85))
    ax.text(8.5, 100.5, "Generative LLM Prompting (0, 5, and 10-Shot)", ha='center', fontsize=11, fontweight='bold', color='#e6550d', bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff5eb', edgecolor='#e6550d', alpha=0.85))

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "barchart.png", dpi=300)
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
        "PERSON\n(N=1173)",
        "LOCATION\n(N=736)",
        "ORGANIZATION\n(N=671)",
        "DATE\n(N=538)",
        "EVENT\n(N=49)",
    ]

    data = np.array([
        [95.2, 87.9, 88.3, 87.8, 54.2],  # XLM-R
        [92.0, 85.7, 82.2, 86.1, 48.6],  # mBERT
        [86.2, 79.6, 74.5, 84.0, 30.3],  # DistilBERT
        [84.3, 69.6, 59.3, 51.6, 29.8],  # Llama 3.3 10s
        [83.3, 71.9, 60.0, 50.1, 31.2],  # Llama 3.3 5s
        [81.4, 67.1, 54.4, 45.0, 34.9],  # Llama 3.3 0s
        [78.4, 61.7, 54.5, 53.5, 35.0],  # GPT-4o-mini 10s
        [72.6, 52.0, 51.1, 47.4, 27.9],  # GPT-4o-mini 5s
        [70.4, 51.7, 35.4, 39.0, 26.2],  # GPT-4o-mini 0s
        [72.7, 64.8, 51.6, 58.3, 20.9],  # Qwen 2.5 10s
        [72.6, 67.7, 54.4, 52.9, 15.6],  # Qwen 2.5 5s
        [69.8, 63.8, 45.7, 49.6,  9.6],  # Qwen 2.5 0s
        [28.2, 42.8, 31.1, 20.5,  9.6],  # Llama 3.1 8B 10s
        [50.2, 52.5, 35.1, 25.7,  4.3],  # Llama 3.1 8B 5s
        [43.2, 40.3, 29.6, 35.8,  2.4],  # Llama 3.1 8B 0s
    ])

    fig, ax = plt.subplots(figsize=(8.2, 9.2))
    sns.heatmap(
        data,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=entities,
        yticklabels=model_labels,
        cbar_kws={'label': 'Entity F1-Score (%)'},
        linewidths=0.5,
        ax=ax,
        vmin=0,
        vmax=100
    )

    ax.set_title("Entity-Specific F1-Scores across Models on EverestNER", pad=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "heatmap2.png", dpi=300)
    print("Saved assets/heatmap2.png")
    plt.close()


# ==========================================
# 3. SCATTER PLOT: Latency vs F1-Score
# ==========================================
def plot_trainingtime():
    # Encoders: Measured batched GPU inference latency in seconds (batch_size=32 on T4) vs F1
    enc_models = ["XLM-RoBERTa", "mBERT", "DistilBERT"]
    enc_latency = [0.00368, 0.00395, 0.00276]
    enc_f1 = [90.01, 86.66, 80.89]

    # LLMs: Inference latency in seconds vs F1
    llm_models = [
        "Llama 3.3 70B (10s)", "Llama 3.3 70B (5s)", "Llama 3.3 70B (0s)",
        "GPT-4o-mini (10s)", "GPT-4o-mini (5s)", "GPT-4o-mini (0s)",
        "Qwen 2.5 72B (10s)", "Qwen 2.5 72B (5s)", "Qwen 2.5 72B (0s)",
        "Llama 3.1 8B (10s)", "Llama 3.1 8B (5s)", "Llama 3.1 8B (0s)"
    ]
    llm_latency = [
        1.40, 1.17, 1.01,
        1.25, 1.18, 1.06,
        1.81, 1.88, 2.22,
        0.45, 5.45, 3.18
    ]
    llm_f1 = [
        68.78, 69.01, 65.87,
        64.54, 58.15, 53.38,
        62.24, 62.27, 56.35,
        29.89, 43.83, 33.61
    ]

    offsets = {
        "Llama 3.3 70B (10s)": (8, -2, 'left'),
        "Llama 3.3 70B (5s)": (0, 9, 'center'),
        "Llama 3.3 70B (0s)": (-8, -2, 'right'),
        "GPT-4o-mini (10s)": (-8, -4, 'right'),
        "GPT-4o-mini (5s)": (-8, -3, 'right'),
        "GPT-4o-mini (0s)": (-8, -4, 'right'),
        "Qwen 2.5 72B (10s)": (8, -9, 'left'),
        "Qwen 2.5 72B (5s)": (8, 5, 'left'),
        "Qwen 2.5 72B (0s)": (8, 4, 'left'),
        "Llama 3.1 8B (10s)": (8, -4, 'left'),
        "Llama 3.1 8B (5s)": (0, 9, 'center'),
        "Llama 3.1 8B (0s)": (0, 9, 'center'),
    }

    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    # Plot Encoders
    ax.scatter(enc_latency, enc_f1, color='#1f77b4', s=160, marker='o', label='Fine-tuned Encoders (Local GPU)', edgecolors='black', zorder=5)
    for name, x, y in zip(enc_models, enc_latency, enc_f1):
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(8, -4), fontweight='bold', color='#1f77b4')

    # Plot LLMs
    ax.scatter(llm_latency, llm_f1, color='#ff7f0e', s=150, marker='^', label='Generative LLMs (0, 5, and 10-Shot API)', edgecolors='black', zorder=5)
    for name, x, y in zip(llm_models, llm_latency, llm_f1):
        dx, dy, align = offsets.get(name, (8, -4, 'left'))
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(dx, dy), ha=align, fontsize=8.5, color='#333333')

    ax.set_xscale('log')
    ax.set_xlabel("Average Inference Latency per Sentence (seconds, log-scale)")
    ax.set_ylabel("Strict Entity F1-Score (%)")
    ax.set_title("Inference Latency vs. F1-Score Trade-off", fontweight='bold', pad=12)
    ax.grid(True, which="both", alpha=0.6)
    ax.set_ylim(22, 98)
    ax.set_xlim(0.0015, 12.0)
    ax.legend(loc='lower left', frameon=True)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "trainingtime.png", dpi=300)
    print("Saved assets/trainingtime.png")
    plt.close()


if __name__ == "__main__":
    plot_barchart()
    plot_heatmap()
    plot_trainingtime()
    print("All 3 publication figures generated successfully!")
