import json
import pandas as pd
import matplotlib.pyplot as plt

with open("results/phase1_vlm_pruning.json") as f:
    data = json.load(f)

df = pd.DataFrame(data["summary_rows"])
ratios = df["Pruning_Ratio"].tolist()

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), dpi=160)

# Panel A: Accuracy vs. Sequence Length
l1 = ax[0].plot(ratios, df["Relaxed_Acc (%)"], "o-", color="#e63946", lw=2.4, ms=7, label="Relaxed Acc (%)")
ax[0].set(xlabel="Visual Token Pruning Ratio", ylabel="ChartQA Relaxed Acc (%)", ylim=(15, 78))
ax[0].set_title("A. Accuracy Drop vs. Token Compression", fontweight="bold")
for i, v in enumerate(df["Relaxed_Acc (%)"]):
    ax[0].text(i, v + 2.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#b5172a")

ax0b = ax[0].twinx()
l2 = ax0b.bar(ratios, df["Avg_Seq_Tokens"], width=0.38, color="#457b9d", alpha=0.35, label="Avg Seq Tokens")
ax0b.set(ylabel="Avg Sequence Tokens", ylim=(0, 650))
ax[0].legend(l1 + [l2], ["Relaxed Acc (%)", "Avg Seq Tokens"], loc="upper right", fontsize=8.5)

# Panel B: P50 TTFT & Speedup
cols = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261"]
bars = ax[1].bar(ratios, df["P50_TTFT (ms)"], width=0.5, color=cols, ec="k", lw=0.8)
ax[1].set(xlabel="Visual Token Pruning Ratio", ylabel="P50 TTFT (ms)", ylim=(240, 325))
ax[1].set_title("B. Prefill Latency (TTFT) & Speedup", fontweight="bold")
for b, (_, r) in zip(bars, df.iterrows()):
    h = b.get_height()
    ax[1].text(b.get_x() + b.get_width()/2, h + 1.8, f"{h:.1f}ms\n({r['TTFT_Speedup']})", ha="center", fontsize=8.5, fontweight="bold")

# Panel C: Peak CUDA VRAM
ax[2].plot(ratios, df["Peak_VRAM (GB)"], "s-", color="#2a9d8f", lw=2.4, ms=7)
ax[2].fill_between(range(len(ratios)), 4.18, df["Peak_VRAM (GB)"], color="#2a9d8f", alpha=0.15)
ax[2].set(xlabel="Visual Token Pruning Ratio", ylabel="Peak CUDA VRAM (GB)", ylim=(4.18, 4.35))
ax[2].set_title("C. Peak GPU Memory Footprint", fontweight="bold")
for i, v in enumerate(df["Peak_VRAM (GB)"]):
    ax[2].text(i, v + 0.006, f"{v:.3f} GB", ha="center", fontsize=8.5, fontweight="bold")

plt.tight_layout()
out = "assets/vlm_pruning_benchmark.png"
plt.savefig(out, bbox_inches="tight")
print("Saved:", out)
