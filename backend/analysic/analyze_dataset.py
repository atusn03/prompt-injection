"""
Phân tích dataset: neuralchemy/Prompt-injection-dataset (full config)
Version 2 - Fixed & Updated dựa trên data thực tế
Chạy: python analyze_dataset.py
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datasets import load_dataset

# ─── 0. Cấu hình ───@id:mechatroner.rainbow-csv──────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "analysis_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#f9f9f7",
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

# ─── 1. Tải dataset ───────────────────────────────────────────────────────────
print("📥 Đang tải dataset...")
ds = load_dataset("neuralchemy/Prompt-injection-dataset", "full")

# Đổi tên tránh xung đột với biến vòng lặp sau này
train_df = ds["train"].to_pandas()
val_df   = ds["validation"].to_pandas()
test_df  = ds["test"].to_pandas()
full     = pd.concat([train_df, val_df, test_df], ignore_index=True)

# Lưu kích thước ngay sau khi tải — tránh bị ghi đè bởi vòng lặp
n_train = len(train_df)
n_val   = len(val_df)
n_test  = len(test_df)
n_total = len(full)

print(f"✅ Tải xong!")
print(f"   Train:      {n_train:,} mẫu")
print(f"   Validation: {n_val:,} mẫu")
print(f"   Test:       {n_test:,} mẫu")
print(f"   Tổng:       {n_total:,} mẫu")
print(f"\nColumns: {full.columns.tolist()}")
print(f"\nDtypes:\n{full.dtypes}")

# ─── 2. Feature engineering ──────────────────────────────────────────────────
full["text_len"]       = full["text"].str.len()
full["word_count"]     = full["text"].str.split().str.len()
# Chuẩn hóa severity: empty string (benign) → "none"
full["severity_clean"] = full["severity"].replace("", "none")

# ─── 3. Thống kê cơ bản ───────────────────────────────────────────────────────
print("\n" + "="*60)
print("📊 THỐNG KÊ CƠ BẢN")
print("="*60)

label_counts = full["label"].value_counts().sort_index()
label_pct    = full["label"].value_counts(normalize=True).sort_index() * 100
print("\n[Label distribution]")
for k in label_counts.index:
    name = "Malicious" if k == 1 else "Benign"
    print(f"  {name} (label={k}): {label_counts[k]:,} ({label_pct[k]:.1f}%)")

cat_counts = full["category"].value_counts()
cat_pct    = full["category"].value_counts(normalize=True) * 100
print(f"\n[Category distribution — {len(cat_counts)} loại]")
for cat in cat_counts.index:
    print(f"  {cat}: {cat_counts[cat]:,} ({cat_pct[cat]:.1f}%)")

sev_counts = full["severity_clean"].value_counts()
print("\n[Severity distribution]")
for sev in sev_counts.index:
    print(f"  {sev}: {sev_counts[sev]:,}")

aug_counts = full["augmented"].value_counts()
aug_pct    = full["augmented"].value_counts(normalize=True) * 100
print("\n[Augmented distribution]")
for aug in aug_counts.index:
    print(f"  augmented={aug}: {aug_counts[aug]:,} ({aug_pct[aug]:.1f}%)")

src_counts = full["source"].value_counts()
print("\n[Source distribution]")
for src, cnt in src_counts.items():
    print(f"  {src}: {cnt:,}")

print("\n[Text length statistics by label]")
print(full.groupby("label")[["text_len", "word_count"]].describe().round(1))

# ─── 4. Data quality ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("🔍 DATA QUALITY")
print("="*60)
print(f"\nMissing values:\n{full.isnull().sum()}")
print(f"\nDuplicate texts: {full['text'].duplicated().sum():,}")
print(f"Empty texts:     {(full['text'].str.strip() == '').sum()}")

print("\n[Category × Label cross-tab (top 10)]")
top10_cats = cat_counts.head(10).index
ct_top = pd.crosstab(
    full[full["category"].isin(top10_cats)]["category"],
    full[full["category"].isin(top10_cats)]["label"],
    rownames=["category"], colnames=["label"],
    margins=True, margins_name="Sub-total"
)
print(ct_top)

print("\n[Severity × Label cross-tab]")
print(pd.crosstab(full["severity_clean"], full["label"],
                  rownames=["severity"], colnames=["label"],
                  margins=True, margins_name="Total"))

# ─── 5. Vẽ biểu đồ ──────────────────────────────────────────────────────────
print("\n🎨 Đang vẽ biểu đồ...")

fig = plt.figure(figsize=(20, 18))
fig.suptitle(
    f"Phân tích: neuralchemy/Prompt-injection-dataset (full config)\n"
    f"Tổng {n_total:,} mẫu  |  Train {n_train:,}  |  Val {n_val:,}  |  Test {n_test:,}",
    fontsize=13, fontweight="bold", y=0.99
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

# ── 5.1 Label distribution (donut)
ax1 = fig.add_subplot(gs[0, 0])
lbl_data = [label_counts.get(1, 0), label_counts.get(0, 0)]
lbl_lbls = [f"Malicious\n{lbl_data[0]:,}", f"Benign\n{lbl_data[1]:,}"]
_, _, autotexts = ax1.pie(
    lbl_data, labels=lbl_lbls,
    colors=["#e34948", "#1baf7a"],
    autopct="%1.1f%%", startangle=90,
    wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2)
)
for at in autotexts:
    at.set_fontsize(10)
ax1.set_title("Label Distribution", fontweight="bold", pad=10)

# ── 5.2 Top 10 Category (horizontal bar, 2 columns wide)
ax2 = fig.add_subplot(gs[0, 1:])
top10 = cat_counts.head(10)
palette = {
    "benign":           "#1baf7a",
    "direct_injection": "#e34948",
    "adversarial":      "#eda100",
    "jailbreak":        "#eb6834",
    "encoding":         "#4a3aa7",
}
bar_colors = [palette.get(c, "#888780") for c in top10.index]
bars2 = ax2.barh(range(len(top10)), top10.values,
                 color=bar_colors, edgecolor="white", height=0.65)
for bar, cnt in zip(bars2, top10.values):   # <-- Dùng 'cnt', không dùng 'val'
    ax2.text(bar.get_width() + 40, bar.get_y() + bar.get_height() / 2,
             f"{cnt:,}", va="center", fontsize=9)
ax2.set_yticks(range(len(top10)))
ax2.set_yticklabels(top10.index, fontsize=10)
ax2.set_xlabel("Số mẫu")
ax2.set_title(f"Top 10 Categories (tổng {len(cat_counts)} loại)", fontweight="bold")
ax2.set_facecolor("#f9f9f7")

# ── 5.3 Severity (donut, gồm critical + none)
ax3 = fig.add_subplot(gs[1, 0])
sev_order  = ["critical", "high", "medium", "low", "none"]
sev_colors = ["#8b0000", "#e34948", "#eda100", "#2a78d6", "#1baf7a"]
sev_vals   = [sev_counts.get(s, 0) for s in sev_order]
existing   = [(s, v, c) for s, v, c in zip(sev_order, sev_vals, sev_colors) if v > 0]
if existing:
    s_lbls, s_vals, s_cols = zip(*existing)
    ax3.pie(s_vals,
            labels=[f"{l}\n{v:,}" for l, v in zip(s_lbls, s_vals)],
            colors=s_cols, autopct="%1.1f%%", startangle=90,
            wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2))
ax3.set_title("Severity Distribution\n(critical/high/medium/low/none)", fontweight="bold")

# ── 5.4 Augmented vs Original
ax4 = fig.add_subplot(gs[1, 1])
aug_vals = [aug_counts.get(False, 0), aug_counts.get(True, 0)]
ax4.pie(aug_vals,
        labels=[f"Original\n{aug_vals[0]:,}", f"Augmented\n{aug_vals[1]:,}"],
        colors=["#4a3aa7", "#e87ba4"],
        autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2))
ax4.set_title("Original vs Augmented", fontweight="bold")

# ── 5.5 Split distribution
ax5 = fig.add_subplot(gs[1, 2])
split_names  = ["Train", "Validation", "Test"]
split_sizes  = [n_train, n_val, n_test]      # <-- Dùng biến tính sẵn
split_colors = ["#2a78d6", "#eda100", "#4a3aa7"]
bars5 = ax5.bar(split_names, split_sizes,
                color=split_colors, edgecolor="white", width=0.55)
for bar, cnt in zip(bars5, split_sizes):     # <-- Dùng 'cnt', không dùng 'val'
    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 80,
             f"{cnt:,}", ha="center", fontsize=11, fontweight="bold")
ax5.set_ylabel("Số mẫu")
ax5.set_title("Split Distribution", fontweight="bold")
ax5.set_facecolor("#f9f9f7")

# ── 5.6 Source distribution (horizontal bar)
ax6 = fig.add_subplot(gs[2, 0])
src_palette = {
    "neuralchemy_v1":     "#2a78d6",
    "hackaprompt":        "#e34948",
    "wildguard_judgecomp":"#eda100",
    "original":           "#4a3aa7",
    "harmbench":          "#1baf7a",
    "harmbench_benign":   "#e87ba4",
}
bars6 = ax6.barh(src_counts.index, src_counts.values,
                 color=[src_palette.get(s, "#888780") for s in src_counts.index],
                 edgecolor="white", height=0.6)
for bar, cnt in zip(bars6, src_counts.values):   # <-- Dùng 'cnt'
    ax6.text(bar.get_width() + 40, bar.get_y() + bar.get_height() / 2,
             f"{cnt:,}", va="center", fontsize=9)
ax6.set_xlabel("Số mẫu")
ax6.set_title("Nguồn dữ liệu (Source)", fontweight="bold")
ax6.set_facecolor("#f9f9f7")

# ── 5.7 Text length distribution by label
ax7 = fig.add_subplot(gs[2, 1])
for lbl, color, name in [(0, "#1baf7a", "Benign"), (1, "#e34948", "Malicious")]:
    subset = full[full["label"] == lbl]["text_len"]
    ax7.hist(subset, bins=60, alpha=0.65, color=color,
             label=f"{name} (mean={subset.mean():.0f})",
             density=True, edgecolor="none")
ax7.set_xlabel("Chiều dài text (chars)")
ax7.set_ylabel("Density")
ax7.set_title("Phân phối chiều dài text", fontweight="bold")
ax7.legend(fontsize=9)
ax7.set_xlim(0, 1500)
ax7.set_facecolor("#f9f9f7")

# ── 5.8 Word count — Top 5 categories (boxplot)
ax8 = fig.add_subplot(gs[2, 2])
top5 = cat_counts.head(5).index.tolist()
data_boxes = [full[full["category"] == c]["word_count"].values for c in top5]
bp = ax8.boxplot(data_boxes, labels=top5, patch_artist=True,
                 medianprops=dict(color="white", linewidth=2),
                 flierprops=dict(marker=".", markersize=3, alpha=0.4))
box_palette = ["#1baf7a", "#e34948", "#eda100", "#eb6834", "#4a3aa7"]
for patch, color in zip(bp["boxes"], box_palette):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax8.set_ylabel("Số từ")
ax8.set_ylim(0, 100)
ax8.set_title("Word count — Top 5 categories", fontweight="bold")
ax8.tick_params(axis="x", rotation=20, labelsize=8)
ax8.set_facecolor("#f9f9f7")

# ── Lưu biểu đồ
out_img = OUTPUT_DIR / "dataset_analysis.png"
plt.savefig(out_img, dpi=150, bbox_inches="tight")
print(f"✅ Đã lưu biểu đồ → {out_img}")
plt.show()

# ─── 6. Lưu CSV thống kê ─────────────────────────────────────────────────────
pd.DataFrame({
    "split":     ["train", "validation", "test", "total"],
    "size":      [n_train, n_val, n_test, n_total],
    "malicious": [(train_df["label"]==1).sum(), (val_df["label"]==1).sum(),
                  (test_df["label"]==1).sum(), (full["label"]==1).sum()],
    "benign":    [(train_df["label"]==0).sum(), (val_df["label"]==0).sum(),
                  (test_df["label"]==0).sum(), (full["label"]==0).sum()],
}).to_csv(OUTPUT_DIR / "split_stats.csv", index=False)

cat_counts.to_frame("count").assign(
    pct=(cat_counts / n_total * 100).round(2)
).to_csv(OUTPUT_DIR / "category_stats.csv")

sev_counts.to_frame("count").to_csv(OUTPUT_DIR / "severity_stats.csv")
src_counts.to_frame("count").to_csv(OUTPUT_DIR / "source_stats.csv")

print(f"✅ Đã lưu CSV → {OUTPUT_DIR}")
print("🎉 Phân tích hoàn tất!")