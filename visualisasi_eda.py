# =====================================================
# UAP PRAKTIKUM PEMBELAJARAN MESIN
# TAHAP 2: VISUALISASI EXPLORATORY DATA ANALYSIS
# Dataset: Flight Delays and Cancellations 2015
# =====================================================

import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# -----------------------------------------------------
# 1. Persiapan folder dan tampilan grafik
# -----------------------------------------------------

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# -----------------------------------------------------
# 2. Visualisasi distribusi keterlambatan penerbangan
# -----------------------------------------------------

delayed = 1_023_498
not_delayed = 4_690_510

data_status = pd.DataFrame({
    "Status Penerbangan": ["Terlambat (>15 mnt)", "Tidak Terlambat (<=15 mnt)"],
    "Jumlah": [delayed, not_delayed],
})

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(
    data=data_status,
    x="Status Penerbangan",
    y="Jumlah",
    hue="Status Penerbangan",
    palette=["#d97706", "#2563eb"],
    legend=False,
    ax=ax,
)

ax.set_ylim(0, max(delayed, not_delayed) * 1.15)
ax.ticklabel_format(style="plain", axis="y")
for container in ax.containers:
    ax.bar_label(container, fmt="{:,.0f}", padding=4)

ax.set_title("Distribusi Status Keterlambatan Penerbangan")
ax.set_xlabel("Status Penerbangan")
ax.set_ylabel("Jumlah Penerbangan")

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "distribusi_keterlambatan.png"), dpi=150)
plt.close(fig)

# -----------------------------------------------------
# 3. Visualisasi persentase keterlambatan
# -----------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 7))
ax.pie(
    [delayed, not_delayed],
    labels=["Terlambat (>15 mnt)", "Tidak Terlambat (<=15 mnt)"],
    autopct="%1.2f%%",
    startangle=90,
    colors=["#d97706", "#2563eb"],
)
ax.set_title("Persentase Status Keterlambatan Penerbangan")

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "persentase_keterlambatan.png"), dpi=150)
plt.close(fig)

# -----------------------------------------------------
# 4. Visualisasi missing values
# -----------------------------------------------------

missing_path = os.path.join(RESULTS_DIR, "missing_values.csv")
missing_df = pd.read_csv(missing_path)

top_missing = missing_df.sort_values(
    by="Jumlah Missing",
    ascending=False,
).head(10)

fig, ax = plt.subplots(figsize=(11, 6))
sns.barplot(
    data=top_missing,
    x="Jumlah Missing",
    y="Kolom",
    hue="Kolom",
    palette="Blues_r",
    legend=False,
    ax=ax,
)

ax.ticklabel_format(style="plain", axis="x")
for container in ax.containers:
    ax.bar_label(container, fmt="{:,.0f}", padding=4)

ax.set_title("10 Kolom dengan Missing Values Tertinggi")
ax.set_xlabel("Jumlah Missing Values")
ax.set_ylabel("Nama Kolom")

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "missing_values_visualisasi.png"), dpi=150)
plt.close(fig)

# -----------------------------------------------------
# 5. Menampilkan hasil visualisasi
# -----------------------------------------------------

print("\n====================================")
print("VISUALISASI EDA BERHASIL DIBUAT!")
print("====================================")
print("1. results/distribusi_keterlambatan.png")
print("2. results/persentase_keterlambatan.png")
print("3. results/missing_values_visualisasi.png")
