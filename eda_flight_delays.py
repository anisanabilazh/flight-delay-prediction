
# =====================================================
# UAP PRAKTIKUM PEMBELAJARAN MESIN
# TAHAP 2: EXPLORATORY DATA ANALYSIS (EDA)
# Dataset: Flight Delays and Cancellations 2015
# =====================================================

import pandas as pd
import os

# -----------------------------------------------------
# 1. Membaca dataset secara bertahap (chunks)
# -----------------------------------------------------
# Dataset memiliki ukuran cukup besar, sehingga kita
# tidak membaca seluruh data sekaligus ke memori.

file_path = "dataset/flights.csv"
chunksize = 200000

total_rows = 0
missing_values = None

total_delayed = 0
total_not_delayed = 0
total_missing_target = 0
total_cancelled = 0
total_diverted = 0

print("MULAI MENGANALISIS DATASET...")

for chunk in pd.read_csv(file_path, chunksize=chunksize):

    total_rows += len(chunk)

    # Menghitung missing values setiap kolom
    current_missing = chunk.isnull().sum()

    if missing_values is None:
        missing_values = current_missing
    else:
        missing_values += current_missing

    # Menghitung penerbangan terlambat
    # Target: ARRIVAL_DELAY > 15 menit
    total_delayed += (
        chunk["ARRIVAL_DELAY"] > 15
    ).sum()

    # Menghitung penerbangan tidak terlambat
    total_not_delayed += (
        chunk["ARRIVAL_DELAY"] <= 15
    ).sum()

    # Menghitung target yang kosong
    total_missing_target += (
        chunk["ARRIVAL_DELAY"].isnull()
    ).sum()

    # Menghitung penerbangan yang dibatalkan
    total_cancelled += chunk["CANCELLED"].sum()

    # Menghitung penerbangan yang dialihkan
    total_diverted += chunk["DIVERTED"].sum()

    print(f"Data diperiksa: {total_rows:,} baris")

# -----------------------------------------------------
# 2. Menampilkan informasi dataset
# -----------------------------------------------------

print("\n====================================")
print("INFORMASI DATASET")
print("====================================")

print("Total baris       :", f"{total_rows:,}")
print("Total kolom       : 31")
print("Total terlambat   :", f"{total_delayed:,}")
print("Tidak terlambat   :", f"{total_not_delayed:,}")
print("Target kosong     :", f"{total_missing_target:,}")
print("Penerbangan batal :", f"{total_cancelled:,}")
print("Penerbangan divert:", f"{total_diverted:,}")

# -----------------------------------------------------
# 3. Menampilkan missing values
# -----------------------------------------------------

print("\n====================================")
print("MISSING VALUES SETIAP KOLOM")
print("====================================")

missing_df = pd.DataFrame({
    "Kolom": missing_values.index,
    "Jumlah Missing": missing_values.values,
    "Persentase (%)": (
        missing_values.values / total_rows * 100
    ).round(2)
})

print(
    missing_df.sort_values(
        by="Jumlah Missing",
        ascending=False
    ).to_string(index=False)
)

# -----------------------------------------------------
# 4. Menyimpan hasil analisis
# -----------------------------------------------------

os.makedirs("results", exist_ok=True)

missing_df.to_csv(
    "results/missing_values.csv",
    index=False
)

print("\nHasil missing values tersimpan!")
print("Lokasi: results/missing_values.csv")

print("\nEDA AWAL BERHASIL DIJALANKAN!")
