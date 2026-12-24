
# ==========================================
# CEK DATASET FLIGHT DELAYS
# ==========================================

import os
import pandas as pd

# Lokasi folder dataset
folder = "dataset"

print("=== DAFTAR FILE DATASET ===")

for file in os.listdir(folder):
    path = os.path.join(folder, file)

    if os.path.isfile(path):
        ukuran = os.path.getsize(path) / (1024 * 1024)
        print(f"{file} - {ukuran:.2f} MB")

# Membaca dataset utama
file_path = os.path.join(folder, "flights.csv")

if os.path.exists(file_path):
    print("\nDataset flights.csv ditemukan!")

    df = pd.read_csv(file_path, nrows=5)

    print("\n=== 5 DATA PERTAMA ===")
    print(df)

    print("\n=== NAMA KOLOM ===")
    print(df.columns.tolist())

else:
    print("File flights.csv belum ditemukan!")
