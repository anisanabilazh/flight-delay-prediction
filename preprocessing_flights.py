import os
import numpy as np
import pandas as pd

INPUT_PATH = os.path.join("dataset", "flights.csv")
OUTPUT_DIR = "data_processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Fitur pra-keberangkatan saja (tanpa kolom aktual pasca-keberangkatan/delay/alasan batal)
FEATURE_COLS = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "AIRLINE",
    "FLIGHT_NUMBER",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
    "SCHEDULED_DEPARTURE",
    "SCHEDULED_TIME",
    "SCHEDULED_ARRIVAL",
    "DISTANCE",
]

USE_COLS = FEATURE_COLS + ["ARRIVAL_DELAY", "CANCELLED", "DIVERTED"]
DTYPE_MAP = {
    "AIRLINE": "string",
    "ORIGIN_AIRPORT": "string",
    "DESTINATION_AIRPORT": "string",
}


def extract_hour(series: pd.Series) -> pd.Series:
    padded = series.fillna(0).astype(np.int64).astype(str).str.zfill(4)
    hour = pd.to_numeric(padded.str[:2], errors="coerce").fillna(0).clip(0, 23)
    return hour.astype(np.int8)


def main() -> None:
    chunks = []
    chunksize = 250_000

    for idx, chunk in enumerate(
        pd.read_csv(
            INPUT_PATH,
            usecols=USE_COLS,
            dtype=DTYPE_MAP,
            chunksize=chunksize,
            low_memory=False,
        ),
        start=1,
    ):
        valid = chunk[
            (chunk["CANCELLED"] == 0)
            & (chunk["DIVERTED"] == 0)
            & (chunk["ARRIVAL_DELAY"].notna())
            & (chunk["SCHEDULED_TIME"].notna())
        ].copy()

        valid["TARGET_DELAYED"] = (valid["ARRIVAL_DELAY"] > 15).astype(np.int8)
        valid["DEP_HOUR"] = extract_hour(valid["SCHEDULED_DEPARTURE"])
        valid["ARR_HOUR"] = extract_hour(valid["SCHEDULED_ARRIVAL"])
        valid["IS_WEEKEND"] = valid["DAY_OF_WEEK"].isin([6, 7]).astype(np.int8)

        # Normalisasi kode bandara agar konsisten (hindari DtypeWarning / kategori ganda)
        valid["ORIGIN_AIRPORT"] = valid["ORIGIN_AIRPORT"].str.strip()
        valid["DESTINATION_AIRPORT"] = valid["DESTINATION_AIRPORT"].str.strip()

        valid = valid.drop(columns=["ARRIVAL_DELAY", "CANCELLED", "DIVERTED"])
        chunks.append(valid)

        if idx % 5 == 0:
            print(f"Chunk {idx} selesai diproses...")

    df_clean = pd.concat(chunks, ignore_index=True)

    # Time-based split agar tidak bocor antarperiode (lebih realistis untuk evaluasi UAP)
    train_df = df_clean[df_clean["MONTH"] <= 9].copy()
    val_df = df_clean[df_clean["MONTH"] == 10].copy()
    test_df = df_clean[df_clean["MONTH"] >= 11].copy()

    # Simpan CSV (tanpa bergantung pada pyarrow) atau ganti ke parquet jika sudah terpasang
    train_df.to_csv(os.path.join(OUTPUT_DIR, "train_flights.csv"), index=False)
    val_df.to_csv(os.path.join(OUTPUT_DIR, "val_flights.csv"), index=False)
    test_df.to_csv(os.path.join(OUTPUT_DIR, "test_flights.csv"), index=False)

    print("\n=== RINGKASAN PREPROCESSING ===")
    for name, part in [("Train (Bulan 1-9)", train_df), ("Val (Bulan 10)", val_df), ("Test (Bulan 11-12)", test_df)]:
        pos_rate = part["TARGET_DELAYED"].mean() * 100
        print(f"{name:20s}: {len(part):9,d} baris | Terlambat: {pos_rate:.2f}%")


if __name__ == "__main__":
    main()
