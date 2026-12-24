import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from flask import Flask, render_template, request
from pytorch_tabnet.tab_model import TabNetClassifier

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(ROOT_DIR, "models")
RESULT_DIR = os.path.join(ROOT_DIR, "results")
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")

CAT_COLS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
NUM_COLS = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "FLIGHT_NUMBER",
    "SCHEDULED_DEPARTURE",
    "SCHEDULED_TIME",
    "SCHEDULED_ARRIVAL",
    "DISTANCE",
    "DEP_HOUR",
    "ARR_HOUR",
    "IS_WEEKEND",
]

PRESETS = {
    "aa_lax_jfk": {
        "label": "AA • LAX → JFK (08:30)",
        "airline": "AA",
        "origin": "LAX",
        "dest": "JFK",
        "flight_number": 120,
        "month": 12,
        "day": 20,
        "day_of_week": 5,
        "scheduled_departure": 830,
        "scheduled_arrival": 1645,
        "scheduled_time": 315,
        "distance": 2475,
    },
    "dl_atl_mco": {
        "label": "DL • ATL → MCO (14:15)",
        "airline": "DL",
        "origin": "ATL",
        "dest": "MCO",
        "flight_number": 410,
        "month": 11,
        "day": 25,
        "day_of_week": 3,
        "scheduled_departure": 1415,
        "scheduled_arrival": 1550,
        "scheduled_time": 95,
        "distance": 404,
    },
    "ua_ord_sfo": {
        "label": "UA • ORD → SFO (18:00)",
        "airline": "UA",
        "origin": "ORD",
        "dest": "SFO",
        "flight_number": 705,
        "month": 12,
        "day": 23,
        "day_of_week": 2,
        "scheduled_departure": 1800,
        "scheduled_arrival": 2045,
        "scheduled_time": 285,
        "distance": 1846,
    },
}


class FNNClassifier(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_airlines() -> list[dict]:
    path = os.path.join(DATASET_DIR, "airlines.csv")
    if not os.path.exists(path):
        return [{"code": "AA", "label": "AA - American Airlines"}]
    df = pd.read_csv(path, dtype=str).dropna(subset=["IATA_CODE"])
    df["IATA_CODE"] = df["IATA_CODE"].str.strip().str.upper()
    df["AIRLINE"] = df.get("AIRLINE", df["IATA_CODE"]).fillna(df["IATA_CODE"]).str.strip()
    df = df.drop_duplicates(subset=["IATA_CODE"]).sort_values("IATA_CODE")
    return [{"code": r.IATA_CODE, "label": f"{r.IATA_CODE} - {r.AIRLINE}"} for r in df.itertuples()]


def load_airports() -> list[dict]:
    path = os.path.join(DATASET_DIR, "airports.csv")
    if not os.path.exists(path):
        return [
            {"code": "LAX", "label": "LAX - Los Angeles"},
            {"code": "JFK", "label": "JFK - New York"},
        ]
    df = pd.read_csv(path, dtype=str).dropna(subset=["IATA_CODE"])
    df["IATA_CODE"] = df["IATA_CODE"].str.strip().str.upper()
    city = df["CITY"].fillna("") if "CITY" in df.columns else ""
    name = df["AIRPORT"].fillna("") if "AIRPORT" in df.columns else ""
    df["LABEL"] = (df["IATA_CODE"] + " - " + city.where(city != "", name)).str.strip(" -")
    df = df.drop_duplicates(subset=["IATA_CODE"]).sort_values("IATA_CODE")
    return [{"code": r.IATA_CODE, "label": r.LABEL} for r in df.itertuples()]


AIRLINE_OPTIONS = load_airlines()
AIRPORT_OPTIONS = load_airports()

preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))

fnn = FNNClassifier(len(CAT_COLS) + len(NUM_COLS))
fnn.load_state_dict(torch.load(os.path.join(MODEL_DIR, "fnn_model.pt"), map_location="cpu"))
fnn.eval()

tabnet = TabNetClassifier()
tabnet.load_model(os.path.join(MODEL_DIR, "tabnet_model.zip"))

metrics_path = os.path.join(RESULT_DIR, "model_comparison.json")
metrics = {}
if os.path.exists(metrics_path):
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

app = Flask(
    __name__,
    template_folder="templates",
    static_folder=RESULT_DIR,
    static_url_path="/results",
)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    selected_preset = request.args.get("preset", "aa_lax_jfk")
    default_preset = PRESETS.get(selected_preset, PRESETS["aa_lax_jfk"])

    form_data = {
        "airline": default_preset["airline"],
        "origin": default_preset["origin"],
        "dest": default_preset["dest"],
        "flight_number": default_preset["flight_number"],
        "month": default_preset["month"],
        "day": default_preset["day"],
        "day_of_week": default_preset["day_of_week"],
        "scheduled_departure": default_preset["scheduled_departure"],
        "scheduled_arrival": default_preset["scheduled_arrival"],
        "scheduled_time": default_preset["scheduled_time"],
        "distance": default_preset["distance"],
    }

    if request.method == "POST":
        for key in ["airline", "origin", "dest"]:
            form_data[key] = request.form.get(key, form_data[key]).strip().upper()
        for key in [
            "flight_number",
            "month",
            "day",
            "day_of_week",
            "scheduled_departure",
            "scheduled_arrival",
            "scheduled_time",
            "distance",
        ]:
            form_data[key] = int(request.form.get(key, form_data[key]))

        dep_hour = min(max(int(f"{form_data['scheduled_departure']:04d}"[:2]), 0), 23)
        arr_hour = min(max(int(f"{form_data['scheduled_arrival']:04d}"[:2]), 0), 23)
        is_weekend = 1 if form_data["day_of_week"] in (6, 7) else 0

        row = pd.DataFrame([
            {
                "AIRLINE": form_data["airline"],
                "ORIGIN_AIRPORT": form_data["origin"],
                "DESTINATION_AIRPORT": form_data["dest"],
                "MONTH": form_data["month"],
                "DAY": form_data["day"],
                "DAY_OF_WEEK": form_data["day_of_week"],
                "FLIGHT_NUMBER": form_data["flight_number"],
                "SCHEDULED_DEPARTURE": form_data["scheduled_departure"],
                "SCHEDULED_TIME": form_data["scheduled_time"],
                "SCHEDULED_ARRIVAL": form_data["scheduled_arrival"],
                "DISTANCE": form_data["distance"],
                "DEP_HOUR": dep_hour,
                "ARR_HOUR": arr_hour,
                "IS_WEEKEND": is_weekend,
            }
        ])

        X_inp = preprocessor.transform(row[CAT_COLS + NUM_COLS]).astype(np.float32)
        with torch.no_grad():
            fnn_prob = float(torch.sigmoid(fnn(torch.from_numpy(X_inp))).item())
        tab_prob = float(tabnet.predict_proba(X_inp)[0, 1])

        fnn_thr = metrics.get("fnn", {}).get("threshold", 0.5)
        tab_thr = metrics.get("tabnet", {}).get("threshold", 0.5)

        fnn_pct = round(fnn_prob * 100, 2)
        tab_pct = round(tab_prob * 100, 2)
        fnn_label = "Terlambat" if fnn_prob >= fnn_thr else "Tidak Terlambat"
        tab_label = "Terlambat" if tab_prob >= tab_thr else "Tidak Terlambat"
        higher_model = "FNN" if fnn_pct >= tab_pct else "TabNet"
        max_prob = max(fnn_pct, tab_pct)
        gap_prob = round(abs(fnn_pct - tab_pct), 2)
        consensus = (
            f"Sepakat: {fnn_label}"
            if fnn_label == tab_label
            else "Berbeda keputusan (cek threshold)"
        )

        route_str = f"{form_data['airline']} ({form_data['origin']} → {form_data['dest']})"
        if fnn_label == tab_label:
            if fnn_label == "Terlambat":
                conclusion = (
                    f"Kedua model sepakat rute {route_str} berisiko TERLAMBAT (>15 menit), "
                    f"dengan risiko tertinggi pada {higher_model} ({max_prob}%). "
                    f"Perlu antisipasi jadwal atau buffer waktu."
                )
            else:
                conclusion = (
                    f"Kedua model sepakat rute {route_str} cenderung TEPAT WAKTU, "
                    f"dengan probabilitas tertinggi pada {higher_model} ({max_prob}%)."
                )
        else:
            conclusion = (
                f"Hasil prediksi rute {route_str} berbeda antar-model: "
                f"FNN menyatakan {fnn_label} ({fnn_pct}% vs thr {round(fnn_thr * 100, 1)}%) "
                f"dan TabNet menyatakan {tab_label} ({tab_pct}% vs thr {round(tab_thr * 100, 1)}%). "
                f"Selisih {gap_prob} poin menunjukkan sensitivitas ambang batas pada data imbalanced."
            )

        result = {
            "fnn_prob": fnn_pct,
            "fnn_label": fnn_label,
            "tab_prob": tab_pct,
            "tab_label": tab_label,
            "higher_model": higher_model,
            "max_prob": max_prob,
            "gap_prob": gap_prob,
            "consensus": consensus,
            "conclusion": conclusion,
        }

    return render_template(
        "index.html",
        form=form_data,
        result=result,
        metrics=metrics,
        airlines=AIRLINE_OPTIONS,
        airports=AIRPORT_OPTIONS,
        presets=PRESETS,
        selected_preset=selected_preset,
    )


if __name__ == "__main__":
    app.run(debug=True)
