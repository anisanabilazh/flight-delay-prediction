from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
DATASET_DIR = BASE_DIR / "dataset"

st.set_page_config(
    page_title="Flight Delay Prediction — UAP",
    page_icon="✈️",
    layout="wide",
)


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

    def forward(self, x):
        return self.net(x)


@st.cache_resource
def load_preprocessor():
    path = MODELS_DIR / "preprocessor.joblib"
    return joblib.load(path) if path.exists() else None


@st.cache_resource
def load_fnn_model(in_features: int):
    path = MODELS_DIR / "fnn_model.pt"
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, nn.Module):
        model = checkpoint
    else:
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model = FNNClassifier(in_features)
        model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


@st.cache_resource
def load_tabnet_model():
    path = MODELS_DIR / "tabnet_model.zip"
    if not path.exists():
        return None
    try:
        from pytorch_tabnet.tab_model import TabNetClassifier

        model = TabNetClassifier()
        model.load_model(str(path))
        return model
    except Exception:
        return None


@st.cache_data
def load_csv_safe(path: Path):
    return pd.read_csv(path) if path.exists() else None


st.title("✈️ Flight Delay Prediction (FNN & TabNet)")
st.caption("UAP Praktikum Pembelajaran Mesin — Anisa Nabila (202310370311435)")

tab_pred, tab_eval, tab_eda = st.tabs(["Prediksi", "Hasil Evaluasi", "EDA"])

with tab_pred:
    airlines_df = load_csv_safe(DATASET_DIR / "airlines.csv")
    airports_df = load_csv_safe(DATASET_DIR / "airports.csv")

    airline_options = (
        airlines_df.iloc[:, 0].astype(str).tolist()
        if airlines_df is not None and not airlines_df.empty
        else ["AA", "DL", "UA", "WN"]
    )
    airport_options = (
        airports_df.iloc[:, 0].astype(str).tolist()
        if airports_df is not None and not airports_df.empty
        else ["ATL", "DFW", "LAX", "ORD", "JFK"]
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        airline = st.selectbox("AIRLINE", airline_options)
        origin = st.selectbox("ORIGIN_AIRPORT", airport_options, index=0)
        dest = st.selectbox(
            "DESTINATION_AIRPORT",
            airport_options,
            index=min(1, len(airport_options) - 1),
        )
        flight_number = st.number_input("FLIGHT_NUMBER", min_value=1, max_value=9999, value=120)
    with col2:
        month = st.slider("MONTH", 1, 12, 11)
        day = st.slider("DAY", 1, 31, 15)
        day_of_week = st.slider("DAY_OF_WEEK (1=Senin, 7=Minggu)", 1, 7, 5)
        is_weekend = 1 if day_of_week in (6, 7) else 0
        st.metric("IS_WEEKEND", is_weekend)
    with col3:
        dep_hour = st.slider("DEP_HOUR", 0, 23, 18)
        arr_hour = st.slider("ARR_HOUR", 0, 23, 20)
        scheduled_departure = dep_hour * 100
        scheduled_arrival = arr_hour * 100
        scheduled_time = st.number_input("SCHEDULED_TIME (menit)", min_value=15, max_value=1200, value=150)
        distance = st.number_input("DISTANCE (mil)", min_value=30, max_value=6000, value=1050)

    threshold_fnn = st.slider("Threshold FNN", 0.05, 0.90, 0.34, 0.01)
    threshold_tabnet = st.slider("Threshold TabNet", 0.05, 0.90, 0.20, 0.01)

    if st.button("Jalankan Prediksi", type="primary"):
        row = pd.DataFrame(
            [
                {
                    "AIRLINE": airline,
                    "ORIGIN_AIRPORT": origin,
                    "DESTINATION_AIRPORT": dest,
                    "MONTH": month,
                    "DAY": day,
                    "DAY_OF_WEEK": day_of_week,
                    "FLIGHT_NUMBER": flight_number,
                    "SCHEDULED_DEPARTURE": scheduled_departure,
                    "SCHEDULED_TIME": scheduled_time,
                    "SCHEDULED_ARRIVAL": scheduled_arrival,
                    "DISTANCE": distance,
                    "DEP_HOUR": dep_hour,
                    "ARR_HOUR": arr_hour,
                    "IS_WEEKEND": is_weekend,
                }
            ]
        )

        preprocessor = load_preprocessor()
        if preprocessor is None:
            st.error("File `models/preprocessor.joblib` tidak ditemukan di repository.")
        else:
            try:
                X_proc = preprocessor.transform(row)
                if hasattr(X_proc, "toarray"):
                    X_proc = X_proc.toarray()
                X_arr = np.asarray(X_proc, dtype=np.float32)

                c_fnn, c_tab = st.columns(2)

                fnn_model = load_fnn_model(X_arr.shape[1])
                with c_fnn:
                    st.subheader("FNN (PyTorch)")
                    if fnn_model is None:
                        st.warning("Model FNN belum dapat dimuat.")
                    else:
                        with torch.no_grad():
                            logits = fnn_model(torch.from_numpy(X_arr)).squeeze()
                            prob_fnn = float(torch.sigmoid(logits).item())
                        pred_fnn = int(prob_fnn >= threshold_fnn)
                        st.metric("Probabilitas Delay", f"{prob_fnn:.4f}")
                        st.write("Status:", "🔴 Terlambat (>15m)" if pred_fnn else "🟢 Tepat Waktu")

                tabnet_model = load_tabnet_model()
                with c_tab:
                    st.subheader("TabNet")
                    if tabnet_model is None:
                        st.warning("Model TabNet belum dapat dimuat di runtime ini.")
                    else:
                        probs = tabnet_model.predict_proba(X_arr)
                        prob_tab = float(probs[0, 1]) if probs.ndim == 2 and probs.shape[1] > 1 else float(probs.ravel()[0])
                        pred_tab = int(prob_tab >= threshold_tabnet)
                        st.metric("Probabilitas Delay", f"{prob_tab:.4f}")
                        st.write("Status:", "🔴 Terlambat (>15m)" if pred_tab else "🟢 Tepat Waktu")
            except Exception as exc:
                st.error(f"Gagal melakukan inferensi: {exc}")

with tab_eval:
    comp_path = RESULTS_DIR / "model_comparison.json"
    if comp_path.exists():
        st.json(json.loads(comp_path.read_text(encoding="utf-8")))
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {"Model": "FNN", "Threshold": 0.34, "Precision": 0.1983, "Recall": 0.7465, "F1": 0.3133, "ROC-AUC": 0.5801, "PR-AUC": 0.2079},
                    {"Model": "TabNet", "Threshold": 0.20, "Precision": 0.1856, "Recall": 0.0488, "F1": 0.0772, "ROC-AUC": 0.5178, "PR-AUC": 0.1795},
                ]
            ),
            use_container_width=True,
        )

with tab_eda:
    for img_name in [
        "persentase_keterlambatan.png",
        "distribusi_keterlambatan.png",
        "missing_values_visualisasi.png",
    ]:
        img_path = RESULTS_DIR / img_name
        if img_path.exists():
            st.image(str(img_path), caption=img_name, use_container_width=True)
