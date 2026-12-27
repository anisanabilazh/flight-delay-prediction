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
    page_title="Flight Delay Analytics",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #f4f6fb;
            color: #0f172a;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1b2240 0%, #141931 100%);
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        .brand-box {
            padding: 6px 4px 18px 4px;
            border-bottom: 1px solid rgba(255,255,255,0.12);
            margin-bottom: 14px;
        }
        .brand-title {
            font-size: 16px;
            font-weight: 800;
            letter-spacing: 0.4px;
            color: #ffffff;
        }
        .brand-sub {
            font-size: 11px;
            color: #94a3b8;
        }
        .top-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .pill-badge {
            display: inline-block;
            background: #eef2ff;
            color: #3730a3;
            border: 1px solid #c7d2fe;
            border-radius: 999px;
            padding: 5px 12px;
            font-size: 12px;
            font-weight: 600;
            margin-left: 6px;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 16px 18px;
            height: 100%;
        }
        .kpi-label {
            font-size: 11px;
            font-weight: 700;
            color: #64748b;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }
        .kpi-value {
            font-size: 26px;
            font-weight: 800;
            color: #0f172a;
            margin: 4px 0;
        }
        .kpi-meta {
            font-size: 12px;
            color: #475569;
        }
        .result-bar {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 14px 18px;
            margin-top: 14px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        }
        .risk-pill {
            background: #fee2e2;
            color: #991b1b;
            font-weight: 700;
            font-size: 12px;
            padding: 6px 12px;
            border-radius: 999px;
        }
        .diff-pill {
            background: #f1f5f9;
            color: #334155;
            font-size: 12px;
            padding: 6px 12px;
            border-radius: 999px;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #4f46e5 0%, #6366f1 100%);
            border: none;
            border-radius: 12px;
            padding: 12px 18px;
            font-weight: 700;
            width: 100%;
        }
    </style>
    """,
    unsafe_allow_html=True,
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
def load_comparison():
    path = RESULTS_DIR / "model_comparison.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_lookup_map(csv_path: Path, fallback: dict[str, str]) -> dict[str, str]:
    if not csv_path.exists():
        return fallback
    df = pd.read_csv(csv_path)
    if df.empty:
        return fallback

    cols_upper = {c.upper(): c for c in df.columns}
    code_col = cols_upper.get("IATA_CODE") or cols_upper.get("CODE") or df.columns[0]
    name_col = (
        cols_upper.get("AIRLINE")
        or cols_upper.get("AIRPORT")
        or cols_upper.get("NAME")
        or (df.columns[1] if len(df.columns) > 1 else df.columns[0])
    )

    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        code = str(row[code_col]).strip()
        name = str(row[name_col]).strip()
        if code and code.lower() != "nan":
            mapping[code] = f"{code} - {name}" if name and name.lower() != "nan" and name != code else code
    return mapping if mapping else fallback


AIRLINE_FALLBACK = {
    "AA": "AA - American Airlines Inc.",
    "DL": "DL - Delta Air Lines Inc.",
    "UA": "UA - United Air Lines Inc.",
    "WN": "WN - Southwest Airlines Co.",
    "AS": "AS - Alaska Airlines Inc.",
    "B6": "B6 - JetBlue Airways",
}

AIRPORT_FALLBACK = {
    "LAX": "LAX - Los Angeles",
    "JFK": "JFK - New York",
    "ATL": "ATL - Atlanta",
    "MCO": "MCO - Orlando",
    "ORD": "ORD - Chicago",
    "SFO": "SFO - San Francisco",
    "DFW": "DFW - Dallas/Fort Worth",
    "ABE": "ABE - Allentown",
    "ABI": "ABI - Abilene",
}

PRESETS = {
    "AA • LAX → JFK (08:30)": {
        "airline": "AA",
        "origin": "LAX",
        "dest": "JFK",
        "flight_number": 120,
        "month": 12,
        "day": 20,
        "day_of_week": 5,
        "dep_hhmm": 830,
        "arr_hhmm": 1645,
        "scheduled_time": 315,
        "distance": 2475,
    },
    "DL • ATL → MCO (14:15)": {
        "airline": "DL",
        "origin": "ATL",
        "dest": "MCO",
        "flight_number": 412,
        "month": 11,
        "day": 15,
        "day_of_week": 3,
        "dep_hhmm": 1415,
        "arr_hhmm": 1550,
        "scheduled_time": 95,
        "distance": 404,
    },
    "UA • ORD → SFO (18:00)": {
        "airline": "UA",
        "origin": "ORD",
        "dest": "SFO",
        "flight_number": 785,
        "month": 7,
        "day": 4,
        "day_of_week": 6,
        "dep_hhmm": 1800,
        "arr_hhmm": 2045,
        "scheduled_time": 285,
        "distance": 1846,
    },
}

for k, v in PRESETS["AA • LAX → JFK (08:30)"].items():
    st.session_state.setdefault(f"fd_{k}", v)


def apply_preset(name: str):
    for k, v in PRESETS[name].items():
        st.session_state[f"fd_{k}"] = v


airlines_map = load_lookup_map(DATASET_DIR / "airlines.csv", AIRLINE_FALLBACK)
airports_map = load_lookup_map(DATASET_DIR / "airports.csv", AIRPORT_FALLBACK)

airline_codes = list(airlines_map.keys())
airport_codes = list(airports_map.keys())

for code in ("AA", "DL", "UA"):
    if code not in airline_codes:
        airline_codes.insert(0, code)
for code in ("LAX", "JFK", "ATL", "MCO", "ORD", "SFO"):
    if code not in airport_codes:
        airport_codes.insert(0, code)

with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-title">✈️ FLIGHT PREDICT</div>
            <div class="brand-sub">UAP Machine Learning • UMM</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    menu = st.radio(
        "Navigasi",
        ["Dashboard", "Prediksi Jadwal", "Evaluasi Model", "Eksplorasi Data"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Anisa Nabila • 202310370311435")
    st.caption("Informatics UMM")

comp = load_comparison()
fnn_f1 = comp["fnn"]["f1"] if isinstance(comp, dict) and "fnn" in comp else 0.3133
tabnet_prauc = comp["tabnet"]["pr_auc"] if isinstance(comp, dict) and "tabnet" in comp else 0.1795

st.markdown(
    """
    <div class="top-card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
        <div>
            <h2 style="margin:0; font-size:28px; font-weight:800;">Flight Delay Analytics</h2>
            <div style="color:#64748b; font-size:14px;">Prediksi Keterlambatan Penerbangan Menggunakan FNN &amp; TabNet</div>
        </div>
        <div>
            <span class="pill-badge">5.8M Flight Data (US DOT)</span>
            <span class="pill-badge">PyTorch &amp; TabNet</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown('<div class="kpi-card"><div class="kpi-label">Total Dataset</div><div class="kpi-value">5.819.079</div><div class="kpi-meta">31 Kolom Tabular</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown('<div class="kpi-card"><div class="kpi-label">Delay Rate</div><div class="kpi-value">17.92%</div><div class="kpi-meta">1.023.498 Penerbangan</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">FNN F1-Score</div><div class="kpi-value">{fnn_f1:.4f}</div><div class="kpi-meta">Threshold: 0.34</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">TabNet PR-AUC</div><div class="kpi-value">{tabnet_prauc:.4f}</div><div class="kpi-meta">Attention-based</div></div>', unsafe_allow_html=True)

st.write("")

if menu in ("Dashboard", "Prediksi Jadwal"):
    st.markdown(
        """
        <div class="top-card" style="padding:16px 20px; margin-bottom:10px;">
            <div style="font-weight:700; font-size:16px;">⚡ Prediksi Interaktif Jadwal Penerbangan</div>
            <div style="color:#64748b; font-size:13px;">Pilih preset rute atau sesuaikan dropdown jadwal pra-keberangkatan</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    p_cols = st.columns(len(PRESETS))
    for col, preset_name in zip(p_cols, PRESETS.keys()):
        with col:
            st.button(preset_name, key=f"preset_{preset_name}", on_click=apply_preset, args=(preset_name,), width="stretch")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        airline = st.selectbox(
            "MASKAPAI (AIRLINE)",
            airline_codes,
            format_func=lambda c: airlines_map.get(c, c),
            key="fd_airline",
        )
        month = st.selectbox("BULAN (1-12)", list(range(1, 13)), key="fd_month")
        distance = st.number_input("JARAK PENERBANGAN (MIL)", min_value=30, max_value=6000, key="fd_distance")
    with c2:
        origin = st.selectbox(
            "BANDARA ASAL (ORIGIN)",
            airport_codes,
            format_func=lambda c: airports_map.get(c, c),
            key="fd_origin",
        )
        day = st.selectbox("HARI (1-31)", list(range(1, 32)), key="fd_day")
    with c3:
        dest = st.selectbox(
            "BANDARA TUJUAN (DESTINATION)",
            airport_codes,
            format_func=lambda c: airports_map.get(c, c),
            key="fd_dest",
        )
        day_of_week = st.selectbox(
            "HARI DALAM SEMINGGU",
            list(range(1, 8)),
            format_func=lambda d: f"{d} - {['Senin','Selasa','Rabu','Kamis','Jumat','Sabtu','Minggu'][d-1]}",
            key="fd_day_of_week",
        )
    with c4:
        flight_number = st.number_input("NOMOR PENERBANGAN", min_value=1, max_value=9999, key="fd_flight_number")
        dep_hhmm = st.number_input("JADWAL DEPARTURE (HHMM)", min_value=0, max_value=2359, key="fd_dep_hhmm")

    t1, t2, t3 = st.columns(3)
    with t1:
        arr_hhmm = st.number_input("JADWAL ARRIVAL (HHMM)", min_value=0, max_value=2359, key="fd_arr_hhmm")
    with t2:
        scheduled_time = st.number_input("DURASI (MENIT)", min_value=15, max_value=1200, key="fd_scheduled_time")
    with t3:
        threshold_fnn = st.slider("Threshold FNN", 0.05, 0.90, 0.34, 0.01)

    if st.button("✈️ Analisis & Prediksi Keterlambatan", type="primary"):
        dep_hour = int(dep_hhmm) // 100
        arr_hour = int(arr_hhmm) // 100
        is_weekend = 1 if int(day_of_week) in (6, 7) else 0

        row = pd.DataFrame(
            [
                {
                    "AIRLINE": airline,
                    "ORIGIN_AIRPORT": origin,
                    "DESTINATION_AIRPORT": dest,
                    "MONTH": int(month),
                    "DAY": int(day),
                    "DAY_OF_WEEK": int(day_of_week),
                    "FLIGHT_NUMBER": int(flight_number),
                    "SCHEDULED_DEPARTURE": int(dep_hhmm),
                    "SCHEDULED_TIME": int(scheduled_time),
                    "SCHEDULED_ARRIVAL": int(arr_hhmm),
                    "DISTANCE": int(distance),
                    "DEP_HOUR": dep_hour,
                    "ARR_HOUR": arr_hour,
                    "IS_WEEKEND": is_weekend,
                }
            ]
        )

        preprocessor = load_preprocessor()
        if preprocessor is None:
            st.error("File `models/preprocessor.joblib` tidak ditemukan.")
        else:
            try:
                X_proc = preprocessor.transform(row)
                if hasattr(X_proc, "toarray"):
                    X_proc = X_proc.toarray()
                X_arr = np.asarray(X_proc, dtype=np.float32)

                fnn_model = load_fnn_model(X_arr.shape[1])
                prob_fnn = None
                if fnn_model is not None:
                    with torch.no_grad():
                        logits = fnn_model(torch.from_numpy(X_arr)).squeeze()
                        prob_fnn = float(torch.sigmoid(logits).item())

                tabnet_model = load_tabnet_model()
                prob_tab = None
                if tabnet_model is not None:
                    probs = tabnet_model.predict_proba(X_arr)
                    prob_tab = float(probs[0, 1]) if probs.ndim == 2 and probs.shape[1] > 1 else float(probs.ravel()[0])

                r1, r2 = st.columns(2)
                with r1:
                    st.metric("Probabilitas Delay — FNN", f"{prob_fnn*100:.2f}%" if prob_fnn is not None else "N/A")
                with r2:
                    st.metric("Probabilitas Delay — TabNet", f"{prob_tab*100:.2f}%" if prob_tab is not None else "N/A")

                if prob_fnn is not None and prob_tab is not None:
                    top_model = "FNN" if prob_fnn >= prob_tab else "TabNet"
                    top_prob = max(prob_fnn, prob_tab) * 100
                    diff_pts = abs(prob_fnn - prob_tab) * 100
                    st.markdown(
                        f"""
                        <div class="result-bar">
                            <span class="risk-pill">Risiko Tertinggi: {top_model} ({top_prob:.2f}%)</span>
                            <span class="diff-pill">Selisih probabilitas: <b>{diff_pts:.2f} poin</b></span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            except Exception as exc:
                st.error(f"Gagal melakukan inferensi: {exc}")

elif menu == "Evaluasi Model":
    st.markdown('<div class="top-card"><h3 style="margin:0;">Evaluasi Model (FNN vs TabNet)</h3></div>', unsafe_allow_html=True)
    if comp:
        fnn_m = comp.get("fnn", {})
        tab_m = comp.get("tabnet", {})

        df_eval = pd.DataFrame(
            [
                {
                    "Model": "FNN",
                    "Threshold": round(float(fnn_m.get("threshold", 0.34)), 2),
                    "Precision": round(float(fnn_m.get("precision", 0)), 4),
                    "Recall": round(float(fnn_m.get("recall", 0)), 4),
                    "F1-Score": round(float(fnn_m.get("f1", 0)), 4),
                    "ROC-AUC": round(float(fnn_m.get("roc_auc", 0)), 4),
                    "PR-AUC": round(float(fnn_m.get("pr_auc", 0)), 4),
                    "Train Time (s)": round(float(fnn_m.get("train_seconds", 0)), 2),
                },
                {
                    "Model": "TabNet",
                    "Threshold": round(float(tab_m.get("threshold", 0.20)), 2),
                    "Precision": round(float(tab_m.get("precision", 0)), 4),
                    "Recall": round(float(tab_m.get("recall", 0)), 4),
                    "F1-Score": round(float(tab_m.get("f1", 0)), 4),
                    "ROC-AUC": round(float(tab_m.get("roc_auc", 0)), 4),
                    "PR-AUC": round(float(tab_m.get("pr_auc", 0)), 4),
                    "Train Time (s)": round(float(tab_m.get("train_seconds", 0)), 2),
                },
            ]
        )

        st.dataframe(df_eval, hide_index=True, width="stretch")

        chart_df = df_eval.set_index("Model")[["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]]
        st.bar_chart(chart_df, width="stretch")

        with st.expander("Lihat JSON mentah (model_comparison.json)"):
            st.json(comp)
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {"Model": "FNN", "Threshold": 0.34, "Precision": 0.1983, "Recall": 0.7465, "F1": 0.3133, "ROC-AUC": 0.5801, "PR-AUC": 0.2079},
                    {"Model": "TabNet", "Threshold": 0.20, "Precision": 0.1856, "Recall": 0.0488, "F1": 0.0772, "ROC-AUC": 0.5178, "PR-AUC": 0.1795},
                ]
            ),
            hide_index=True,
            width="stretch",
        )

else:
    st.markdown('<div class="top-card"><h3 style="margin:0;">Eksplorasi Data (EDA)</h3></div>', unsafe_allow_html=True)
    for img_name in [
        "persentase_keterlambatan.png",
        "distribusi_keterlambatan.png",
        "missing_values_visualisasi.png",
    ]:
        img_path = RESULTS_DIR / img_name
        if img_path.exists():
            st.image(str(img_path), caption=img_name, width="stretch")
