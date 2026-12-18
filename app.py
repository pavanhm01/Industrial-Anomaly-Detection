"""
INDUSTRIAL AI - VMC Machine Monitoring + Autoencoder Anomaly Detection
======================================================================
Streamlit dashboard for the Deep Learning mini-project
"Industrial Anomaly Detection System Using Deep Learning Autoencoder".

What this file does
-------------------
* Loads the EXISTING trained model, scaler and threshold (nothing is retrained).
* Shows ONE 3D VMC machine (Plotly) with a really rotating spindle / tool,
  coolant jet, signal tower and an X-ray (see-inside) mode.
* Every sensor card, gauge, alert and the Autoencoder result updates
  automatically as soon as an input slider changes.
* Browser voice alerts (Web Speech API) for warnings / critical conditions.
* Small "operating range" charts: normal / warning / overload zones with the
  current value marked (spindle speed, torque, coolant pressure, vibration).
* AUTO-STOP: when a sensor reaches its CRITICAL limit (e.g. overload speed) the
  spindle is stopped automatically, the tower turns red, a voice alert is spoken
  and the event is written to a safety trip log. Lower the value and switch
  "Spindle running" ON again to restart.

Honesty notes (also shown in the UI)
------------------------------------
* No CNC/VMC hardware is connected. All readings are simulated / entered by hand.
* The Autoencoder uses ONLY the 5 AI4I features. Vibration and coolant pressure
  are SIMULATED values derived from the inputs by a simple formula, are tagged
  "SIMULATED", and are NOT fed to the model.
* Model metrics come from outputs/evaluation_metrics.json (actual test results).
"""

import os
import json
import math
import pickle
import tempfile
import zipfile
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components   # fallback for older Streamlit
import plotly.graph_objects as go

try:                                   # imported safely so the UI can show a clear error
    import tensorflow as tf
    TF_ERROR = None
except Exception as exc:               # pragma: no cover
    tf = None
    TF_ERROR = str(exc)


# ==========================================================
# 1. PAGE CONFIGURATION AND PATHS
# ==========================================================

st.set_page_config(
    page_title="Industrial AI | VMC Monitoring",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_PATH = os.path.join(MODEL_DIR, "autoencoder.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
THRESHOLD_PATH = os.path.join(MODEL_DIR, "threshold.json")
FEATURES_PATH = os.path.join(MODEL_DIR, "features.json")
METRICS_PATH = os.path.join(OUTPUT_DIR, "evaluation_metrics.json")

# The 3D view loads Plotly.js from a CDN (needs internet).
# For a fully offline demo set PLOTLY_INLINE = True (slower, ~3.5 MB per refresh).
PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
PLOTLY_INLINE = False

MACHINE_NAME = "VMC-01"

# Streamlit renamed use_container_width -> width="stretch" (v1.50+)
try:
    _ST_VERSION = tuple(int(p) for p in st.__version__.split(".")[:2])
except Exception:
    _ST_VERSION = (1, 0)
STRETCH = {"width": "stretch"} if _ST_VERSION >= (1, 50) else {"use_container_width": True}


# ==========================================================
# 2. SENSOR DEFINITIONS (single source of truth)
# ==========================================================

DEFAULT_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

FEATURE_TO_KEY = {
    "Air temperature [K]": "air",
    "Process temperature [K]": "process",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "wear",
}

# Alert bands are illustrative engineering limits for this demo (AI4I operating
# ranges). They drive card colours / alerts only. The Autoencoder decision uses
# the learned reconstruction-error threshold, not these bands.
SENSORS = {
    "air":       dict(label="Air Temperature",     unit="K",    lo=290.0, hi=310.0, warn=302.5, crit=304.0, src="INPUT",     dec=1),
    "process":   dict(label="Process Temperature", unit="K",    lo=300.0, hi=320.0, warn=312.0, crit=313.5, src="INPUT",     dec=1),
    "rpm":       dict(label="Spindle Speed",       unit="RPM",  lo=0.0,   hi=3500., warn=2200., crit=2600., src="INPUT",     dec=0, crit_label="OVERLOAD"),
    "torque":    dict(label="Torque",              unit="Nm",   lo=0.0,   hi=90.0,  warn=60.0,  crit=70.0,  src="INPUT",     dec=1, crit_label="OVERLOAD"),
    "wear":      dict(label="Tool Wear",           unit="min",  lo=0.0,   hi=300.0, warn=200.0, crit=240.0, src="INPUT",     dec=0),
    "vibration": dict(label="Vibration",           unit="mm/s", lo=0.0,   hi=4.0,   warn=1.5,   crit=2.5,   src="SIMULATED", dec=2),
    "coolant":   dict(label="Coolant Pressure",    unit="bar",  lo=0.0,   hi=10.0,  warn=7.5,   crit=8.5,   src="SIMULATED", dec=2,
                      low_warn=5.0, low_crit=4.0),
}

# slider ranges: (min, max, step)
INPUT_RANGES = {
    "air":     (290.0, 310.0, 0.1),
    "process": (300.0, 320.0, 0.1),
    "rpm":     (1000, 3500, 10),
    "torque":  (0.0, 90.0, 0.5),
    "wear":    (0, 300, 1),
    "coolant_adj": (-4.0, 4.0, 0.1),
}

# coolant_adj = manual offset (bar) added to the SIMULATED coolant pressure. Not a model input.
DEFAULT_INPUTS = dict(air=300.0, process=310.0, rpm=1500, torque=40.0, wear=100, coolant_adj=0.0)

PRESETS = {
    "Normal":         dict(air=300.0, process=310.0, rpm=1500, torque=40.0, wear=100, coolant_adj=0.0),
    "High speed":     dict(air=302.0, process=311.5, rpm=2800, torque=20.0, wear=100, coolant_adj=0.0),
    "Overload":       dict(air=303.5, process=313.0, rpm=1300, torque=72.0, wear=235, coolant_adj=0.0),
    "Pressure fault": dict(air=300.0, process=310.0, rpm=1500, torque=40.0, wear=100, coolant_adj=3.2),
}

LEVEL_COLORS = {-1: "#64748b", 0: "#22c55e", 1: "#fbbf24", 2: "#ef4444"}
LEVEL_NAMES = {-1: "STANDBY", 0: "NORMAL", 1: "WARNING", 2: "CRITICAL"}

# Words used by the voice alert: (warning phrase, critical phrase)
VOICE_PHRASES = {
    "air":       ("Air temperature is high", "Air temperature is critically high"),
    "process":   ("Process temperature is high", "Process temperature is critically high"),
    "rpm":       ("Spindle speed is high", "Spindle speed is very high"),
    "torque":    ("Torque is high", "Torque overload"),
    "wear":      ("Tool wear is high", "Tool wear is critical. Replace the tool"),
    "vibration": ("Vibration is rising", "Excessive vibration detected"),
    "coolant_low":  ("Coolant pressure is low", "Coolant pressure is critically low"),
    "coolant_high": ("Coolant pressure is high", "Coolant pressure is critically high"),
}


# ==========================================================
# 3. STYLING
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #08111f; color: #edf4ff; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0d1a2c; border-right: 1px solid #22364f; }
.block-container { max-width: 1600px; padding-top: 1.2rem; padding-bottom: 2rem; }
footer { visibility: hidden; }
hr { border-color: #22364f; }

/* bordered Streamlit containers become dark panels */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #0f1c2e; border: 1px solid #243a55 !important; border-radius: 14px;
}

.topbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    background: linear-gradient(110deg, #112843, #0d1f35 60%, #0f3345);
    border: 1px solid #2c4a68; border-radius: 16px; padding: 16px 22px; margin-bottom: 16px;
}
.topbar h1 { margin: 0; font-size: 26px; font-weight: 800; color: #fff; letter-spacing: .3px; }
.topbar .sub { color: #9db8d3; font-size: 13px; margin-top: 2px; }
.chips { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.chip {
    display: inline-flex; align-items: center; gap: 7px; padding: 7px 12px; border-radius: 10px;
    font-size: 12px; font-weight: 600; background: #0b1829; border: 1px solid #27415e; color: #cfe0f2;
}
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

.panel-title { font-size: 13px; font-weight: 700; letter-spacing: 1.2px; color: #8fb3d6; margin: 0 0 10px 0; text-transform: uppercase; }
.section-title { font-size: 20px; font-weight: 700; color: #f2f7ff; margin: 18px 0 10px 0; }

.sensor-card { background: linear-gradient(150deg, #14263d, #0e1b2d); border: 1px solid #27405c; border-radius: 12px; padding: 14px 16px; height: 128px; }
.sensor-top { display: flex; justify-content: space-between; align-items: center; }
.sensor-label { color: #9db1c8; font-size: 12px; font-weight: 600; letter-spacing: .6px; text-transform: uppercase; }
.tag { font-size: 9px; font-weight: 700; padding: 2px 6px; border-radius: 5px; letter-spacing: .6px; }
.tag-in { background: #10304a; color: #66c7ff; border: 1px solid #1d5a86; }
.tag-sim { background: #3a2f0f; color: #ffd166; border: 1px solid #7a6420; }
.sensor-value { font-size: 30px; font-weight: 800; color: #fff; margin-top: 6px; font-variant-numeric: tabular-nums; }
.sensor-value .unit { font-size: 13px; font-weight: 600; color: #8aa3be; margin-left: 6px; }
.bar { height: 7px; border-radius: 4px; background: #0a1422; margin-top: 8px; overflow: hidden; }
.bar > div { height: 100%; border-radius: 4px; }
.sensor-foot { margin-top: 6px; font-size: 10.5px; color: #6f89a6; }

.alert-item { display: flex; gap: 10px; align-items: flex-start; padding: 8px 10px; border-radius: 9px; margin-bottom: 6px; font-size: 13px; font-weight: 600; }
.alert-2 { background: #3b1620; border: 1px solid #8f2c3d; color: #ff9aa7; }
.alert-1 { background: #3a2f0f; border: 1px solid #8a6f1c; color: #ffd66b; }
.alert-0 { background: #0f3327; border: 1px solid #1c7a59; color: #5fe3a8; }
.alert-s { background: #1a2638; border: 1px solid #33496a; color: #9fb4cc; }

.ai-grid { display: flex; gap: 28px; flex-wrap: wrap; margin-bottom: 8px; }
.ai-label { color: #8aa3be; font-size: 12px; font-weight: 600; letter-spacing: .6px; text-transform: uppercase; }
.ai-big { font-size: 34px; font-weight: 800; color: #fff; font-variant-numeric: tabular-nums; }
.errbar { position: relative; height: 16px; background: #0a1422; border-radius: 8px; margin: 14px 0 26px 0; border: 1px solid #1f344d; }
.errfill { height: 100%; border-radius: 8px; }
.thr { position: absolute; top: -5px; width: 3px; height: 26px; background: #fff; border-radius: 2px; }
.thrlabel { position: absolute; top: 24px; transform: translateX(-50%); font-size: 11px; color: #cfe0f2; white-space: nowrap; }
.result { padding: 14px 16px; border-radius: 10px; font-weight: 800; font-size: 16px; margin-bottom: 10px; }
.result-ok { background: #0f3327; border: 1px solid #1c7a59; color: #5fe3a8; }
.result-bad { background: #3b1620; border: 1px solid #8f2c3d; color: #ff8da0; }
.result-idle { background: #1a2638; border: 1px solid #33496a; color: #9fb4cc; }
.contrib { display: flex; align-items: center; gap: 10px; font-size: 12px; color: #b9cde2; margin-bottom: 6px; }
.contrib .name { width: 150px; }
.contrib .track { flex: 1; height: 8px; background: #0a1422; border-radius: 4px; overflow: hidden; }
.contrib .track > div { height: 100%; background: #2aa9e0; }
.note { color: #7f96b0; font-size: 12px; line-height: 1.5; }

.metric-card { background: linear-gradient(145deg, #152a42, #0f1d30); border: 1px solid #2a425e; border-radius: 14px; padding: 18px; min-height: 108px; }
.metric-label { color: #9db1c8; font-size: 12px; font-weight: 600; letter-spacing: 1px; }
.metric-value { color: #fff; font-size: 28px; font-weight: 800; margin-top: 8px; }
.metric-desc { color: #7f96b0; font-size: 12px; margin-top: 4px; }

.arch { display: flex; align-items: center; justify-content: center; gap: 6px; flex-wrap: wrap; padding: 10px 0; }
.node { display: flex; flex-direction: column; align-items: center; justify-content: center; min-width: 92px; border-radius: 12px;
        background: linear-gradient(160deg, #17405f, #123049); border: 1px solid #2f6a96; color: #fff; padding: 8px 10px; }
.node.bottleneck { background: linear-gradient(160deg, #0f6b5c, #0c4a45); border-color: #22b59b; }
.node .n { font-size: 24px; font-weight: 800; }
.node .t { font-size: 10px; letter-spacing: .8px; color: #b9d6ee; }
.arrow { color: #4f7ca3; font-size: 22px; }

div.stButton > button { background: linear-gradient(90deg, #147ce0, #12a6c5); color: #fff; border: none; border-radius: 9px; min-height: 42px; font-weight: 700; }
div.stButton > button:hover { background: linear-gradient(90deg, #278ff0, #1abbd5); color: #fff; }
[data-testid="stDownloadButton"] button { background: linear-gradient(90deg, #147ce0, #12a6c5); color: #fff; border: none; border-radius: 9px; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


def embed_html(html: str, height: int):
    """Embed an HTML page. Uses st.iframe (new Streamlit) and falls back to components.html (older)."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


def md(html: str):
    """Render HTML safely (strips indentation so Markdown never turns it into a code block)."""
    st.markdown("".join(line.strip() for line in html.splitlines()), unsafe_allow_html=True)


# ==========================================================
# 4. MODEL, SCALER, THRESHOLD, FEATURE ORDER, METRICS
# ==========================================================

def load_feature_order():
    """Use models/features.json when it matches the 5 expected features."""
    try:
        with open(FEATURES_PATH, "r") as file:
            data = json.load(file)
        if isinstance(data, dict):
            data = data.get("features") or data.get("feature_names")
        if isinstance(data, list) and sorted(data) == sorted(DEFAULT_FEATURES):
            return list(data)
    except Exception:
        pass
    return list(DEFAULT_FEATURES)


MODEL_FEATURES = load_feature_order()


@st.cache_resource(show_spinner="Loading trained Autoencoder...")
def load_resources():
    """Load the existing trained model assets once; never retrain in the dashboard."""
    if tf is None:
        raise RuntimeError(f"TensorFlow could not be imported: {TF_ERROR}")

    required_files = [
        (MODEL_PATH, "autoencoder.keras"),
        (SCALER_PATH, "scaler.pkl"),
        (THRESHOLD_PATH, "threshold.json"),
    ]
    for path, name in required_files:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{name} is missing from: {MODEL_DIR}")

    # First use the normal Keras loader. If the .keras archive's weights fail
    # to attach to Dense layers on Streamlit Cloud, rebuild the known 5-16-8-3-
    # 8-16-5 architecture and load the archive's weights directly. This does
    # NOT retrain the model; it restores the already-trained weights.
    try:
        loaded_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    except Exception as primary_error:
        loaded_model = None
        try:
            with zipfile.ZipFile(MODEL_PATH, "r") as archive:
                weight_member = next(
                    (name for name in archive.namelist()
                     if name.endswith("model.weights.h5")),
                    None,
                )
                if weight_member is None:
                    raise RuntimeError(
                        "The .keras archive does not contain model.weights.h5."
                    )
                with tempfile.TemporaryDirectory() as temp_dir:
                    extracted_weights = os.path.join(temp_dir, "model.weights.h5")
                    with archive.open(weight_member) as source, open(extracted_weights, "wb") as target:
                        target.write(source.read())

                    rebuilt = tf.keras.Sequential([
                        tf.keras.layers.Input(shape=(len(DEFAULT_FEATURES),)),
                        tf.keras.layers.Dense(16, activation="relu"),
                        tf.keras.layers.Dense(8, activation="relu"),
                        tf.keras.layers.Dense(3, activation="relu"),
                        tf.keras.layers.Dense(8, activation="relu"),
                        tf.keras.layers.Dense(16, activation="relu"),
                        tf.keras.layers.Dense(len(DEFAULT_FEATURES), activation="linear"),
                    ], name="industrial_anomaly_autoencoder")
                    rebuilt.load_weights(extracted_weights)
                    loaded_model = rebuilt
        except Exception as fallback_error:
            raise RuntimeError(
                "Could not load the trained Autoencoder. Standard Keras load failed: "
                f"{primary_error}. Direct weight restoration also failed: {fallback_error}. "
                "Check that models/autoencoder.keras is the complete trained model file."
            ) from fallback_error

    try:  # scaler may have been serialized with joblib or pickle
        loaded_scaler = joblib.load(SCALER_PATH)
    except Exception:
        with open(SCALER_PATH, "rb") as file:
            loaded_scaler = pickle.load(file)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        raw_threshold = json.load(file)
    loaded_threshold = float(
        raw_threshold["threshold"] if isinstance(raw_threshold, dict) else raw_threshold
    )

    # Fail early with a useful message if assets do not match the 5-feature model.
    input_shape = getattr(loaded_model, "input_shape", None)
    if not input_shape or input_shape[-1] != len(DEFAULT_FEATURES):
        raise ValueError(
            f"Autoencoder expects {input_shape}; dashboard requires "
            f"{len(DEFAULT_FEATURES)} input features."
        )
    scaler_features = getattr(loaded_scaler, "n_features_in_", len(DEFAULT_FEATURES))
    if int(scaler_features) != len(DEFAULT_FEATURES):
        raise ValueError(
            f"Scaler expects {scaler_features} features; expected {len(DEFAULT_FEATURES)}."
        )
    if not np.isfinite(loaded_threshold) or loaded_threshold <= 0:
        raise ValueError(f"Invalid anomaly threshold: {loaded_threshold}")

    return loaded_model, loaded_scaler, loaded_threshold


try:
    model, scaler, threshold = load_resources()
    MODEL_READY, MODEL_ERROR = True, None
except Exception as error:
    model = scaler = threshold = None
    MODEL_READY, MODEL_ERROR = False, str(error)


def load_metrics():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as file:
                return json.load(file)
        except Exception:
            pass
    return {}


def _fraction(value, default):
    """Accept 0.7544 or 75.44 and return a 0-1 fraction."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v / 100.0 if v > 1.0 else v


metrics = load_metrics()
DEFAULT_CM = [[1436, 14], [296, 43]]          # actual test confusion matrix

try:
    CONFUSION_MATRIX = np.array(metrics.get("confusion_matrix", DEFAULT_CM), dtype=int)
    if CONFUSION_MATRIX.shape != (2, 2):
        raise ValueError
except Exception:
    CONFUSION_MATRIX = np.array(DEFAULT_CM)

_total = CONFUSION_MATRIX.sum()
accuracy = _fraction(metrics.get("accuracy"), np.trace(CONFUSION_MATRIX) / _total if _total else 0.0)
precision = _fraction(metrics.get("precision"), 0.7544)
recall = _fraction(metrics.get("recall"), 0.1268)
f1 = _fraction(metrics.get("f1_score", metrics.get("f1")), 0.2172)


# ==========================================================
# 5. SENSOR LOGIC, AUTOENCODER INFERENCE, ALERTS
# ==========================================================

def derive_simulated(rpm, torque, wear, coolant_adj=0.0):
    """SIMULATED vibration (mm/s) and coolant pressure (bar). Not real telemetry, not model inputs.
    coolant_adj is the manual pressure offset slider (to demonstrate a pressure fault)."""
    vibration = (0.15 + 0.00025 * rpm + 0.003 * torque + 0.002 * wear
                 + 1.5e-6 * max(0.0, rpm - 2000.0) ** 2)
    coolant = 6.4 + 0.0004 * (rpm - 1500) - 0.003 * wear + 0.01 * (torque - 40) + coolant_adj
    return {"vibration": round(vibration, 3), "coolant": round(coolant, 3)}


def sensor_level(cfg, value):
    if value >= cfg["crit"] or ("low_crit" in cfg and value <= cfg["low_crit"]):
        return 2
    if value >= cfg["warn"] or ("low_warn" in cfg and value <= cfg["low_warn"]):
        return 1
    return 0


@st.cache_data(show_spinner=False)
def run_autoencoder(values):
    """values: tuple of 5 floats in MODEL_FEATURES order -> reconstruction error."""
    arr = np.array([values], dtype=float)
    if hasattr(scaler, "feature_names_in_"):
        arr = pd.DataFrame(arr, columns=list(scaler.feature_names_in_))
    scaled = scaler.transform(arr)
    reconstructed = np.asarray(model(scaled, training=False))
    squared = ((scaled - reconstructed) ** 2)[0]
    total = float(squared.sum())
    return {
        "error": float(squared.mean()),
        "share": (squared / total).tolist() if total > 0 else [0.0] * len(squared),
    }


def build_alerts(readings, levels, ai):
    alerts = []
    for key, level in levels.items():
        if level <= 0:
            continue
        cfg, value = SENSORS[key], readings[key]
        phrase_key = key
        if key == "coolant":
            phrase_key = "coolant_low" if value <= cfg["low_warn"] else "coolant_high"
        phrase = VOICE_PHRASES[phrase_key][level - 1]
        alerts.append(dict(level=level, voice=phrase,
                           text=f"{phrase} ({value:.{cfg['dec']}f} {cfg['unit']})"))
    if ai and ai["abnormal"]:
        alerts.append(dict(level=2, ai=True, voice="Autoencoder anomaly detected. Inspect the machine",
                           text="Autoencoder anomaly: reconstruction error above threshold"))
    return sorted(alerts, key=lambda a: -a["level"])


def voice_message(alerts):
    if not alerts:
        return ""
    head = "Critical alert." if alerts[0]["level"] == 2 else "Warning."
    return head + " " + ". ".join(a["voice"] for a in alerts[:3]) + "."


def analyse(inputs, running, tripped=False):
    """Evaluate sensors, Autoencoder and alerts. 'active' = running, or auto-stopped (so the cause stays visible)."""
    active = running or tripped
    base = {k: inputs[k] for k in ("air", "process", "rpm", "torque", "wear")}
    readings = {**base, **derive_simulated(inputs["rpm"], inputs["torque"], inputs["wear"],
                                           inputs.get("coolant_adj", 0.0))}
    if active:
        levels = {k: sensor_level(SENSORS[k], v) for k, v in readings.items()}
    else:
        levels = {k: -1 for k in readings}

    ai = None
    if active and MODEL_READY:
        ai = run_autoencoder(tuple(float(readings[FEATURE_TO_KEY[f]]) for f in MODEL_FEATURES))
        ai = {**ai, "abnormal": ai["error"] > threshold}

    alerts = build_alerts(readings, levels, ai) if active else []
    if tripped:
        alerts.insert(0, dict(level=2, voice="",
                              text="AUTO-STOPPED: " + st.session_state.get("trip_reason", "critical condition")))
    if not active:
        overall = -1
    elif tripped:
        overall = 2
    else:
        overall = max([0] + list(levels.values()) + ([2] if ai and ai["abnormal"] else []))
    return dict(readings=readings, levels=levels, ai=ai, alerts=alerts, overall=overall)


def trip_machine(reasons, inputs, readings):
    """AUTO-STOP: stop the spindle, remember why, and write a safety trip-log entry."""
    ss = st.session_state
    ss["running"] = False
    ss["tripped"] = True
    ss["trip_count"] += 1
    ss["trip_time"] = datetime.now().strftime("%H:%M:%S")
    ss["trip_reason"] = "; ".join(r["text"] for r in reasons)
    ss["trip_voice"] = ("Emergency stop. Spindle stopped automatically. "
                        + ". ".join(r["voice"] for r in reasons[:3]) + ".")
    ss["trips"].append({
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Machine": MACHINE_NAME,
        "Reason": ss["trip_reason"],
        "Spindle Speed (RPM)": inputs["rpm"],
        "Torque (Nm)": inputs["torque"],
        "Tool Wear (min)": inputs["wear"],
        "Coolant Pressure (bar, simulated)": readings["coolant"],
    })


# ==========================================================
# 6. 3D VMC MACHINE (Plotly Mesh3d)
# ==========================================================

class MeshBuilder:
    """Collects boxes / cylinders and merges them into few Mesh3d traces per material."""

    def __init__(self):
        self.groups = {}

    def _group(self, name, color, opacity, smooth):
        key = (name, color, opacity, smooth)
        return self.groups.setdefault(key, dict(x=[], y=[], z=[], i=[], j=[], k=[]))

    @staticmethod
    def _append(g, verts, tris):
        base = len(g["x"])
        for x, y, z in verts:
            g["x"].append(round(float(x), 4))
            g["y"].append(round(float(y), 4))
            g["z"].append(round(float(z), 4))
        for a, b, c in tris:
            g["i"].append(base + a)
            g["j"].append(base + b)
            g["k"].append(base + c)

    def box(self, cx, cy, z0, w, d, h, name, color, opacity=1.0):
        x0, x1, y0, y1, z1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2, z0 + h
        verts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                 (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        tris = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
        self._append(self._group(name, color, opacity, False), verts, tris)

    def cylinder(self, cx, cy, z0, z1, r0, r1, name, color, opacity=1.0, n=28):
        g = self._group(name, color, opacity, True)
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        bottom = [(cx + r0 * np.cos(a), cy + r0 * np.sin(a), z0) for a in ang]
        top = [(cx + r1 * np.cos(a), cy + r1 * np.sin(a), z1) for a in ang]
        side = []
        for t in range(n):
            a, b = t, (t + 1) % n
            side += [(a, b, n + b), (a, n + b, n + a)]
        self._append(g, bottom + top, side)
        # caps use their own vertices so lighting stays crisp
        for ring, z, sign in ((bottom, z0, -1), (top, z1, 1)):
            verts = [(cx, cy, z)] + ring
            if sign < 0:
                tris = [(0, 1 + (t + 1) % n, 1 + t) for t in range(n)]
            else:
                tris = [(0, 1 + t, 1 + (t + 1) % n) for t in range(n)]
            self._append(g, verts, tris)

    def traces(self):
        out = []
        for (name, color, opacity, smooth), g in self.groups.items():
            out.append(go.Mesh3d(
                x=g["x"], y=g["y"], z=g["z"], i=g["i"], j=g["j"], k=g["k"],
                color=color, opacity=opacity, flatshading=not smooth,
                lighting=dict(ambient=0.55, diffuse=0.85, specular=0.35, roughness=0.5, fresnel=0.12),
                lightposition=dict(x=2500, y=-3500, z=5000),
                name=name, hoverinfo="name", showlegend=False,
            ))
        return out


# key geometry (metres-ish units)
TOOL_TIP_Z = 0.93
TOOL_TOP_Z = 1.22
HOUSING_R = 0.24
NOZZLE = np.array([-0.18, -0.20, 1.18])
JET_TARGET = np.array([0.0, 0.0, 0.97])
N_FRAMES = 48
N_JET = 18

CAMERAS = {
    "Isometric": dict(x=1.25, y=-1.65, z=0.85),
    "Front":     dict(x=0.0,  y=-2.3,  z=0.55),
    "Side":      dict(x=2.3,  y=0.0,   z=0.55),
    "Top":       dict(x=0.0,  y=-0.45, z=2.4),
}


def _circle(cx, cy, z, r, n=40):
    ang = np.linspace(0, 2 * np.pi, n)
    return ([float(cx + r * np.cos(a)) for a in ang],
            [float(cy + r * np.sin(a)) for a in ang],
            [float(z)] * n)


def _flute_trace(theta):
    """Two helical flutes + tip cross-line of the end mill, rotated by theta (real tool rotation)."""
    xs, ys, zs = [], [], []
    for f in range(2):
        for u in np.linspace(0, 1, 22):
            a = theta + f * math.pi + 2.4 * u
            xs.append(round(0.054 * math.cos(a), 4))
            ys.append(round(0.054 * math.sin(a), 4))
            zs.append(round(TOOL_TIP_Z + 0.02 + u * 0.25, 4))
        xs.append(None); ys.append(None); zs.append(None)
    for a in (theta, theta + math.pi):                       # tip face cutting edge
        xs.append(round(0.05 * math.cos(a), 4)); ys.append(round(0.05 * math.sin(a), 4)); zs.append(TOOL_TIP_Z + 0.005)
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#3a2a08", width=6),
                        hoverinfo="skip", showlegend=False, name="Tool flutes")


def _marker_trace(theta):
    """One bright stripe on the spindle housing and one on the collet nut: shows the spindle spinning."""
    r1, r2 = HOUSING_R + 0.006, 0.116
    xs = [r1 * math.cos(theta), r1 * math.cos(theta), None, r2 * math.cos(theta), r2 * math.cos(theta)]
    ys = [r1 * math.sin(theta), r1 * math.sin(theta), None, r2 * math.sin(theta), r2 * math.sin(theta)]
    zs = [1.67, 1.98, None, 1.24, 1.35]
    return go.Scatter3d(x=[None if v is None else round(v, 4) for v in xs],
                        y=[None if v is None else round(v, 4) for v in ys], z=zs,
                        mode="lines", line=dict(color="#4ff3ff", width=8),
                        hoverinfo="skip", showlegend=False, name="Spindle marker")


def _jet_trace(frame, active, pressure):
    if not active:
        return go.Scatter3d(x=[], y=[], z=[], mode="markers", hoverinfo="skip", showlegend=False, name="Coolant")
    rng = np.random.default_rng(7)
    jitter = rng.normal(0.0, 1.0, (N_JET, 3))
    spread = 0.010 + 0.004 * pressure
    pts = []
    for p in range(N_JET):
        u = (p / N_JET + 2.0 * frame / N_FRAMES) % 1.0
        pos = NOZZLE + (JET_TARGET - NOZZLE) * u + jitter[p] * spread * u
        pts.append(pos)
    pts = np.array(pts)
    return go.Scatter3d(x=[round(float(v), 4) for v in pts[:, 0]],
                        y=[round(float(v), 4) for v in pts[:, 1]],
                        z=[round(float(v), 4) for v in pts[:, 2]],
                        mode="markers", marker=dict(size=3.5, color="#bff0ff", opacity=0.85),
                        hoverinfo="skip", showlegend=False, name="Coolant jet")


def build_machine_figure(rpm, running, clockwise, lamp_level, coolant_pressure, xray, view):
    # lamp_level: -1 = tower/HMI dark (machine off), 0 normal, 1 warning, 2 critical / emergency stop
    mb = MeshBuilder()
    shell = 0.10 if xray else 1.0           # enclosure opacity
    glass = 0.05 if xray else 0.24
    white, grey = "#dfe5ec", "#cfd6df"

    # ---- floor, base casting
    mb.box(0, 0, -0.05, 6.6, 5.4, 0.05, "Factory floor", "#0c1626")
    mb.box(0, 0, 0.0, 3.3, 2.6, 0.35, "Base casting", "#27303d")
    mb.box(0, -1.31, 0.08, 3.3, 0.02, 0.12, "Base accent", "#1f6fe0")

    # ---- enclosure (sheet-metal shell)
    mb.box(-1.55, 0, 0.35, 0.10, 2.4, 2.55, "Machine enclosure", white, shell)
    mb.box(1.55, 0, 0.35, 0.10, 2.4, 2.55, "Machine enclosure", white, shell)
    mb.box(0, 1.15, 0.35, 3.2, 0.10, 2.55, "Machine enclosure", white, shell)
    mb.box(0, 0, 2.90, 3.2, 2.4, 0.10, "Machine roof", grey, shell)
    mb.box(0, -1.15, 0.35, 3.2, 0.10, 0.60, "Front lower panel", white, shell)
    mb.box(0, -1.215, 0.55, 3.2, 0.03, 0.13, "Front blue accent", "#1f6fe0", shell)
    mb.box(0, -1.15, 2.55, 3.2, 0.10, 0.35, "Door top rail", white, shell)
    mb.box(-1.45, -1.15, 0.95, 0.30, 0.10, 1.60, "Door post", white, shell)
    mb.box(1.45, -1.15, 0.95, 0.30, 0.10, 1.60, "Door post", white, shell)
    mb.box(0, -1.15, 0.95, 0.14, 0.10, 1.60, "Door mullion", white, shell)
    mb.box(-0.685, -1.17, 0.95, 1.23, 0.02, 1.60, "Door window (glass)", "#7cc3e6", glass)
    mb.box(0.685, -1.17, 0.95, 1.23, 0.02, 1.60, "Door window (glass)", "#7cc3e6", glass)
    mb.box(-0.2, -1.22, 1.30, 0.04, 0.06, 0.40, "Door handle", "#222a36")
    mb.box(0.2, -1.22, 1.30, 0.04, 0.06, 0.40, "Door handle", "#222a36")

    # ---- column, spindle head, motor
    mb.box(0, 0.95, 0.35, 1.5, 0.5, 2.5, "Column", "#3b4657")
    mb.box(0, 0.30, 2.00, 0.95, 1.1, 0.70, "Spindle head", "#566377")
    mb.box(0, 0.45, 2.70, 0.70, 0.8, 0.15, "Spindle motor", "#6b7a90")

    # ---- spindle, tool holder, tool
    mb.cylinder(0, 0, 1.64, 2.00, HOUSING_R, HOUSING_R, "Spindle housing", "#aeb9c7")
    mb.cylinder(0, 0, 1.58, 1.64, 0.21, 0.21, "Spindle flange", "#697689")
    mb.cylinder(0, 0, 1.36, 1.58, 0.11, 0.17, "Tool holder", "#4b5668")
    mb.cylinder(0, 0, TOOL_TOP_Z, 1.36, 0.115, 0.115, "Collet nut", "#2e3744", n=6)
    mb.cylinder(0, 0, TOOL_TIP_Z, TOOL_TOP_Z, 0.05, 0.05, "Cutting tool (end mill)", "#d1a43f", n=24)

    # ---- table, vise, workpiece
    mb.box(0, -0.05, 0.35, 1.9, 1.2, 0.15, "Saddle", "#3a4556")
    mb.box(0, 0.0, 0.50, 2.2, 1.1, 0.12, "Work table", "#8795a8")
    mb.box(0, 0.0, 0.62, 1.0, 0.55, 0.16, "Vise", "#a02525")
    mb.box(0, 0.0, 0.78, 0.62, 0.42, 0.19, "Workpiece (aluminium)", "#c8d2de")
    mb.box(0, 0.0, 0.965, 0.16, 0.16, 0.008, "Machined pocket", "#58636f")

    # ---- coolant tank (inside enclosure, back-left)
    mb.box(-1.2, 0.8, 0.35, 0.5, 0.45, 0.35, "Coolant tank", "#1f3a5c")

    # ---- operator panel (HMI)
    mb.box(1.78, -1.0, 1.0, 0.5, 0.25, 0.9, "Control panel (HMI)", "#1b2431")
    screen = {-1: "#243447", 0: "#0e8a62", 1: "#c58a12", 2: "#c0283c"}[lamp_level]
    mb.box(1.78, -1.14, 1.50, 0.38, 0.02, 0.30, "HMI screen", screen)
    mb.box(1.78, -1.14, 1.10, 0.38, 0.02, 0.30, "HMI keypad", "#2b3646")

    # ---- signal tower
    TX, TY = -1.30, -0.80
    mb.cylinder(TX, TY, 3.0, 3.25, 0.025, 0.025, "Signal tower pole", "#8a96a6", n=12)
    lamps = [(3.25, "#22e07a", "#0f3a27", 0), (3.37, "#ffc933", "#4a3d10", 1), (3.49, "#ff3b4e", "#4a1620", 2)]
    active_lamp = lamp_level
    for z0, on, off, lvl in lamps:
        mb.cylinder(TX, TY, z0, z0 + 0.12, 0.08, 0.08, "Signal tower lamp", on if lvl == active_lamp else off, n=20)
    mb.cylinder(TX, TY, 3.61, 3.64, 0.06, 0.06, "Signal tower cap", "#4a5566", n=20)

    fig = go.Figure(mb.traces())

    # ---- static line details
    fx, fy, fz = [], [], []
    for yv in (-0.33, 0.0, 0.33):                                   # T-slots
        fx += [-1.05, 1.05, None]; fy += [yv, yv, None]; fz += [0.625, 0.625, None]
    fig.add_trace(go.Scatter3d(x=fx, y=fy, z=fz, mode="lines", line=dict(color="#1b2230", width=4),
                               hoverinfo="skip", showlegend=False, name="T-slots"))

    rx, ry, rz = [], [], []
    for zr in (1.72, 1.82, 1.92):                                   # spindle cooling rings
        cx_, cy_, cz_ = _circle(0, 0, zr, HOUSING_R + 0.004)
        rx += cx_ + [None]; ry += cy_ + [None]; rz += cz_ + [None]
    fig.add_trace(go.Scatter3d(x=rx, y=ry, z=rz, mode="lines", line=dict(color="#6f7d92", width=4),
                               hoverinfo="skip", showlegend=False, name="Spindle rings"))

    fig.add_trace(go.Scatter3d(                                      # floor safety border
        x=[-2.9, 2.9, 2.9, -2.9, -2.9], y=[-2.3, -2.3, 2.3, 2.3, -2.3], z=[0.004] * 5,
        mode="lines", line=dict(color="#f2c230", width=6), hoverinfo="skip", showlegend=False, name="Safety line"))

    hose = np.array([[-0.48, 0.10, 2.00], [-0.52, -0.15, 1.75], [-0.42, -0.30, 1.45],
                     [-0.30, -0.28, 1.30], NOZZLE])
    fig.add_trace(go.Scatter3d(                                      # flexible coolant hose
        x=hose[:, 0].tolist(), y=hose[:, 1].tolist(), z=hose[:, 2].tolist(), mode="lines+markers",
        line=dict(color="#2d6bd6", width=9), marker=dict(size=4, color="#1f4fa3"),
        name="Coolant hose", hoverinfo="name", showlegend=False))
    fig.add_trace(go.Scatter3d(x=[NOZZLE[0]], y=[NOZZLE[1]], z=[NOZZLE[2]], mode="markers",
                               marker=dict(size=6, color="#ff9f1c"), name="Coolant nozzle",
                               hoverinfo="name", showlegend=False))
    fig.add_trace(go.Scatter3d(                                      # coolant feed pipe
        x=[-1.15, -1.15, -0.90, -0.48], y=[0.8, 0.8, 0.5, 0.3], z=[0.70, 1.90, 2.20, 2.20],
        mode="lines", line=dict(color="#2d6bd6", width=6), name="Coolant feed pipe",
        hoverinfo="name", showlegend=False))

    bx, by, bz = [], [], []                                          # HMI buttons + e-stop
    for zz in (1.14, 1.22, 1.30):
        for xx in (1.66, 1.74, 1.82, 1.90):
            bx.append(xx); by.append(-1.16); bz.append(zz)
    fig.add_trace(go.Scatter3d(x=bx, y=by, z=bz, mode="markers", marker=dict(size=3, color="#9fb3c8"),
                               hoverinfo="skip", showlegend=False, name="HMI buttons"))
    fig.add_trace(go.Scatter3d(x=[1.9], y=[-1.17], z=[1.03], mode="markers", marker=dict(size=8, color="#e11d2e"),
                               name="Emergency stop", hoverinfo="name", showlegend=False))

    if lamp_level >= 0:                                              # glow around the active lamp
        glow = {0: ("#22e07a", 3.31), 1: ("#ffc933", 3.43), 2: ("#ff3b4e", 3.55)}[lamp_level]
        fig.add_trace(go.Scatter3d(x=[TX], y=[TY], z=[glow[1]], mode="markers",
                                   marker=dict(size=20, color=glow[0], opacity=0.35),
                                   hoverinfo="skip", showlegend=False, name="Lamp glow"))

    # ---- animated traces: tool flutes, spindle marker stripes, coolant jet
    jet_on = running and coolant_pressure > 0.5
    idx = len(fig.data)
    fig.add_trace(_flute_trace(0.0))
    fig.add_trace(_marker_trace(0.0))
    fig.add_trace(_jet_trace(0, jet_on, coolant_pressure))

    frames = []
    if running:
        sign = -1.0 if clockwise else 1.0                    # CW seen from above = decreasing angle
        mult = int(max(1, min(6, round(rpm / 500.0))))       # faster rpm -> faster visual rotation
        step = 2 * math.pi / N_FRAMES
        for k in range(N_FRAMES):
            th = sign * k * mult * step
            frames.append(go.Frame(name=str(k),
                                   data=[_flute_trace(th), _marker_trace(th), _jet_trace(k, jet_on, coolant_pressure)],
                                   traces=[idx, idx + 1, idx + 2]))
    fig.frames = frames

    eye = CAMERAS[view]
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0), showlegend=False, uirevision="vmc",
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            bgcolor="rgba(0,0,0,0)", aspectmode="data", uirevision="vmc",
            camera=dict(eye=dict(**eye), center=dict(x=0, y=0, z=-0.05), up=dict(x=0, y=0, z=1)),
        ),
    )
    return fig


MACHINE_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
html,body{margin:0;padding:0;background:transparent;overflow:hidden;font-family:Inter,'Segoe UI',Arial,sans-serif}
#wrap{position:relative;width:100%;height:__H__px;border:1px solid #243a55;border-radius:14px;overflow:hidden;
background:radial-gradient(ellipse at 50% 38%,#17314f 0%,#0b1728 62%,#060d18 100%)}
#machine{width:100%;height:100%}
.ov{position:absolute;pointer-events:none;z-index:5}
.chip{display:inline-block;padding:5px 11px;border-radius:8px;font-weight:700;font-size:12px;letter-spacing:.7px;border:1px solid}
.rpm{font-size:32px;font-weight:800;color:#fff;margin-top:8px;font-variant-numeric:tabular-nums}
.rpm small{font-size:13px;color:#9db1c8;font-weight:600;margin-left:5px}
.dir{margin-top:2px;color:#7fdcff;font-size:13px;font-weight:600}
#err{display:none;position:absolute;inset:0;align-items:center;justify-content:center;color:#ffb4bd;text-align:center;padding:30px;font-size:14px}
</style></head><body><div id="wrap">
<div id="machine"></div>
<div class="ov" style="top:12px;left:14px">__LEFT__</div>
<div class="ov" style="top:12px;right:14px;text-align:right">__RIGHT__</div>
<div class="ov" style="bottom:10px;left:14px;color:#7f96b0;font-size:11px">Drag to orbit &nbsp;|&nbsp; scroll to zoom &nbsp;|&nbsp; hover a part for its name &nbsp;|&nbsp; spindle animation speed is scaled for visibility</div>
<div id="err">3D view could not load Plotly.js.<br>Internet access is needed (or set PLOTLY_INLINE = True in app.py).</div>
</div>
__PLOTLY__
<script>
const FIG = __FIG__;
const RUNNING = __RUNNING__;
const FRAME_MS = __FRAME_MS__;
const AUTO = __AUTO__;
const gd = document.getElementById('machine');
if (!window.Plotly) {
  document.getElementById('err').style.display = 'flex';
} else {
  FIG.layout.autosize = true;
  Plotly.newPlot(gd, FIG.data, FIG.layout, {displaylogo:false, responsive:true,
      modeBarButtonsToRemove:['toImage','tableRotation']})
  .then(function(){ return Plotly.addFrames(gd, FIG.frames || []); })
  .then(function(){
    if (RUNNING) {
      (function loop(){
        Plotly.animate(gd, null, {frame:{duration:FRAME_MS, redraw:true}, transition:{duration:0}, mode:'immediate'})
          .then(loop).catch(function(){ setTimeout(loop, 250); });
      })();
    }
    if (AUTO) {
      const e0 = FIG.layout.scene.camera.eye;
      const R = Math.hypot(e0.x, e0.y), Z = e0.z;
      let a = Math.atan2(e0.y, e0.x);
      const timer = setInterval(function(){
        a += 0.012;
        Plotly.relayout(gd, {'scene.camera.eye': {x:R*Math.cos(a), y:R*Math.sin(a), z:Z}});
      }, 60);
      ['mousedown','wheel','touchstart'].forEach(function(ev){
        gd.addEventListener(ev, function(){ clearInterval(timer); }, {once:true, passive:true});
      });
    }
  });
}
</script></body></html>"""


def render_machine(fig, rpm, running, clockwise, overall, tripped, auto_rotate, height=620):
    """Wrap the Plotly figure in a small HTML page that auto-plays and loops the spindle animation."""
    color = LEVEL_COLORS[overall]
    state_text = "RUNNING" if running else "STOPPED"
    state_color = "#22c55e" if running else "#94a3b8"
    direction = ("⟳ CW (M03)" if clockwise else "⟲ CCW (M04)") if running else (
        "Auto-stopped by safety system" if tripped else "Spindle idle")
    left = (f'<span class="chip" style="color:{state_color};border-color:{state_color};background:#0b1829">'
            f'● SPINDLE {state_text}</span>'
            f'<div class="rpm">{int(rpm) if running else 0:,}<small>RPM</small></div>'
            f'<div class="dir">{direction}</div>')
    right = (f'<span class="chip" style="color:{color};border-color:{color};background:#0b1829">'
             f'{MACHINE_NAME} · {"EMERGENCY STOP" if tripped else LEVEL_NAMES[overall]}</span>')
    plotly_js = (f"<script>{__import__('plotly').offline.get_plotlyjs()}</script>" if PLOTLY_INLINE
                 else f'<script src="{PLOTLY_CDN}"></script>')
    html = (MACHINE_HTML
            .replace("__H__", str(height))
            .replace("__LEFT__", left)
            .replace("__RIGHT__", right)
            .replace("__PLOTLY__", plotly_js)
            .replace("__FIG__", fig.to_json())
            .replace("__RUNNING__", "true" if running else "false")
            .replace("__FRAME_MS__", "33")
            .replace("__AUTO__", "true" if auto_rotate else "false"))
    embed_html(html, height + 6)


def voice_component(message, enabled, key):
    """Browser speech alert. Spoken only when 'key' CHANGES (no repeating on every slider move)."""
    speak = ""
    if enabled:
        if message and key != st.session_state.get("last_voice"):
            speak = message
        st.session_state["last_voice"] = key if message else ""
    html = """
    <div style="font-family:Inter,Arial,sans-serif;display:flex;gap:10px;align-items:center">
      <button id="t" style="background:#147ce0;color:#fff;border:0;border-radius:8px;padding:8px 12px;font-weight:700;cursor:pointer">🔊 Test voice</button>
      <span id="s" style="color:#8aa3be;font-size:11px"></span>
    </div>
    <script>
    const MSG = __MSG__;
    function say(t){
      if(!('speechSynthesis' in window)){ document.getElementById('s').textContent='Voice not supported'; return; }
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(t); u.rate = 0.95; u.pitch = 1.0; u.lang = 'en-US';
      window.speechSynthesis.speak(u);
    }
    document.getElementById('t').onclick = function(){
      say('Voice alerts are active. Industrial A I monitoring ready.');
      document.getElementById('s').textContent = 'Voice enabled';
    };
    if (MSG) { try { say(MSG); } catch(e) {} }
    </script>""".replace("__MSG__", json.dumps(speak))
    embed_html(html, 48)


# ==========================================================
# 7. UI COMPONENTS
# ==========================================================

def limits_text(cfg):
    if "low_warn" in cfg:
        return f"Normal {cfg['low_warn']:g} - {cfg['warn']:g} {cfg['unit']}"
    return f"Warn ≥ {cfg['warn']:g} · Critical ≥ {cfg['crit']:g} {cfg['unit']}"


def sensor_card(key, value, level):
    cfg = SENSORS[key]
    color = LEVEL_COLORS[level]
    pct = max(0.0, min(100.0, (value - cfg["lo"]) / (cfg["hi"] - cfg["lo"]) * 100.0))
    tag = ('<span class="tag tag-sim">SIMULATED</span>' if cfg["src"] == "SIMULATED"
           else '<span class="tag tag-in">INPUT</span>')
    md(f"""
    <div class="sensor-card" style="border-left:4px solid {color}">
      <div class="sensor-top"><span class="sensor-label">{cfg['label']}</span>{tag}</div>
      <div class="sensor-value" style="color:{'#fff' if level < 2 else '#ff8da0'}">{value:.{cfg['dec']}f}<span class="unit">{cfg['unit']}</span></div>
      <div class="bar"><div style="width:{pct:.1f}%;background:{color}"></div></div>
      <div class="sensor-foot">{LEVEL_NAMES[level]} · {limits_text(cfg)}</div>
    </div>""")


def rpm_gauge(rpm, running, level):
    shown = rpm if running else 0
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=shown,
        number=dict(suffix=" RPM", font=dict(size=30, color="#ffffff")),
        title=dict(text=f"SPINDLE SPEED · {'RUNNING' if running else 'STOPPED'}",
                   font=dict(size=12, color="#9db1c8")),
        gauge=dict(
            axis=dict(range=[0, 3500], tickcolor="#6c829b", tickfont=dict(color="#8aa3be", size=10)),
            bar=dict(color=LEVEL_COLORS[level], thickness=0.28), bgcolor="#0a1422", borderwidth=0,
            steps=[dict(range=[0, 2200], color="#123629"),
                   dict(range=[2200, 2600], color="#4a3d12"),
                   dict(range=[2600, 3500], color="#4a1b24")]),
    ))
    fig.update_layout(height=128 + 40, margin=dict(l=18, r=18, t=38, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
    return fig


def range_chart(key, value):
    """Small bullet chart: normal / warning / overload zones with the current value marked."""
    cfg = SENSORS[key]
    lo, hi = cfg["lo"], cfg["hi"]
    crit_name = cfg.get("crit_label", "CRITICAL")
    if "low_warn" in cfg:
        bands = [(lo, cfg["low_crit"], "#ef4444", "TOO LOW"), (cfg["low_crit"], cfg["low_warn"], "#fbbf24", "LOW"),
                 (cfg["low_warn"], cfg["warn"], "#22c55e", "NORMAL"), (cfg["warn"], cfg["crit"], "#fbbf24", "HIGH"),
                 (cfg["crit"], hi, "#ef4444", crit_name)]
    else:
        bands = [(lo, cfg["warn"], "#22c55e", "NORMAL"), (cfg["warn"], cfg["crit"], "#fbbf24", "WARN"),
                 (cfg["crit"], hi, "#ef4444", crit_name)]

    fig = go.Figure()
    for a, b, color, text in bands:
        fig.add_trace(go.Bar(
            x=[b - a], base=[a], y=[""], orientation="h", marker=dict(color=color, opacity=0.85),
            text=[text], textposition="inside", insidetextanchor="middle",
            textfont=dict(size=10, color="#06121f"),
            hovertemplate=f"{text}: {a:g} - {b:g} {cfg['unit']}<extra></extra>", showlegend=False))

    v = min(max(float(value), lo), hi)
    fig.add_shape(type="line", x0=v, x1=v, y0=-0.62, y1=0.62, line=dict(color="#ffffff", width=3))
    fig.add_annotation(x=v, y=0.62, text=f"<b>{value:.{cfg['dec']}f} {cfg['unit']}</b>", showarrow=True,
                       arrowhead=2, arrowcolor="#ffffff", ax=0, ay=-24, font=dict(color="#ffffff", size=12))
    ticks = sorted({lo, hi, *(b[0] for b in bands), *(b[1] for b in bands)})
    fig.update_layout(
        barmode="overlay", bargap=0, height=140, margin=dict(l=8, r=8, t=44, b=26),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cfe0f2"),
        xaxis=dict(range=[lo, hi], tickvals=ticks, ticktext=[f"{t:g}" for t in ticks],
                   tickfont=dict(size=10, color="#8aa3be"), showgrid=False, zeroline=False),
        yaxis=dict(visible=False, range=[-0.62, 0.62]))
    return fig


def show_header(result):
    now = datetime.now().strftime("%d %b %Y | %H:%M:%S")
    sys_c = "#22c55e"
    mod_c = "#22c55e" if MODEL_READY else "#ef4444"
    ai_active = bool(result and result["ai"] is not None)
    ai_c = "#22c55e" if ai_active else "#94a3b8"
    md(f"""
    <div class="topbar">
      <div>
        <h1>INDUSTRIAL AI · VMC Machine Monitoring System</h1>
        <div class="sub">Deep Learning Autoencoder · Predictive Maintenance · AI4I 2020 dataset</div>
      </div>
      <div class="chips">
        <span class="chip"><span class="dot" style="background:{sys_c}"></span>System Online</span>
        <span class="chip"><span class="dot" style="background:{mod_c}"></span>Autoencoder {'Loaded' if MODEL_READY else 'NOT loaded'}</span>
        <span class="chip"><span class="dot" style="background:#38bdf8"></span>1 Machine Monitored</span>
        <span class="chip"><span class="dot" style="background:{ai_c}"></span>Anomaly Detection {'Active' if ai_active else 'Paused'}</span>
        <span class="chip"><span class="dot" style="background:#fbbf24"></span>Simulated Data - No Hardware</span>
        <span class="chip">🕒 {now}</span>
      </div>
    </div>""")


def metric_card(title, value, description):
    md(f"""
    <div class="metric-card">
      <div class="metric-label">{title}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-desc">{description}</div>
    </div>""")


def section(title):
    md(f'<div class="section-title">{title}</div>')


# ==========================================================
# 8. SESSION STATE
# ==========================================================

for _key, _val in DEFAULT_INPUTS.items():
    st.session_state.setdefault(f"in_{_key}", _val)
st.session_state.setdefault("running", True)
st.session_state.setdefault("direction", "CW (M03)")
st.session_state.setdefault("view", "Isometric")
st.session_state.setdefault("xray", False)
st.session_state.setdefault("autorot", False)
st.session_state.setdefault("voice_on", True)
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_voice", "")
st.session_state.setdefault("tripped", False)
st.session_state.setdefault("trip_reason", "")
st.session_state.setdefault("trip_voice", "")
st.session_state.setdefault("trip_time", "")
st.session_state.setdefault("trip_count", 0)
st.session_state.setdefault("trips", [])
st.session_state.setdefault("autostop", True)
st.session_state.setdefault("autostop_ai", False)


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[f"in_{key}"] = value


# ==========================================================
# 9. SIDEBAR
# ==========================================================

st.sidebar.markdown("<h2 style='color:#fff;margin-bottom:0'>🏭 INDUSTRIAL AI</h2>"
                    "<p style='color:#8aa3be;margin-top:2px'>Predictive Maintenance</p>",
                    unsafe_allow_html=True)

page = st.sidebar.radio("NAVIGATION",
                        ["Machine Monitor", "Model Analytics", "Prediction History"],
                        key="page", label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("##### SYSTEM STATUS")


def status_row(ok, text):
    color = "#22c55e" if ok else "#ef4444"
    st.sidebar.markdown(f"<div style='color:#cfe0f2;font-size:13px;margin:4px 0'>"
                        f"<span style='color:{color}'>●</span>&nbsp; {text}</div>", unsafe_allow_html=True)


status_row(MODEL_READY, "Autoencoder model loaded" if MODEL_READY else "Autoencoder NOT loaded")
status_row(MODEL_READY, "Prediction engine ready" if MODEL_READY else "Prediction engine unavailable")
if not MODEL_READY:
    st.sidebar.caption(MODEL_ERROR)
st.sidebar.markdown("<div style='color:#fbbf24;font-size:13px;margin:4px 0'>●&nbsp; Data source: simulated / manual input</div>",
                    unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("##### MODEL INFO")
st.sidebar.markdown(
    f"<div style='color:#b9cde2;font-size:13px;line-height:1.7'>"
    f"Model: Autoencoder<br>Input features: 5<br>Architecture: 5-16-8-3-8-16-5<br>"
    f"Threshold: {f'{threshold:.6f}' if threshold is not None else 'n/a'}</div>",
    unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.toggle("Voice alerts", key="voice_on", help="Speaks warnings and critical alerts in the browser.")


# ==========================================================
# 10. PAGE: MACHINE MONITOR
# ==========================================================

def page_monitor():
    ss = st.session_state
    inputs = {k: ss[f"in_{k}"] for k in DEFAULT_INPUTS}

    # operator switched the spindle ON again -> clear the previous auto-stop
    if ss["running"] and ss["tripped"]:
        ss["tripped"] = False

    # ---------- AUTO-STOP check (runs on every slider change) ----------
    if ss["running"] and ss["autostop"]:
        probe = analyse(inputs, True, False)
        reasons = [a for a in probe["alerts"]
                   if a["level"] == 2 and (not a.get("ai") or ss["autostop_ai"])]
        if reasons:
            trip_machine(reasons, inputs, probe["readings"])

    running, tripped = ss["running"], ss["tripped"]
    active = running or tripped
    result = analyse(inputs, running, tripped)
    readings, levels, ai, alerts, overall = (result[k] for k in ("readings", "levels", "ai", "alerts", "overall"))

    show_header(result)

    # --- on-screen alert banner
    if tripped:
        md(f'<div class="alert-item alert-2" style="font-size:15px">🛑&nbsp; EMERGENCY STOP - the machine was stopped '
           f'automatically at {ss["trip_time"]}. Reason: {ss["trip_reason"]}. '
           f'Bring the values back to normal, then switch "Spindle running" ON to restart.</div>')
    elif alerts:
        top = alerts[0]
        cls = "alert-2" if top["level"] == 2 else "alert-1"
        icon = "🚨" if top["level"] == 2 else "⚠️"
        md(f'<div class="alert-item {cls}" style="font-size:15px">{icon}&nbsp; '
           f'{LEVEL_NAMES[top["level"]]}: {top["text"]}'
           f'{" (+%d more)" % (len(alerts) - 1) if len(alerts) > 1 else ""}</div>')

    # ================= row 1: 3D machine + controls =================
    clockwise = ss["direction"].startswith("CW")
    left, right = st.columns([3, 2], gap="medium")

    with left:
        v1, v2, v3 = st.columns([2.4, 1, 1.2])
        v1.radio("View", list(CAMERAS), key="view", horizontal=True, label_visibility="collapsed")
        v2.toggle("X-ray (see inside)", key="xray")
        v3.toggle("Auto-rotate view", key="autorot")

        fig = build_machine_figure(
            rpm=inputs["rpm"], running=running, clockwise=clockwise,
            lamp_level=overall if active else -1,
            coolant_pressure=readings["coolant"], xray=ss["xray"], view=ss["view"])
        render_machine(fig, inputs["rpm"], running, clockwise, overall, tripped, ss["autorot"])

    with right:
        with st.container(border=True):
            md('<div class="panel-title">Machine Controls</div>')
            c1, c2 = st.columns(2)
            c1.toggle("Spindle running", key="running")
            c2.radio("Spindle direction", ["CW (M03)", "CCW (M04)"], key="direction", horizontal=True,
                     label_visibility="collapsed")
            t1, t2 = st.columns(2)
            t1.toggle("Auto-stop on critical", key="autostop",
                      help="Stops the spindle automatically when any sensor reaches its CRITICAL limit.")
            t2.toggle("Also stop on AI anomaly", key="autostop_ai",
                      help="Also stop when the Autoencoder flags an anomaly (the model has low recall, so keep this optional).")

            md('<div class="panel-title" style="margin-top:8px">Sensor Inputs (Autoencoder features)</div>')
            labels = {"air": "Air Temperature [K]", "process": "Process Temperature [K]",
                      "rpm": "Rotational Speed [rpm]", "torque": "Torque [Nm]", "wear": "Tool Wear [min]"}
            for key in labels:
                lo, hi, step = INPUT_RANGES[key]
                st.slider(labels[key], lo, hi, step=step, key=f"in_{key}")

            md('<div class="panel-title" style="margin-top:8px">Simulated adjustment (not a model input)</div>')
            lo, hi, step = INPUT_RANGES["coolant_adj"]
            st.slider("Coolant pressure adjust [bar]", lo, hi, step=step, key="in_coolant_adj")

            p1, p2, p3, p4 = st.columns(4)
            p1.button("Normal", on_click=apply_preset, args=("Normal",), **STRETCH)
            p2.button("High speed", on_click=apply_preset, args=("High speed",), **STRETCH)
            p3.button("Overload", on_click=apply_preset, args=("Overload",), **STRETCH)
            p4.button("Pressure fault", on_click=apply_preset, args=("Pressure fault",), **STRETCH)
            md('<div class="note">Presets only fill the sliders. A critical preset will trigger the AUTO-STOP. '
               'The Autoencoder verdict always comes from the trained model.</div>')

    # ================= row 2: live sensor monitoring =================
    section("Live Sensor Monitoring")
    md('<div class="note" style="margin-top:-6px;margin-bottom:10px">Values follow the sliders instantly. '
       '<b>INPUT</b> = entered by you. <b>SIMULATED</b> = derived by a formula for visualisation '
       '(not hardware telemetry, not a model input).</div>')

    r1 = st.columns(4, gap="small")
    for col, key in zip(r1, ["air", "process", "torque", "wear"]):
        with col:
            sensor_card(key, readings[key], levels[key])

    r2 = st.columns(4, gap="small")
    with r2[0]:
        st.plotly_chart(rpm_gauge(inputs["rpm"], running, levels["rpm"]), key="rpm_gauge", **STRETCH,
                        config={"displayModeBar": False})
    with r2[1]:
        sensor_card("vibration", readings["vibration"], levels["vibration"])
    with r2[2]:
        sensor_card("coolant", readings["coolant"], levels["coolant"])
    with r2[3]:
        items = ""
        if not active:
            items = '<div class="alert-item alert-s">⏸ Spindle stopped - alerts paused</div>'
        elif not alerts:
            items = '<div class="alert-item alert-0">✓ All parameters within limits</div>'
        else:
            for a in alerts[:4]:
                cls = "alert-2" if a["level"] == 2 else "alert-1"
                items += f'<div class="alert-item {cls}">{"🚨" if a["level"] == 2 else "⚠️"} {a["text"]}</div>'
        md(f'<div class="sensor-card" style="height:auto;min-height:128px"><div class="sensor-label" '
           f'style="margin-bottom:8px">Active alerts</div>{items}</div>')

    # ================= row 3: operating-range charts =================
    section("Operating Ranges - Normal vs Overload")
    chart_titles = {"rpm": "Spindle speed (set value)", "torque": "Torque", "coolant": "Coolant pressure (simulated)",
                    "vibration": "Vibration (simulated)"}
    rc = st.columns(4, gap="small")
    for col, key in zip(rc, ["rpm", "torque", "coolant", "vibration"]):
        with col:
            with st.container(border=True):
                md(f'<div class="panel-title">{chart_titles[key]}</div>')
                st.plotly_chart(range_chart(key, readings[key]), key=f"range_{key}", **STRETCH,
                                config={"displayModeBar": False})
                md(f'<div class="note">{limits_text(SENSORS[key])}</div>')
    md('<div class="note" style="margin-top:6px">Green = normal, yellow = warning, red = overload / critical '
       '(auto-stop). These limits are demo values chosen for this project, not manufacturer specifications.</div>')

    # ================= row 4: live anomaly detection =================
    section("Live Anomaly Detection (Autoencoder)")
    with st.container(border=True):
        a_left, a_right = st.columns([3, 2], gap="large")

        with a_left:
            if not MODEL_READY:
                st.error("The trained model could not be loaded.")
                st.code(MODEL_ERROR or "Unknown error")
            elif not active:
                md('<div class="result result-idle">⏸ Analysis paused - the spindle is stopped</div>')
                md('<div class="note">Start the spindle to run the Autoencoder on the entered sensor values.</div>')
            else:
                err, thr = ai["error"], threshold
                scale_max = max(thr * 1.5, err * 1.15)
                e_pct, t_pct = min(100.0, err / scale_max * 100), thr / scale_max * 100
                bad = ai["abnormal"]
                bar_color = "#ef4444" if bad else "#22c55e"
                md(f"""
                <div class="ai-grid">
                  <div><div class="ai-label">Reconstruction error</div><div class="ai-big">{err:.6f}</div></div>
                  <div><div class="ai-label">Detection threshold</div><div class="ai-big">{thr:.6f}</div></div>
                </div>
                <div class="errbar"><div class="errfill" style="width:{e_pct:.1f}%;background:{bar_color}"></div>
                  <div class="thr" style="left:{t_pct:.1f}%"></div>
                  <div class="thrlabel" style="left:{t_pct:.1f}%">threshold</div></div>
                <div class="result {'result-bad' if bad else 'result-ok'}">
                  {'⚠ ANOMALOUS SENSOR PATTERN' if bad else '✓ NORMAL SENSOR PATTERN'}</div>""")

                ranked = sorted(zip(MODEL_FEATURES, ai["share"]), key=lambda t: -t[1])
                main = SENSORS[FEATURE_TO_KEY[ranked[0][0]]]["label"]
                if bad:
                    explanation = (f"The reconstruction error is {err / thr:.1f}x the learned threshold, so the Autoencoder "
                                   f"could not rebuild this sensor combination from what it learned as normal. "
                                   f"The largest contribution comes from <b>{main}</b>. Inspect the machine.")
                else:
                    explanation = (f"The reconstruction error is {err / thr * 100:.1f}% of the threshold, so this combination "
                                   f"resembles the normal patterns the Autoencoder was trained on. A normal result does not "
                                   f"guarantee that no fault exists.")
                md(f'<div class="note" style="font-size:13px;color:#b9cde2">{explanation}</div>')

            if st.button("Save this reading to history", disabled=not (MODEL_READY and active)):
                ss.history.append({
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Machine": MACHINE_NAME,
                    "Air Temperature (K)": inputs["air"],
                    "Process Temperature (K)": inputs["process"],
                    "Spindle Speed (RPM)": inputs["rpm"],
                    "Torque (Nm)": inputs["torque"],
                    "Tool Wear (min)": inputs["wear"],
                    "Vibration (mm/s, simulated)": readings["vibration"],
                    "Coolant Pressure (bar, simulated)": readings["coolant"],
                    "Reconstruction Error": round(ai["error"], 6),
                    "Threshold": round(threshold, 6),
                    "Prediction": "ANOMALOUS" if ai["abnormal"] else "NORMAL",
                })
                st.toast("Reading saved to session history")

        with a_right:
            md('<div class="panel-title">Error contribution per feature</div>')
            if MODEL_READY and active:
                for feat, share in ranked:
                    name = SENSORS[FEATURE_TO_KEY[feat]]["label"]
                    md(f'<div class="contrib"><span class="name">{name}</span>'
                       f'<span class="track"><div style="width:{share * 100:.1f}%"></div></span>'
                       f'<span>{share * 100:.0f}%</span></div>')
            else:
                md('<div class="note">Available while the machine is running or auto-stopped.</div>')
            md(f'<div class="note" style="margin-top:12px">⚠ <b>Experimental model.</b> On the held-out test set '
               f'recall is only <b>{recall * 100:.2f}%</b> (precision {precision * 100:.2f}%). Many real '
               f'failure-labelled records are NOT flagged, so treat an alert as a reason to inspect, '
               f'not as a confirmed failure.</div>')

    # voice alert (sidebar) - speaks only when the alert changes (or a new auto-stop happens)
    vmsg = ss["trip_voice"] if tripped else voice_message(alerts)
    with st.sidebar:
        voice_component(vmsg, ss["voice_on"], f"{ss['trip_count']}|{vmsg}")


# ==========================================================
# 11. PAGE: MODEL ANALYTICS
# ==========================================================

def page_analytics():
    show_header(None)

    section("Test-set Performance (actual results)")
    cols = st.columns(4)
    for col, card in zip(cols, [
        ("ACCURACY", f"{accuracy * 100:.2f}%", "Overall test accuracy"),
        ("PRECISION", f"{precision * 100:.2f}%", "Abnormal prediction precision"),
        ("RECALL", f"{recall * 100:.2f}%", "Actual failures detected"),
        ("F1 SCORE", f"{f1 * 100:.2f}%", "Precision / recall balance"),
    ]):
        with col:
            metric_card(*card)

    st.warning(
        f"Recall is low: the model flags {int(CONFUSION_MATRIX[1][1])} of "
        f"{int(CONFUSION_MATRIX[1].sum())} failure-labelled test observations. This is an experimental model; "
        f"an anomaly is an indicator for inspection, not a confirmed future failure.")

    section("Autoencoder Architecture")
    layers = [("INPUT", 5, "5 sensors", ""), ("DENSE", 16, "ReLU", ""), ("DENSE", 8, "ReLU", ""),
              ("BOTTLENECK", 3, "ReLU", "bottleneck"), ("DENSE", 8, "ReLU", ""), ("DENSE", 16, "ReLU", ""),
              ("OUTPUT", 5, "Linear", "")]
    nodes = '<span class="arrow">→</span>'.join(
        f'<div class="node {cls}" style="height:{56 + units * 3}px"><div class="t">{kind}</div>'
        f'<div class="n">{units}</div><div class="t">{act}</div></div>'
        for kind, units, act, cls in layers)
    params = f" · {model.count_params():,} parameters" if MODEL_READY else ""
    with st.container(border=True):
        md(f'<div class="arch">{nodes}</div>')
        md(f'<div class="note" style="text-align:center">Encoder (5 → 16 → 8 → 3) · Decoder (3 → 8 → 16 → 5) · '
           f'Adam · Mean Squared Error · EarlyStopping · ReduceLROnPlateau{params}</div>')

    section("Detection Threshold and Confusion Matrix")
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            md('<div class="panel-title">Confusion matrix (test set)</div>')
            heat = go.Figure(go.Heatmap(
                z=CONFUSION_MATRIX, x=["Predicted Normal", "Predicted Abnormal"],
                y=["Actual Normal", "Actual Abnormal"], text=CONFUSION_MATRIX, texttemplate="%{text}",
                textfont=dict(size=22), colorscale=[[0, "#14243a"], [0.5, "#1768ae"], [1, "#12b6c5"]],
                showscale=False))
            heat.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font=dict(color="white"), margin=dict(l=10, r=10, t=10, b=10),
                               yaxis=dict(autorange="reversed"))
            st.plotly_chart(heat, key="cm_heat", **STRETCH)
    with right:
        with st.container(border=True):
            md(f'<div class="panel-title">Reconstruction threshold = '
               f'{f"{threshold:.6f}" if threshold is not None else "n/a"} (99th percentile of normal validation errors)</div>')
            path = os.path.join(OUTPUT_DIR, "reconstruction_threshold.png")
            if os.path.exists(path):
                st.image(path)
            else:
                st.info("reconstruction_threshold.png not found in outputs/.")

    section("Training and Error Analysis")
    left, right = st.columns(2, gap="medium")
    for col, title, fname in ((left, "Training and validation loss", "training_loss.png"),
                              (right, "Reconstruction error distribution", "error_distribution.png")):
        with col:
            with st.container(border=True):
                md(f'<div class="panel-title">{title}</div>')
                path = os.path.join(OUTPUT_DIR, fname)
                if os.path.exists(path):
                    st.image(path)
                else:
                    st.info(f"{fname} not found in outputs/.")


# ==========================================================
# 12. PAGE: PREDICTION HISTORY
# ==========================================================

def page_history():
    show_header(None)
    section("Prediction History")
    md('<div class="note" style="margin-bottom:10px">Storage: <b>session-based</b>. Records live in memory only '
       'and are cleared when the browser tab is refreshed or the app restarts. Use the CSV export to keep them.</div>')

    if not st.session_state.history:
        st.info("No records yet. Open Machine Monitor and press 'Save this reading to history'.")
    else:
        df = pd.DataFrame(st.session_state.history)
        a, b, c = st.columns(3)
        with a:
            metric_card("TOTAL RECORDS", len(df), "Current session")
        with b:
            metric_card("NORMAL", int((df["Prediction"] == "NORMAL").sum()), "Normal predictions")
        with c:
            metric_card("ANOMALOUS", int((df["Prediction"] == "ANOMALOUS").sum()), "Anomaly predictions")
        st.markdown("")
        st.dataframe(df, hide_index=True, **STRETCH)
        st.download_button("Download history CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="industrial_prediction_history.csv", mime="text/csv")

    section("Safety Trip Log (automatic stops)")
    if st.session_state.trips:
        tdf = pd.DataFrame(st.session_state.trips)
        st.dataframe(tdf, hide_index=True, **STRETCH)
        st.download_button("Download trip log CSV", tdf.to_csv(index=False).encode("utf-8"),
                           file_name="industrial_trip_log.csv", mime="text/csv")
    else:
        st.info("No automatic stops yet. They are logged here when a sensor reaches its critical limit.")

    if st.session_state.history or st.session_state.trips:
        if st.button("Clear history and trip log"):
            st.session_state.history = []
            st.session_state.trips = []
            st.rerun()


# ==========================================================
# 13. ROUTER + FOOTER
# ==========================================================

if page == "Machine Monitor":
    page_monitor()
elif page == "Model Analytics":
    page_analytics()
else:
    page_history()

md("""
<div style="text-align:center;padding:18px;color:#6f89a6;font-size:12px">
  Industrial AI · Python | TensorFlow | Autoencoder | Streamlit | Plotly<br>
  Simulated sensor values - no physical CNC/VMC hardware is connected.
</div>""")