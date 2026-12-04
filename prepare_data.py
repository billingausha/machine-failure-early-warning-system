import streamlit as st
from datetime import datetime
from pathlib import Path
from collections import Counter
import csv
import io
import json

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Machine Failure Early Warning System",
    page_icon="M",
    layout="wide"
)

APP_DIR = Path(__file__).resolve().parent

# =========================================================
# SESSION STATE
# =========================================================

_SESSION_DEFAULTS = {
    "history": [],
    "last_result": None,
    "analysis_completed": False,
    "analysis_run_id": 0,
    "machine_profiles": {
        "CNC-001": {"type": "CNC Machine", "age": 3, "hours_per_day": 8},
        "CNC-002": {"type": "CNC Machine", "age": 5, "hours_per_day": 12},
        "PUMP-001": {"type": "Pump", "age": 4, "hours_per_day": 10},
        "MOTOR-001": {"type": "Motor", "age": 2, "hours_per_day": 8},
    }
}

for _key, _default in _SESSION_DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _default

# =========================================================
# CONSTANTS
# =========================================================

ALL_PARAMETERS = [
    "Air Temperature",
    "Process Temperature",
    "Vibration",
    "Pressure",
    "Rotation Speed",
    "Voltage",
    "Tool Wear"
]

# Centralized UI configuration keeps inputs, ranges and What-If controls
# consistent and avoids large if/elif blocks throughout the app.
PARAMETER_CONFIG = {
    "Air Temperature": {
        "label": "Air Temperature",
        "unit": "C",
        "min": 0.0, "max": 100.0, "step": 1.0,
        "default": 30.0,
    },
    "Process Temperature": {
        "label": "Process Temperature",
        "unit": "C",
        "min": 0.0, "max": 250.0, "step": 1.0,
        "default": 80.0,
    },
    "Vibration": {
        "label": "Vibration",
        "unit": "",
        "min": 0.0, "max": 150.0, "step": 1.0,
        "default": 30.0,
    },
    "Pressure": {
        "label": "Pressure",
        "unit": "",
        "min": 0.0, "max": 200.0, "step": 1.0,
        "default": 100.0,
    },
    "Rotation Speed": {
        "label": "Rotation Speed",
        "unit": "RPM",
        "min": 0.0, "max": 3000.0, "step": 10.0,
        "default": 450.0,
    },
    "Voltage": {
        "label": "Voltage",
        "unit": "V",
        "min": 0.0, "max": 300.0, "step": 1.0,
        "default": 180.0,
    },
    "Tool Wear": {
        "label": "Tool Wear",
        "unit": "minutes",
        "min": 0.0, "max": 400.0, "step": 1.0,
        "default": 50.0,
    },
}

NORMAL_DEFAULTS = {
    "Air Temperature": 30.0,
    "Process Temperature": 80.0,
    "Vibration": 30.0,
    "Pressure": 100.0,
    "Rotation Speed": 450.0,
    "Voltage": 180.0,
    "Tool Wear": 50.0
}

# These are normal values used when a selected parameter is not supported
# directly by the trained AI4I Random Forest model.
ML_BASELINE = {
    "Air Temperature": 30.0,
    "Process Temperature": 80.0,
    "Rotation Speed": 1500.0,
    "Tool Wear": 50.0
}

MODEL_FEATURE_INDEX = {
    "Air Temperature": 0,
    "Process Temperature": 1,
    "Rotation Speed": 2,
    "Tool Wear": 4
}

MODEL_FILE_NAME = "machine_ml_model.json"

# Realistic machine photos.
# Put your own photos in an "images" folder next to app.py using these names
# (.jpg, .jpeg, .png or .webp):
#   images/cnc_machine.jpg   images/pump.jpg   images/motor.jpg
# If a local photo is not found, the online photo below is used instead.
MACHINE_IMAGE_NAMES = {
    "CNC Machine": ["cnc_machine", "cnc"],
    "Pump": ["pump"],
    "Motor": ["motor"]
}

MACHINE_IMAGE_URLS = {
    "CNC Machine": "https://www.luban-pz.de/Media/public/Website/Detailbilder-quadratisch/Praezionszerspanung_Luban_Halbe_3-Achs-Fraesmaschine_Detail_c-Sebastian-Gotthardt.jpg?width=768",
    "Pump": "https://flowedgesolutionltd.com/pump.png",
    "Motor": "https://api.mdrivetech.vn/uploads/image/0d337118-d7fb-47da-ad51-c9a350fc77f2.png"
}

# =========================================================
# HELPER FUNCTIONS (UI / MODEL LOADING)
# =========================================================


def maintenance_due_text(priority, hours):
    """Return a simple maintenance timing message based on priority and cumulative runtime."""
    try:
        hours = float(hours or 0)
    except (TypeError, ValueError):
        hours = 0

    if priority == "Critical":
        return "Maintenance recommended immediately"
    if priority == "High":
        return "Maintenance recommended soon"
    if priority == "Medium":
        return "Schedule maintenance in the next maintenance window"
    if hours >= 16:
        return "Review maintenance timing for high daily utilization"
    return "Continue monitoring and follow the normal maintenance schedule"


def rerun_app():
    """Rerun the script (works on old and new Streamlit versions)."""
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def panel():
    """Bordered container (falls back to a plain container on old versions)."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def scroll_box(height):
    """Fixed-height scrolling container (plain container on old versions)."""
    try:
        return st.container(height=height)
    except TypeError:
        return st.container()


def get_machine_image(machine_type):
    """Return a local photo path if available, otherwise the online photo."""
    for folder in (APP_DIR / "images", APP_DIR, Path("images")):
        for name in MACHINE_IMAGE_NAMES.get(machine_type, []):
            for extension in (".jpg", ".jpeg", ".png", ".webp"):
                candidate = folder / f"{name}{extension}"
                if candidate.exists():
                    return str(candidate)

    return MACHINE_IMAGE_URLS[machine_type]


def find_model_path():
    for candidate in (Path(MODEL_FILE_NAME), APP_DIR / MODEL_FILE_NAME):
        if candidate.exists():
            return candidate
    return None


@st.cache_resource(show_spinner=False)
def load_ml_model(path_str, modified_time):
    """
    Load the already-trained model once and keep it in memory.
    The model is only re-read if the file itself changes on disk
    (modified_time is part of the cache key). It is never retrained.
    """
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================================================
# FUNCTIONS
# =========================================================

def calculate_parameter_risk(parameter, value):
    """Calculate an independent risk score for one parameter."""

    if parameter == "Air Temperature":
        if value <= 40:
            risk = (value / 40) * 20
        elif value <= 60:
            risk = 20 + ((value - 40) / 20) * 50
        else:
            risk = 70 + ((value - 60) / 100) * 30

    elif parameter == "Process Temperature":
        if value <= 110:
            risk = (value / 110) * 30
        elif value <= 150:
            risk = 30 + ((value - 110) / 40) * 40
        else:
            risk = 70 + ((value - 150) / 200) * 30

    elif parameter == "Vibration":
        if value <= 55:
            risk = (value / 55) * 25
        elif value <= 70:
            risk = 25 + ((value - 55) / 15) * 45
        else:
            risk = 70 + ((value - 70) / 100) * 30

    elif parameter == "Pressure":
        if 90 <= value <= 115:
            risk = 10
        elif 80 <= value < 90 or 115 < value <= 130:
            distance = max(90 - value, value - 115)
            risk = 10 + min((distance / 15) * 30, 30)
        elif 50 <= value < 80 or 130 < value <= 150:
            distance = max(80 - value, value - 130)
            risk = 40 + min((distance / 20) * 30, 30)
        else:
            risk = 70 + (abs(value - 150) / 100) * 30

    elif parameter == "Rotation Speed":
        if 350 <= value <= 600:
            risk = 10
        elif 250 <= value < 350 or 600 < value <= 700:
            distance = max(350 - value, value - 600)
            risk = 10 + min((distance / 100) * 30, 30)
        elif 200 <= value < 250 or 700 < value <= 800:
            distance = max(250 - value, value - 700)
            risk = 40 + min((distance / 100) * 30, 30)
        else:
            risk = 70 + (max(abs(value - 800), abs(value - 200)) / 500) * 30

    elif parameter == "Voltage":
        if 165 <= value <= 195:
            risk = 10
        elif 150 <= value < 165 or 195 < value <= 220:
            distance = max(165 - value, value - 195)
            risk = 10 + min((distance / 30) * 30, 30)
        elif 130 <= value < 150 or 220 < value <= 250:
            distance = max(150 - value, value - 220)
            risk = 40 + min((distance / 30) * 30, 30)
        else:
            risk = 70 + (abs(value - 250) / 100) * 30

    elif parameter == "Tool Wear":
        if value <= 100:
            risk = (value / 100) * 20
        elif value <= 150:
            risk = 20 + ((value - 100) / 50) * 30
        elif value <= 200:
            risk = 50 + ((value - 150) / 50) * 20
        else:
            risk = 70 + ((value - 200) / 200) * 30

    else:
        risk = 0

    return round(min(max(risk, 0), 100), 2)


def is_parameter_normal(parameter, value):
    """Check whether one parameter is at its project's normal default."""
    return value == NORMAL_DEFAULTS.get(parameter)


def get_parameter_status(parameter, value, actual_risk):
    """
    For display:
    - Normal/unchanged parameter -> 0% displayed risk
    - Changed parameter -> actual calculated risk
    This keeps the UI focused on which parameter changed.
    """
    if is_parameter_normal(parameter, value):
        return 0, "NORMAL"
    if actual_risk >= 80:
        return actual_risk, "CRITICAL"
    if actual_risk >= 60:
        return actual_risk, "HIGH RISK"
    if actual_risk >= 50:
        return actual_risk, "MODERATE RISK"
    if actual_risk >= 30:
        return actual_risk, "EARLY WARNING"
    return actual_risk, "NORMAL"


def build_reasons(parameters, values, parameter_risks, changed_parameters):
    reasons = []
    critical_parameters = []

    for parameter in parameters:
        value = values[parameter]
        risk = parameter_risks[parameter]

        if parameter not in changed_parameters:
            continue

        if parameter == "Air Temperature":
            if value > 60:
                critical_parameters.append(parameter)
                reasons.append("Air temperature is critically high.")
            elif value > 40:
                reasons.append("Air temperature is above the normal range.")

        elif parameter == "Process Temperature":
            if value > 150:
                critical_parameters.append(parameter)
                reasons.append("Process temperature is critically high.")
            elif value > 110:
                reasons.append("Process temperature is above the normal range.")

        elif parameter == "Vibration":
            if value > 70:
                critical_parameters.append(parameter)
                reasons.append("Vibration level is critically high.")
            elif value > 55:
                reasons.append("Abnormally high vibration detected.")

        elif parameter == "Pressure":
            if risk >= 80:
                critical_parameters.append(parameter)
                reasons.append("Pressure level is critically abnormal.")
            elif value < 90 or value > 115:
                reasons.append("Pressure is outside the normal range.")

        elif parameter == "Rotation Speed":
            if risk >= 80:
                critical_parameters.append(parameter)
                reasons.append("Rotation speed is critically abnormal.")
            elif value < 350 or value > 600:
                reasons.append("Rotation speed is outside the normal range.")

        elif parameter == "Voltage":
            if risk >= 80:
                critical_parameters.append(parameter)
                reasons.append("Voltage level is critically abnormal.")
            elif value < 165 or value > 195:
                reasons.append("Voltage is outside the normal range.")

        elif parameter == "Tool Wear":
            if value > 200:
                critical_parameters.append(parameter)
                reasons.append("Tool wear is critically high.")
            elif value > 100:
                reasons.append("High tool wear detected.")

    if not reasons:
        reasons.append("All selected parameters are at their normal values.")

    return reasons, critical_parameters


def predict_tree(node, features):
    """Predict one probability from one custom Random Forest tree."""
    if "leaf" in node:
        return float(node.get("probability", node["leaf"]))

    feature_index = node["feature"]
    threshold = node["threshold"]

    if features[feature_index] <= threshold:
        return predict_tree(node["left"], features)

    return predict_tree(node["right"], features)


def predict_forest(model, features):
    """Average predictions from all trees."""
    trees = model.get("trees", [])

    if not trees:
        return 0.0

    predictions = [
        predict_tree(tree, features)
        for tree in trees
    ]

    return sum(predictions) / len(predictions)


def run_ml_prediction(parameters, values):
    """
    Run the trained AI4I Random Forest.
    Unselected model features use safe baseline values.

    The model is loaded once (cached) and is NOT retrained. The feature
    vector is rebuilt from the current input values on every call, so each
    analysis produces a fresh prediction.
    """

    model_path = find_model_path()

    if model_path is None:
        return None, None, "machine_ml_model.json not found."

    try:
        model = load_ml_model(str(model_path), model_path.stat().st_mtime)

        features = [
            30.0 + 273.15,  # Air Temperature in Kelvin
            80.0 + 273.15,  # Process Temperature in Kelvin
            1500.0,         # Rotation Speed
            40.0,           # Torque
            50.0            # Tool Wear
        ]

        for parameter in parameters:
            if parameter in MODEL_FEATURE_INDEX:
                index = MODEL_FEATURE_INDEX[parameter]
                value = values[parameter]

                if parameter in ["Air Temperature", "Process Temperature"]:
                    value = value + 273.15

                features[index] = value

        probability = predict_forest(model, features)
        probability_pct = max(0.0, min(1.0, probability)) * 100

        supported = [
            p for p in parameters
            if p in MODEL_FEATURE_INDEX
        ]

        unsupported = [
            p for p in parameters
            if p not in MODEL_FEATURE_INDEX
        ]

        return probability_pct, supported, unsupported

    except Exception as e:
        return None, None, str(e)


def get_status(risk):
    """Return the standard five-level machine risk classification."""
    thresholds = (
        (80, "CRITICAL"),
        (60, "HIGH RISK"),
        (50, "MODERATE RISK"),
        (30, "EARLY WARNING"),
    )
    return next((label for threshold, label in thresholds if risk >= threshold), "NORMAL")


# Backward-compatible name used by the What-If section.
get_risk_level = get_status


def get_recommendation(status):
    if status == "CRITICAL":
        return (
            "Stop the machine if possible and perform immediate "
            "inspection and maintenance."
        )

    if status == "HIGH RISK":
        return (
            "Schedule maintenance as soon as possible and inspect "
            "the high-risk parameters."
        )

    if status == "MODERATE RISK":
        return (
            "Plan preventive maintenance and closely monitor the "
            "machine condition."
        )

    if status == "EARLY WARNING":
        return (
            "Monitor the abnormal parameter and schedule a routine "
            "inspection if the risk continues to increase."
        )

    return (
        "Machine is operating within acceptable conditions. "
        "Continue regular monitoring."
    )


def get_rul(risk):
    """Return a risk-based prototype RUL display.

    Normal machines do not get an arbitrary fixed day count; the UI reports
    that no immediate degradation is detected.
    """
    if risk < 30:
        return "Healthy - No immediate degradation detected"
    if risk < 50:
        return "Approximately 20-30 days"
    if risk < 60:
        return "Approximately 10-20 days"
    if risk < 80:
        return "Approximately 3-10 days"
    return "Less than 3 days / Immediate maintenance"


def get_health_score(risk):
    return round(max(0, min(100, 100 - risk)))


def get_maintenance_priority(status, critical_parameters, changed_parameters):
    if status == "CRITICAL":
        return "[CRITICAL] Immediate", "Immediate inspection / maintenance required."
    if status == "HIGH RISK":
        return "[CRITICAL] High", "Maintenance should be scheduled as soon as possible."
    if status == "MODERATE RISK":
        return "[MODERATE] Medium", "Plan preventive maintenance and monitor closely."
    if status == "EARLY WARNING":
        return "[WARNING] Low", "Monitor the changed parameter and plan routine inspection."
    return "[NORMAL] Routine", "Continue normal monitoring and scheduled maintenance."


def get_smart_alert(status, changed_parameters, critical_parameters, risk):
    if status == "CRITICAL":
        return f"[ALERT] Critical alert: failure risk is {risk}%. Immediate maintenance is recommended."
    if status == "HIGH RISK":
        return f"[WARNING] High-risk alert: failure risk is {risk}%. Maintenance should be scheduled soon."
    if status == "MODERATE RISK":
        return f"[MODERATE] Moderate alert: failure risk is {risk}%. Preventive maintenance should be planned."
    if status == "EARLY WARNING":
        names = ", ".join(changed_parameters) if changed_parameters else "selected parameters"
        return f"[WARNING] Early warning: abnormal values detected in {names}. Continue close monitoring."
    return "[NORMAL] No active alert: selected parameters are within the normal condition."


def parameter_priority(parameter, risk):
    if risk >= 80:
        return "Immediate"
    if risk >= 60:
        return "High"
    if risk >= 50:
        return "Medium"
    if risk >= 30:
        return "Low"
    return "Normal"


def get_ml_feature_importance():
    model_path = find_model_path()

    if model_path is None:
        return None

    try:
        model = load_ml_model(str(model_path), model_path.stat().st_mtime)

        feature_names = {
            0: "Air Temperature",
            1: "Process Temperature",
            2: "Rotation Speed",
            3: "Torque",
            4: "Tool Wear"
        }

        split_counts = {
            name: 0
            for name in feature_names.values()
        }

        def count_splits(node):
            if "leaf" in node:
                return

            index = node.get("feature")

            if index in feature_names:
                split_counts[feature_names[index]] += 1

            count_splits(node["left"])
            count_splits(node["right"])

        for tree in model.get("trees", []):
            count_splits(tree)

        total = sum(split_counts.values())

        if total == 0:
            return {}

        return {
            name: round((count / total) * 100)
            for name, count in sorted(
                split_counts.items(),
                key=lambda x: x[1],
                reverse=True
            )
        }

    except Exception:
        return None


def maintenance_details(critical_parameters):
    """Return targeted maintenance actions for critical parameters."""
    actions = {
        "Vibration": "Inspect bearings, shafts and rotating components.",
        "Pressure": "Inspect pressure system, valves and possible leakage.",
        "Voltage": "Inspect electrical connections and power supply.",
        "Rotation Speed": "Inspect motor speed and rotating components.",
        "Tool Wear": "Inspect or replace the cutting tool.",
        "Air Temperature": "Check the cooling and ventilation system.",
        "Process Temperature": "Check the heating and cooling system.",
    }
    return [actions[p] for p in critical_parameters if p in actions]


def estimate_maintenance_cost(priority, machine_type):
    """Estimate maintenance costs for the existing maintenance-planning section."""
    cost_by_machine = {
        "CNC Machine": {"preventive": 250, "breakdown": 900, "emergency": 1500},
        "Pump": {"preventive": 150, "breakdown": 600, "emergency": 1000},
        "Motor": {"preventive": 120, "breakdown": 500, "emergency": 850},
    }
    costs = cost_by_machine.get(machine_type, {"preventive": 150, "breakdown": 600, "emergency": 1000})
    recommended = {
        "[NORMAL] Routine": costs["preventive"],
        "[WARNING] Low": costs["preventive"],
        "[MODERATE] Medium": costs["breakdown"],
        "[CRITICAL] High": costs["breakdown"],
        "[CRITICAL] Immediate": costs["emergency"],
    }.get(priority, costs["preventive"])
    return costs["preventive"], costs["breakdown"], costs["emergency"], recommended


# =========================================================
# ADVANCED PROJECT FEATURES
# =========================================================

MACHINE_PROFILE_DEFAULTS = {
    "CNC-001": {"type": "CNC Machine", "age": 3, "hours_per_day": 8},
    "CNC-002": {"type": "CNC Machine", "age": 5, "hours_per_day": 12},
    "CNC-003": {"type": "CNC Machine", "age": 4, "hours_per_day": 10},
    "PUMP-001": {"type": "Pump", "age": 4, "hours_per_day": 10},
    "MOTOR-001": {"type": "Motor", "age": 2, "hours_per_day": 8},
}

FAILURE_SCENARIOS = {
    "Excessive Tool Wear": {
        "Tool Wear": 230,
        "message": "Tool wear is pushed into a critical condition."
    },
    "High Temperature": {
        "Air Temperature": 70,
        "Process Temperature": 165,
        "message": "Temperature stress is increased."
    },
    "High Vibration": {
        "Vibration": 90,
        "message": "Abnormal vibration is introduced."
    },
    "High Pressure": {
        "Pressure": 145,
        "message": "Pressure is moved outside the normal operating range."
    },
    "Electrical Stress": {
        "Voltage": 240,
        "message": "Voltage is moved outside the normal electrical range."
    },
    "Combined Mechanical Stress": {
        "Vibration": 90,
        "Rotation Speed": 850,
        "Tool Wear": 220,
        "message": "Multiple mechanical stress conditions are introduced."
    },
}


def calculate_degradation(records):
    """Return a simple trend classification from recent risk history."""
    if len(records) < 2:
        return "INSUFFICIENT DATA", 0.0

    recent = records[-6:]
    risks = [float(item["risk"]) for item in recent]
    change = risks[-1] - risks[0]

    if change >= 20:
        return "RAPIDLY DEGRADING", round(change, 1)
    if change >= 8:
        return "DEGRADING", round(change, 1)
    if change <= -8:
        return "IMPROVING", round(change, 1)
    return "STABLE", round(change, 1)


def latest_machine_records(history, machine_id):
    return [
        item for item in history
        if item.get("machine_id") == machine_id
    ]


def machine_latest_status(history, machine_id):
    records = latest_machine_records(history, machine_id)
    if not records:
        return "NOT ANALYZED", 0
    last = records[-1]
    return last.get("status", "UNKNOWN"), int(last.get("risk", 0))


def scenario_risk(parameters, values):
    """Rule-based risk used only for scenario simulation."""
    safe_values = dict(values)

    # Fill any missing parameter with its configured/default value.
    for parameter in parameters:
        if parameter not in safe_values:
            if parameter in NORMAL_DEFAULTS:
                safe_values[parameter] = NORMAL_DEFAULTS[parameter]
            elif parameter in PARAMETER_CONFIG:
                safe_values[parameter] = PARAMETER_CONFIG[parameter]["default"]

    risks = {
        p: calculate_parameter_risk(p, safe_values[p])
        for p in parameters
        if p in safe_values
    }
    overall = round(sum(risks.values()) / len(risks)) if risks else 0
    if any(value >= 80 for value in risks.values()):
        overall = max(overall, 80)
    return min(max(overall, 0), 100), risks


def render_advanced_features(machine_id, machine_type, machine_age, operating_hours_per_day_per_day):
    """Render the project's advanced decision-support modules."""
    st.divider()
    st.header("[FLEET] Advanced Predictive Maintenance Center")

    profile = st.session_state.machine_profiles.get(
        machine_id,
        {"type": machine_type, "age": machine_age, "hours_per_day": operating_hours_per_day_per_day}
    )

    machine_records = latest_machine_records(
        st.session_state.history,
        machine_id
    )

    # -----------------------------------------------------
    # Fleet / multi-machine overview
    # -----------------------------------------------------
    st.subheader("[FLEET] Multi-Machine Fleet Overview")
    st.caption(
        "Monitor multiple registered machines from one dashboard and identify "
        "which machine needs attention first."
    )

    fleet_rows = []
    for mid, pdata in st.session_state.machine_profiles.items():
        status, risk = machine_latest_status(st.session_state.history, mid)
        if status == "NOT ANALYZED":
            status = "READY"
        fleet_rows.append(
            f"**{mid}** | {pdata['type']} | Age: {pdata['age']} yrs | "
            f"Hours/day: {pdata['hours_per_day']:g} | Risk: **{risk}%** | **{status}**"
        )

    with scroll_box(220):
        st.markdown("  \n".join(fleet_rows))

    fleet_risks = [
        machine_latest_status(st.session_state.history, mid)[1]
        for mid in st.session_state.machine_profiles
        if latest_machine_records(st.session_state.history, mid)
    ]

    if fleet_risks:
        worst_risk = max(fleet_risks)
        worst_machine = next(
            mid for mid in st.session_state.machine_profiles
            if machine_latest_status(st.session_state.history, mid)[1] == worst_risk
        )
        st.warning(
            f"[WARNING] Highest current fleet risk: **{worst_machine} - {worst_risk}%**"
        )
    else:
        st.info("Run analyses on machines to populate the fleet risk overview.")

    # -----------------------------------------------------
    # Degradation analysis
    # -----------------------------------------------------
    st.subheader("[TREND] Machine Degradation Analysis")

    trend, change = calculate_degradation(machine_records)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.metric("Recent Predictions", len(machine_records))
    with d2:
        st.metric("Risk Change", f"{change:+.1f}%")
    with d3:
        st.metric("Condition Trend", trend)

    if len(machine_records) >= 2:
        recent_risks = [item["risk"] for item in machine_records[-10:]]
        st.line_chart(recent_risks, height=220)
        if trend == "RAPIDLY DEGRADING":
            st.error("[ALERT] Rapid degradation detected. Maintenance should be prioritized.")
        elif trend == "DEGRADING":
            st.warning("[WARNING] Machine condition is gradually degrading.")
        elif trend == "IMPROVING":
            st.success("[OK] Machine condition is improving.")
        else:
            st.info("[INFO] Machine condition is currently stable.")
    else:
        st.info(
            "At least 2 predictions for this machine are needed to calculate "
            "a degradation trend."
        )

    # -----------------------------------------------------
    # Failure scenario simulator
    # -----------------------------------------------------
    st.subheader("[ALERT] Failure Scenario Simulator")
    st.caption(
        "Simulate common failure conditions before they occur. "
        "This module does not retrain the ML model."
    )

    scenario = st.selectbox(
        "Choose a failure scenario",
        list(FAILURE_SCENARIOS.keys()),
        key=f"scenario_{machine_id}"
    )

    scenario_data = FAILURE_SCENARIOS[scenario]
    # Always build a complete parameter set.
    # The selected analysis may contain only a few parameters, but the
    # scenario simulator needs every parameter it evaluates.
    raw_analysis_values = dict(
        st.session_state.get("analysis_values", {})
    )

    base_values = {
        parameter: raw_analysis_values.get(
            parameter,
            NORMAL_DEFAULTS.get(parameter, PARAMETER_CONFIG[parameter]["default"])
        )
        for parameter in ALL_PARAMETERS
        if parameter in PARAMETER_CONFIG
    }

    scenario_values = dict(base_values)

    # Apply the selected failure scenario on top of the complete
    # parameter set.
    for parameter, forced_value in scenario_data.items():
        if parameter in PARAMETER_CONFIG:
            scenario_values[parameter] = min(
                max(
                    forced_value,
                    PARAMETER_CONFIG[parameter]["min"]
                ),
                PARAMETER_CONFIG[parameter]["max"]
            )

    # Use all configured parameters so a missing optional UI input
    # can never cause a KeyError.
    scenario_parameters = [
        parameter for parameter in ALL_PARAMETERS
        if parameter in PARAMETER_CONFIG
    ]

    current_scenario_risk, _ = scenario_risk(
        scenario_parameters,
        base_values
    )
    simulated_scenario_risk, _ = scenario_risk(
        scenario_parameters,
        scenario_values
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        st.metric("Current Risk", f"{current_scenario_risk}%")
    with s2:
        st.metric(
            "Scenario Risk",
            f"{simulated_scenario_risk}%",
            delta=f"{simulated_scenario_risk - current_scenario_risk:+d}%"
        )
    with s3:
        st.metric(
            "Risk Increase",
            f"{max(0, simulated_scenario_risk - current_scenario_risk)}%"
        )

    if simulated_scenario_risk >= 80:
        st.error(f"[ALERT] CRITICAL SCENARIO - {scenario}")
    elif simulated_scenario_risk >= 60:
        st.warning(f"[CRITICAL] HIGH-RISK SCENARIO - {scenario}")
    elif simulated_scenario_risk >= 30:
        st.warning(f"[WARNING] EARLY WARNING SCENARIO - {scenario}")
    else:
        st.success(f"[NORMAL] LOW-RISK SCENARIO - {scenario}")

    st.info(f"Scenario meaning: {scenario_data['message']}")

    # -----------------------------------------------------
    # Maintenance scheduler + cost estimator
    # -----------------------------------------------------
    st.subheader("[MAINTENANCE] Maintenance Planner")

    current_risk = (
        machine_records[-1]["risk"]
        if machine_records
        else st.session_state.get("analysis_risk", 0)
    )
    current_status = get_status(current_risk)
    priority, priority_text = get_maintenance_priority(
        current_status,
        [],
        []
    )
    due = maintenance_due_text(priority, operating_hours_per_day_per_day)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Maintenance Priority", priority)
    with m2:
        st.metric("Recommended Schedule", due)
    with m3:
        st.metric("Operating Hours per Day", f"{operating_hours_per_day_per_day:g} hrs/day")

    st.info(
        f"**Planning recommendation:** {priority_text} "
        f"Suggested timing: **{due}**."
    )

    preventive, breakdown, emergency, recommended = estimate_maintenance_cost(
        priority,
        machine_type
    )


    # -----------------------------------------------------
    # Maintenance log
    # -----------------------------------------------------


# =========================================================
# ANALYSIS (runs only when the Analyze Machine button is clicked)
# =========================================================

def inputs_match_last_analysis(machine_type, machine_id, machine_age, operating_hours_per_day_per_day, parameters, values):
    """
    True when the current machine, selected parameters and every parameter
    value are identical to what was used in the last completed analysis.
    While this is True the Analyze Machine button stays hidden.
    """
    if not st.session_state.get("analysis_completed", False):
        return False

    if st.session_state.get("analysis_machine") != machine_type or st.session_state.get("analysis_machine_id") != machine_id:
        return False

    if st.session_state.get("analysis_machine_age") != machine_age:
        return False

    if st.session_state.get("analysis_operating_hours_per_day_per_day") != operating_hours_per_day_per_day:
        return False

    snapshot = st.session_state.get("analysis_values") or {}

    if set(snapshot.keys()) != set(parameters):
        return False

    return all(
        values[parameter] == snapshot[parameter]
        for parameter in parameters
    )


def analyze_machine(machine_type, parameters, values, machine_id="MACHINE-001", machine_age=0, operating_hours_per_day_per_day=8):
    """
    Run a complete, fresh analysis from the CURRENT input values.
    Nothing from a previous prediction is reused.
    """

    # -----------------------------------------------------
    # Independent parameter risk calculation
    # -----------------------------------------------------

    parameter_risks = {}

    for parameter in parameters:
        parameter_risks[parameter] = calculate_parameter_risk(
            parameter,
            values[parameter]
        )

    # -----------------------------------------------------
    # Find exactly which selected parameters were changed
    # -----------------------------------------------------

    changed_parameters = [
        parameter
        for parameter in parameters
        if not is_parameter_normal(
            parameter,
            values[parameter]
        )
    ]

    # -----------------------------------------------------
    # If all selected values are normal defaults:
    # force overall risk and every displayed parameter risk to 0.
    # -----------------------------------------------------

    all_selected_defaults = (
        bool(parameters)
        and len(changed_parameters) == 0
    )

    # Normal-condition predictions skip ML, but the result section
    # still references these variables.
    ml_probability_pct = None
    supported_selected = []
    unsupported_selected = []
    ml_error = None

    if all_selected_defaults:
        final_risk = 0
        displayed_parameter_risks = {
            parameter: 0
            for parameter in parameters
        }
        parameter_statuses = {
            parameter: "NORMAL"
            for parameter in parameters
        }

        reasons = [
            "All selected parameters are at their normal default values."
        ]

        critical_parameters = []

    else:
        # -------------------------------------------------
        # Individual display risks
        # Unchanged normal parameters show 0%.
        # Changed parameter shows only its own risk.
        # -------------------------------------------------

        displayed_parameter_risks = {}
        parameter_statuses = {}

        for parameter in parameters:
            display_risk, parameter_status = get_parameter_status(
                parameter,
                values[parameter],
                parameter_risks[parameter]
            )

            displayed_parameter_risks[parameter] = display_risk
            parameter_statuses[parameter] = parameter_status

        # -------------------------------------------------
        # Explanation
        # -------------------------------------------------

        reasons, critical_parameters = build_reasons(
            parameters,
            values,
            parameter_risks,
            changed_parameters
        )

        # -------------------------------------------------
        # Overall rule-based risk
        # Uses actual risks, not the display-only zeroing.
        # -------------------------------------------------

        rule_based_risk = (
            sum(parameter_risks.values()) / len(parameter_risks)
        )

        if critical_parameters:
            rule_based_risk = max(rule_based_risk, 80)

        rule_based_risk = min(
            round(rule_based_risk),
            100
        )

        # -------------------------------------------------
        # Random Forest prediction (already-trained model,
        # fresh feature vector from the current values)
        # -------------------------------------------------

        ml_result = run_ml_prediction(
            parameters,
            values
        )

        if ml_result[0] is not None:
            ml_probability_pct = ml_result[0]
            supported_selected = ml_result[1]
            unsupported_selected = ml_result[2]

            # Combine ML probability and selected-parameter
            # condition analysis.
            final_risk = round(
                (ml_probability_pct * 0.6)
                + (rule_based_risk * 0.4)
            )

            # If a parameter is critically abnormal, don't let
            # the combined score hide the critical condition.
            if critical_parameters:
                final_risk = max(final_risk, 80)

        else:
            ml_probability_pct = None
            supported_selected = []
            unsupported_selected = []
            ml_error = ml_result[2]
            final_risk = rule_based_risk

        final_risk = min(max(final_risk, 0), 100)

    status = get_status(final_risk)
    recommendation = get_recommendation(status)
    rul = get_rul(final_risk)
    health_score = get_health_score(final_risk)
    priority, priority_text = get_maintenance_priority(
        status, critical_parameters, changed_parameters
    )
    smart_alert = get_smart_alert(
        status, changed_parameters, critical_parameters, final_risk
    )

    record = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "machine_id": machine_id,
        "machine": machine_type,
        "machine_age": machine_age,
        "operating_hours_per_day_per_day": operating_hours_per_day_per_day,
        "risk": final_risk,
        "status": status
    }

    for parameter in parameters:
        record[parameter] = values[parameter]

    result = {
        "machine_id": machine_id,
        "machine_age": machine_age,
        "operating_hours_per_day_per_day": operating_hours_per_day_per_day,
        "machine": machine_type,
        "parameters": list(parameters),
        "values": dict(values),
        "parameter_risks": parameter_risks,
        "displayed_parameter_risks": displayed_parameter_risks,
        "parameter_statuses": parameter_statuses,
        "changed_parameters": changed_parameters,
        "risk": final_risk,
        "status": status,
        "rul": rul,
        "reasons": reasons,
        "critical_parameters": critical_parameters,
        "recommendation": recommendation,
        "ml_probability": ml_probability_pct,
        "ml_error": ml_error,
        "supported_selected": supported_selected if not all_selected_defaults else [],
        "unsupported_selected": unsupported_selected if not all_selected_defaults else [],
        "health_score": health_score,
        "priority": priority,
        "priority_text": priority_text,
        "smart_alert": smart_alert,
        "record": record
    }

    result["reports"] = build_reports(result)

    return result


def build_reports(r):
    """Build the TXT, CSV and PDF reports for one analysis result."""

    machine_type = r["machine"]
    parameters = r["parameters"]
    values = r["values"]
    displayed_parameter_risks = r["displayed_parameter_risks"]
    parameter_statuses = r["parameter_statuses"]
    parameter_risks = r["parameter_risks"]
    final_risk = r["risk"]
    status = r["status"]
    health_score = r["health_score"]
    priority = r["priority"]
    rul = r["rul"]
    reasons = r["reasons"]
    smart_alert = r["smart_alert"]
    recommendation = r["recommendation"]
    record = r["record"]

    # ---------------- TXT ----------------
    report_lines = [
        "MACHINE FAILURE EARLY WARNING SYSTEM",
        "=" * 45,
        f"Time: {record['time']}",
        f"Machine ID: {r.get("machine_id", "N/A")}",
        f"Machine: {machine_type}",
        f"Machine Age: {r.get("machine_age", 0)} years",
        f"Operating Hours per Day: {r.get("operating_hours_per_day_per_day", 8):g} hrs/day",
        f"Failure Risk: {final_risk}%",
        f"Risk Level: {status}",
        f"Machine Health Score: {health_score}/100",
        f"Maintenance Priority: {priority}",
        f"Estimated RUL: {rul}",
        "",
        "SELECTED PARAMETERS",
        "-" * 25
    ]

    for parameter in parameters:
        report_lines.append(
            f"{parameter}: {values[parameter]} | "
            f"Risk: {round(displayed_parameter_risks[parameter])}% | "
            f"Status: {parameter_statuses[parameter]}"
        )

    report_lines.extend(["", "WHY THIS RESULT?", "-" * 25])
    report_lines.extend(reasons)
    report_lines.extend([
        "",
        "SMART ALERT",
        "-" * 25,
        smart_alert,
        "",
        "MAINTENANCE RECOMMENDATION",
        "-" * 25,
        recommendation,
        "",
        "MODEL",
        "-" * 25,
        "Algorithm: Random Forest",
        "Test Accuracy: 97.6%",
        "Dataset: AI4I 2020 Predictive Maintenance Dataset"
    ])

    report_text = "\n".join(report_lines)

    # ---------------- CSV ----------------
    csv_buffer = io.StringIO()
    csv_writer = csv.writer(csv_buffer)
    csv_writer.writerow([
        "Time", "Machine ID", "Machine", "Machine Age", "Operating Hours per Day",
        "Failure Risk", "Risk Level", "Health Score", "Maintenance Priority", "Estimated RUL"
    ])
    csv_writer.writerow([
        record["time"], record.get("machine_id", "N/A"), machine_type,
        record.get("machine_age", 0), record.get("operating_hours_per_day_per_day", 8),
        final_risk, status, health_score, priority, rul
    ])
    csv_writer.writerow([])
    csv_writer.writerow(["Parameter", "Value", "Risk", "Status", "Priority"])
    for parameter in parameters:
        csv_writer.writerow([
            parameter, values[parameter],
            round(displayed_parameter_risks[parameter]),
            parameter_statuses[parameter],
            parameter_priority(parameter, parameter_risks[parameter])
        ])

    csv_text = csv_buffer.getvalue()

    # ---------------- PDF (reportlab when available) ----------------
    pdf_bytes = None
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.lib.units import mm

        pdf_buffer = io.BytesIO()
        pdf = canvas.Canvas(pdf_buffer, pagesize=A4)
        width, height = A4
        y = [height - 20 * mm]

        def pdf_line(text, size=10, gap=5):
            if y[0] < 20 * mm:
                pdf.showPage()
                y[0] = height - 20 * mm
            pdf.setFont("Helvetica", size)
            pdf.drawString(20 * mm, y[0], str(text)[:115])
            y[0] -= gap * mm

        pdf_line("Machine Failure Early Warning System", 16, 8)
        pdf_line(f"Machine ID: {r.get("machine_id", "N/A")}")
        pdf_line(f"Machine: {machine_type}")
        pdf_line(f"Machine Age: {r.get("machine_age", 0)} years")
        pdf_line(f"Operating Hours per Day: {r.get("operating_hours_per_day_per_day", 8):g} hrs/day")
        pdf_line(f"Failure Risk: {final_risk}%")
        pdf_line(f"Risk Level: {status}")
        pdf_line(f"Machine Health Score: {health_score}/100")
        pdf_line(f"Maintenance Priority: {priority}")
        pdf_line(f"Estimated RUL: {rul}")
        pdf_line("", 10, 3)
        pdf_line("Parameters", 12, 6)
        for parameter in parameters:
            pdf_line(
                f"{parameter}: {values[parameter]} | Risk: {round(displayed_parameter_risks[parameter])}% | {parameter_statuses[parameter]}",
                9, 5
            )
        pdf_line("", 10, 3)
        pdf_line("Why this result?", 12, 6)
        for reason in reasons:
            pdf_line("- " + reason, 9, 5)
        pdf_line("", 10, 3)
        pdf_line("Maintenance recommendation", 12, 6)
        pdf_line(recommendation, 9, 5)
        pdf_line("", 10, 3)
        pdf_line("Smart alert", 12, 6)
        pdf_line(smart_alert, 9, 5)
        pdf.save()
        pdf_bytes = pdf_buffer.getvalue()
    except Exception:
        pdf_bytes = None

    return report_text, csv_text, pdf_bytes


def render_results(r):
    """Display the stored result of the last completed analysis."""

    final_risk = r["risk"]
    status = r["status"]
    parameters = r["parameters"]
    values = r["values"]
    changed_parameters = r["changed_parameters"]
    displayed_parameter_risks = r["displayed_parameter_risks"]
    parameter_statuses = r["parameter_statuses"]
    reasons = r["reasons"]
    rul = r["rul"]
    recommendation = r["recommendation"]
    critical_parameters = r["critical_parameters"]
    health_score = r["health_score"]
    priority = r["priority"]
    priority_text = r["priority_text"]
    smart_alert = r["smart_alert"]

    st.subheader("2. Prediction Result")

    if status == "CRITICAL":
        st.error(f"[ALERT] CRITICAL - {final_risk}%")
    elif status == "HIGH RISK":
        st.error(f"[CRITICAL] HIGH RISK - {final_risk}%")
    elif status == "MODERATE RISK":
        st.warning(f"[MODERATE] MODERATE RISK - {final_risk}%")
    elif status == "EARLY WARNING":
        st.warning(f"[WARNING] EARLY WARNING - {final_risk}%")
    else:
        st.success(f"[NORMAL] NORMAL - {final_risk}%")

    if r.get("ml_error"):
        st.caption(
            f"ML model unavailable ({r['ml_error']}) - rule-based risk was used."
        )

    # ---------------- Risk gauge ----------------
    st.subheader("[TARGET] Risk Gauge")
    st.progress(min(max(int(final_risk), 0), 100))
    st.caption(
        "0-29% Normal | 30-49% Early Warning | 50-59% Moderate | 60-79% High Risk | 80-100% Critical"
    )

    # ---------------- Summary metrics ----------------
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("Failure Risk", f"{final_risk}%")

    with m2:
        st.metric("Machine Health Score", f"{health_score}/100")

    with m3:
        st.metric("Estimated RUL", rul)

    with m4:
        st.metric("Maintenance Priority", priority)

    # ---------------- Smart alert ----------------
    st.subheader("[ALERT] Smart Alert")
    if status in ["CRITICAL", "HIGH RISK"]:
        st.error(smart_alert)
    elif status in ["MODERATE RISK", "EARLY WARNING"]:
        st.warning(smart_alert)
    else:
        st.success(smart_alert)

    # ---------------- Machine health score ----------------
    st.subheader("[HEALTH] Machine Health Score")
    st.progress(health_score)
    st.caption(f"Health score = 100 - failure risk. Current condition: {status}.")

    # ---------------- Parameter change analysis ----------------
    st.subheader("[WARNING] Parameter Change Analysis")

    if changed_parameters:

        for parameter in changed_parameters:
            risk = displayed_parameter_risks[parameter]
            parameter_status = parameter_statuses[parameter]
            value = values[parameter]

            if parameter_status == "CRITICAL":
                st.error(f"[ALERT] {parameter}: {value} | Risk: {round(risk)}% | CRITICAL")
            elif parameter_status == "HIGH RISK":
                st.error(f"[CRITICAL] {parameter}: {value} | Risk: {round(risk)}% | HIGH RISK")
            elif parameter_status == "MODERATE RISK":
                st.warning(f"[MODERATE] {parameter}: {value} | Risk: {round(risk)}% | MODERATE RISK")
            elif parameter_status == "EARLY WARNING":
                st.warning(f"[WARNING] {parameter}: {value} | Risk: {round(risk)}% | EARLY WARNING")
            else:
                st.info(f"[NORMAL] {parameter}: {value} | Risk: {round(risk)}% | NORMAL")

    else:
        st.success(
            "No parameter was changed from its normal default value."
        )

    # ---------------- Parameter risk analysis ----------------
    st.subheader("[DATA] Parameter Risk Analysis")

    for parameter in parameters:

        value = values[parameter]
        display_risk = displayed_parameter_risks[parameter]
        parameter_status = parameter_statuses[parameter]

        st.write(
            f"**{parameter}** - "
            f"Value: `{value}` | "
            f"Risk: `{round(display_risk)}%` | "
            f"Status: `{parameter_status}`"
        )

        st.progress(
            min(int(display_risk), 100)
        )

    st.caption(
        "Each parameter is analyzed independently. "
        "Changing one parameter does not change the individual "
        "risk of the other parameters."
    )

    # ---------------- Explainable analysis ----------------
    st.subheader("[AI] Explainable Analysis")

    for reason in reasons:
        st.write("- " + reason)

    # ---------------- RUL ----------------
    st.subheader("[RUL] Estimated Remaining Useful Life")

    if final_risk < 30:
        st.success(
            "**Healthy condition:** No immediate degradation detected. "
            "A fixed number of days is not assigned for a normal machine."
        )
    else:
        st.info(
            f"Estimated remaining useful life: **{rul}**."
        )

    st.caption(
        "RUL is currently a prototype estimate based on risk level. "
        "It can later be replaced with a dedicated ML-based RUL model."
    )

    # ---------------- Maintenance ----------------
    st.subheader("[MAINTENANCE] Smart Maintenance Recommendation")

    st.info(recommendation)

    for detail in maintenance_details(critical_parameters):
        st.write("[MAINTENANCE] " + detail)

    st.subheader("[TARGET] Maintenance Priority")
    st.info(f"**{priority}** - {priority_text}")

    # ---------------- Downloads ----------------
    st.subheader("[DOWNLOAD] Download Prediction Report")

    report_text, csv_text, pdf_bytes = r["reports"]

    d1, d2, d3 = st.columns(3)

    with d1:
        st.download_button(
            "[DOWNLOAD] Download TXT Report",
            data=report_text,
            file_name="machine_prediction_report.txt",
            mime="text/plain",
            use_container_width=True
        )

    with d2:
        st.download_button(
            "[DATA] Download CSV Report",
            data=csv_text,
            file_name="machine_prediction_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    with d3:
        if pdf_bytes:
            st.download_button(
                "[REPORT] Download PDF Report",
                data=pdf_bytes,
                file_name="machine_prediction_report.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        else:
            st.caption("PDF export requires the reportlab package.")


# =========================================================
# STYLE (compact layout)
# =========================================================

st.markdown("""
<style>
/* ---------- Global layout ---------- */
.block-container {
    max-width: 1500px !important;
    padding: 1.6rem 2rem 2.5rem !important;
}
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(148,163,184,.12);
}
[data-testid="stVerticalBlock"] { gap: .65rem !important; }
[data-testid="stHorizontalBlock"] { gap: .8rem !important; }
h1, h2, h3 { letter-spacing: -.02em; }
h2 { font-size: 1.25rem !important; margin-top: .6rem !important; }
h3 { font-size: 1.05rem !important; }

/* ---------- Header ---------- */
.mi-topbar {
    padding: 18px 22px;
    border: 1px solid rgba(148,163,184,.18);
    border-radius: 18px;
    background: linear-gradient(135deg, #111827 0%, #0b1220 55%, #07111c 100%);
    box-shadow: 0 12px 35px rgba(0,0,0,.18);
    margin-bottom: 16px;
}
.mi-eyebrow {
    color: #60a5fa;
    font-size: .68rem;
    font-weight: 800;
    letter-spacing: 1.6px;
    text-transform: uppercase;
}
.mi-title {
    font-size: clamp(1.25rem, 2vw, 1.7rem);
    font-weight: 850;
    line-height: 1.2;
    margin-top: 3px;
}
.mi-subtitle {
    color: #94a3b8;
    font-size: .82rem;
    margin-top: 5px;
}
.mi-online {
    color: #4ade80;
    font-weight: 800;
    font-size: .75rem;
    white-space: nowrap;
}

/* ---------- Cards / machine preview ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
    border-color: rgba(148,163,184,.16) !important;
    background: rgba(15,23,42,.34) !important;
}
[data-testid="stMetric"] {
    padding: 7px 4px !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.25rem !important;
    font-weight: 800 !important;
}
[data-testid="stMetricLabel"] {
    font-size: .76rem !important;
}
[data-testid="stImage"] img {
    width: 100% !important;
    height: 210px !important;
    object-fit: cover !important;
    border-radius: 13px !important;
}
.mi-machine-name {
    text-align: center;
    font-size: 1.15rem;
    font-weight: 850;
    margin-top: 7px;
}
.mi-machine-meta {
    text-align: center;
    color: #94a3b8;
    font-size: .68rem;
    letter-spacing: .5px;
}
.mi-condition {
    text-align: center;
    padding: 9px;
    border-radius: 10px;
    background: rgba(30,41,59,.55);
    color: #cbd5e1;
    font-size: .72rem;
    font-weight: 800;
    letter-spacing: .4px;
}

/* ---------- Health ring ---------- */
.health-gauge { text-align:center; padding: 6px 0 2px; }
.health-gauge-ring {
    width: 122px;
    height: 122px;
    margin: 0 auto 7px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    background: conic-gradient(#4ade80 var(--health), #263244 0);
    position: relative;
    box-shadow: 0 0 28px rgba(74,222,128,.10);
}
.health-gauge-ring:before {
    content:"";
    position:absolute;
    inset:10px;
    border-radius:50%;
    background:#0b1220;
}
.health-gauge-ring span {
    position:relative;
    z-index:1;
    font-size:30px;
    font-weight:850;
}
.health-score-label {
    color:#94a3b8;
    font-size:.64rem;
    letter-spacing:1.2px;
    font-weight:700;
}

/* ---------- Buttons / controls ---------- */
.stButton > button {
    border-radius: 11px !important;
    font-weight: 800 !important;
    min-height: 44px !important;
}
[data-testid="stDownloadButton"] > button {
    border-radius: 10px !important;
}
.stSelectbox, .stMultiSelect, .stNumberInput {
    border-radius: 10px;
}

/* ---------- Sections ---------- */
hr, [data-testid="stDivider"] { margin: .7rem 0 !important; }
[data-testid="stCaptionContainer"] { color:#94a3b8; }
.risk-note {
    padding: 9px 12px;
    border-radius: 10px;
    background: rgba(30,41,59,.45);
    color: #cbd5e1;
    font-size: .76rem;
}

/* ---------- Mobile ---------- */
@media (max-width: 800px) {
    .block-container { padding: 1rem .75rem 2rem !important; }
    .mi-online { display:none; }
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================

st.markdown(
    """<div class="mi-topbar"><div style="display:flex;justify-content:space-between;align-items:center;gap:16px"><div><div class="mi-eyebrow">[SYS] MACHINE INTELLIGENCE | PREDICTIVE MAINTENANCE</div><div class="mi-title">Machine Failure Early Warning System</div><div class="mi-subtitle">AI-assisted condition monitoring and early failure-risk detection.</div></div><div class="mi-online">? SYSTEM ONLINE</div></div></div>""",
    unsafe_allow_html=True
)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("[SYS] Machine Configuration")
st.sidebar.caption("Choose the machine type first. Only IDs belonging to that machine type are shown.")

# Machine type is selected FIRST so the Machine ID list can be filtered.
machine_types = ["CNC Machine", "Pump", "Motor"]

# Keep the current type in session state.
if "selected_machine_type" not in st.session_state:
    st.session_state.selected_machine_type = "CNC Machine"

machine_type = st.sidebar.selectbox(
    "Select Machine Type",
    machine_types,
    index=machine_types.index(st.session_state.selected_machine_type),
    key="machine_type_selector"
)

st.session_state.selected_machine_type = machine_type

# Show ONLY machine IDs belonging to the selected machine type.
filtered_machine_ids = [
    mid
    for mid, profile in st.session_state.machine_profiles.items()
    if profile.get("type") == machine_type
]

# Safety fallback if a type has no profile yet.
if not filtered_machine_ids:
    prefix = {
        "CNC Machine": "CNC",
        "Pump": "PUMP",
        "Motor": "MOTOR"
    }.get(machine_type, "MACHINE")
    filtered_machine_ids = [f"{prefix}-001"]

    if filtered_machine_ids[0] not in st.session_state.machine_profiles:
        st.session_state.machine_profiles[filtered_machine_ids[0]] = {
            "type": machine_type,
            "age": 0,
            "hours_per_day": 8
        }

# Remember the selected ID, but reset it automatically when the machine type changes.
previous_machine_type = st.session_state.get("_previous_machine_type")
previous_machine_id = st.session_state.get("selected_machine_id")

if previous_machine_type != machine_type or previous_machine_id not in filtered_machine_ids:
    # Prefer the first ID for the newly selected machine type.
    st.session_state.selected_machine_id = filtered_machine_ids[0]

st.session_state._previous_machine_type = machine_type

machine_id = st.sidebar.selectbox(
    "Select Machine ID",
    filtered_machine_ids,
    index=filtered_machine_ids.index(st.session_state.selected_machine_id),
    key="machine_id_selector"
)

st.session_state.selected_machine_id = machine_id
selected_profile = st.session_state.machine_profiles[machine_id]

machine_age = st.sidebar.number_input(
    "Machine Age (years)",
    min_value=0,
    max_value=50,
    value=int(selected_profile.get("age", 0)),
    step=1
)

operating_hours_per_day_per_day = st.sidebar.number_input(
    "Operating Hours per Day",
    min_value=0.0,
    max_value=24.0,
    value=min(float(selected_profile.get("hours_per_day", 8)), 24.0),
    step=0.5,
    format="%.1f",
    help="Enter how many hours this machine operates in one day (0-24 hours/day)."
)

# Keep the selected profile synchronized with editable machine information.
st.session_state.machine_profiles[machine_id] = {
    "type": machine_type,
    "age": machine_age,
    "hours_per_day": operating_hours_per_day_per_day
}

st.sidebar.subheader("Select Parameters")

parameters = st.sidebar.multiselect(
    "Parameters to Analyze",
    ALL_PARAMETERS,
    default=[
        "Air Temperature",
        "Vibration",
        "Pressure"
    ]
)

if not parameters:
    st.warning("Please select at least one parameter.")
    st.stop()

# =========================================================
# MACHINE VISUAL + HEALTH PREVIEW
# =========================================================

last_result = st.session_state.get("last_result") or {}
preview_risk = int(last_result.get("risk", 0))
preview_health = max(0, min(100, 100 - preview_risk))
preview_status = last_result.get("status", "READY")

status_display = "HEALTHY" if preview_status == "READY" else preview_status
priority_preview = "LOW" if preview_risk < 30 else ("MEDIUM" if preview_risk < 60 else ("HIGH" if preview_risk < 80 else "IMMEDIATE"))
rul_preview = "Healthy" if preview_risk < 30 else ("20-30 days" if preview_risk < 50 else ("10-20 days" if preview_risk < 60 else ("3-10 days" if preview_risk < 80 else "< 3 days")))

left, right = st.columns([1.05, 1.95], gap="small")

with left:
    with panel():
        st.markdown('<div class="mi-machine-meta">MACHINE TYPE</div>', unsafe_allow_html=True)
        # The photo is chosen from the selected machine, so it changes
        # automatically whenever the machine type changes.
        st.image(get_machine_image(machine_type))
        st.markdown(
            f'<div class="mi-machine-name">{machine_type}</div>'f'<div class="mi-machine-meta">ID: {machine_id} &nbsp; | &nbsp; Age: {machine_age} yrs &nbsp; | &nbsp; Hours/day: {operating_hours_per_day_per_day:g}</div>'
            f'<div class="mi-machine-meta">? READY FOR ANALYSIS &nbsp; | &nbsp; Predictive monitoring target</div>',
            unsafe_allow_html=True
        )

with right:
    with panel():
        st.markdown('<div class="mi-machine-meta">MACHINE HEALTH</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="health-gauge"><div class="health-gauge-ring" style="--health:{preview_health}%"><span>{preview_health}</span></div><div class="health-score-label">HEALTH SCORE / 100</div></div>',
            unsafe_allow_html=True
        )
        h1, h2, h3 = st.columns(3)
        h1.metric("Failure Risk", f"{preview_risk}%")
        h2.metric("Priority", priority_preview)
        h3.metric("Estimated RUL", rul_preview)
        st.progress(preview_health)
        st.markdown(f'<div class="mi-condition">? SYSTEM CONDITION: {status_display}</div>', unsafe_allow_html=True)

# =========================================================
# DASHBOARD
# =========================================================

st.subheader("[DATA] System Dashboard")

status_counts = Counter(item["status"] for item in st.session_state.history)
total_predictions = len(st.session_state.history)
normal_count = status_counts["NORMAL"]
warning_count = status_counts["EARLY WARNING"]
high_count = status_counts["HIGH RISK"]
critical_count = status_counts["CRITICAL"]
moderate_count = status_counts["MODERATE RISK"]

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.metric("Total Predictions", total_predictions)

with c2:
    st.metric("Normal", normal_count)

with c3:
    st.metric("Early Warning", warning_count)

with c4:
    st.metric("High Risk", high_count)

with c5:
    st.metric("Critical", critical_count)

# =========================================================
# INPUT SECTION
# =========================================================

st.subheader("1. Enter Machine Parameters")
st.caption("Adjust the current machine readings below. The trained model is reused; it is not retrained during analysis.")


values = {}
input_columns = st.columns(3)

for index, parameter in enumerate(parameters):
    config = PARAMETER_CONFIG[parameter]

    with input_columns[index % 3]:
        unit = f" ({config['unit']})" if config["unit"] else ""
        values[parameter] = st.number_input(
            f"{config['label']}{unit}",
            min_value=config["min"],
            max_value=config["max"],
            value=config["default"],
            step=config["step"],
            key=f"input_{parameter.lower().replace(' ', '_')}",
            help=f"Enter the current {parameter.lower()} reading.",
        )

# =========================================================
# ANALYZE BUTTON
# =========================================================
# Cycle:  change value -> button visible -> Analyze -> button hidden
#         -> change value -> button visible again -> ...
#
# The button is hidden only while the current machine, selected parameters
# and every parameter value are identical to the last completed analysis.

inputs_unchanged = inputs_match_last_analysis(machine_type, machine_id, machine_age, operating_hours_per_day_per_day, parameters, values)

if not inputs_unchanged:

    if st.button(
        "[SEARCH] Analyze Machine",
        type="primary",
        use_container_width=True
    ):
        # Fresh analysis from the CURRENT input values
        # (the trained model is reused, never retrained).
        result = analyze_machine(machine_type, parameters, values, machine_id, machine_age, operating_hours_per_day_per_day)

        # Save history ONCE per analysis
        st.session_state.history.append(result["record"])

        # Snapshot of the analyzed inputs. What-If Analysis is shown only
        # after an analysis and works from this snapshot.
        st.session_state.analysis_completed = True
        st.session_state.analysis_machine = machine_type
        st.session_state.analysis_machine_id = machine_id
        st.session_state.analysis_machine_age = machine_age
        st.session_state.analysis_operating_hours_per_day_per_day = operating_hours_per_day_per_day
        st.session_state.analysis_parameters = list(parameters)
        st.session_state.analysis_values = dict(values)
        st.session_state.analysis_risk = result["risk"]
        st.session_state.analysis_run_id += 1
        st.session_state.last_result = result

        # Rerun so the button disappears immediately and every section
        # (health preview, dashboard counts, history) shows the new result.
        rerun_app()

else:
    st.caption(
        "[OK] Analysis is up to date. Change any parameter value "
        "(press Enter after typing) to run a new analysis."
    )

# =========================================================
# RESULT (stored result of the last analysis, shown while inputs match it)
# =========================================================

if inputs_unchanged and st.session_state.get("last_result"):
    render_results(st.session_state.last_result)

# =========================================================
# WHAT-IF ANALYSIS
# =========================================================

# Show What-If only after the user has completed Machine Analysis.
if st.session_state.get("analysis_completed", False):

    st.divider()
    st.subheader("[UPDATE] What-If Analysis")
    st.write(
        "Change any or all of the parameters used in the completed "
        "machine analysis and simulate how the risk may change."
    )

    analysis_parameters = st.session_state.get(
        "analysis_parameters", []
    )
    analysis_values = st.session_state.get(
        "analysis_values", {}
    )
    current_analysis_risk = st.session_state.get(
        "analysis_risk", 0
    )
    analysis_run_id = st.session_state.get("analysis_run_id", 0)

    # Reuse the same parameter configuration as the main input section.
    whatif_ranges = {
        p: (PARAMETER_CONFIG[p]["min"], PARAMETER_CONFIG[p]["max"], PARAMETER_CONFIG[p]["step"])
        for p in analysis_parameters
    }

    st.write("**Current value ? What-If value**")

    whatif_values = dict(analysis_values)
    whatif_columns = st.columns(2)

    for index, parameter in enumerate(analysis_parameters):
        whatif_min, whatif_max, whatif_step = whatif_ranges[parameter]

        # Never let the allowed range exclude the analyzed value.
        whatif_max = max(whatif_max, float(analysis_values[parameter]))

        with whatif_columns[index % 2]:
            whatif_values[parameter] = st.number_input(
                f"{parameter} - What-If",
                min_value=whatif_min,
                max_value=whatif_max,
                value=float(analysis_values[parameter]),
                step=whatif_step,
                # The run id in the key resets the What-If inputs to the
                # new analyzed values after every new analysis.
                key=f"whatif_{analysis_run_id}_{parameter}"
            )
            st.caption(
                f"Current: {analysis_values[parameter]}  ?  "
                f"What-If: {whatif_values[parameter]}"
            )

    # Calculate individual risks for current and simulated values.
    current_risks = {
        parameter: calculate_parameter_risk(
            parameter,
            analysis_values[parameter]
        )
        for parameter in analysis_parameters
    }

    whatif_risks = {
        parameter: calculate_parameter_risk(
            parameter,
            whatif_values[parameter]
        )
        for parameter in analysis_parameters
    }

    whatif_rule_risk = round(
        sum(whatif_risks.values()) / len(whatif_risks)
    ) if whatif_risks else 0

    if any(whatif_risks[p] >= 80 for p in analysis_parameters):
        whatif_rule_risk = max(whatif_rule_risk, 80)

    whatif_overall_risk = min(max(whatif_rule_risk, 0), 100)
    whatif_status = get_risk_level(whatif_overall_risk)

    whatif_changed = [
        parameter
        for parameter in analysis_parameters
        if whatif_values[parameter] != analysis_values[parameter]
    ]

    # -----------------------------------------------------
    # WHAT-IF GRAPH
    # -----------------------------------------------------
    st.subheader("[DATA] What-If Parameter Risk Graph")
    st.caption(
        "Current Risk vs What-If Risk for the parameters selected in Machine Analysis."
    )

    # Use Streamlit's native chart without pandas. Each parameter gets
    # one pair of points: current risk and simulated risk.
    graph_labels = list(analysis_parameters)
    current_graph = [round(current_risks[p]) for p in analysis_parameters]
    whatif_graph = [round(whatif_risks[p]) for p in analysis_parameters]

    if graph_labels:
        st.line_chart(
            {
                "Current Risk": current_graph,
                "What-If Risk": whatif_graph
            },
            height=240
        )
        st.caption(
            "The graph compares the risk of each selected parameter before and after the What-If changes."
        )

        # Parameter names are shown clearly below the graph because the
        # native chart uses point positions as the x-axis.
        st.write("**Parameter order:** " + "  |  ".join(
            f"{i + 1}. {name}"
            for i, name in enumerate(graph_labels)
        ))

    # -----------------------------------------------------
    # CURRENT VS WHAT-IF DETAILS
    # -----------------------------------------------------
    st.write("**Current vs What-If parameter risks**")

    for parameter in analysis_parameters:
        current_value = analysis_values[parameter]
        simulated_value = whatif_values[parameter]
        current_risk = current_risks[parameter]
        simulated_risk = whatif_risks[parameter]

        if simulated_value == current_value:
            st.info(
                f"[NORMAL] **{parameter}** - {current_value} ? {simulated_value} | "
                f"Risk: {round(simulated_risk)}%"
            )
        elif simulated_risk > current_risk:
            st.warning(
                f"[WARNING] **{parameter}** - {current_value} ? {simulated_value} | "
                f"Risk: {round(current_risk)}% ? {round(simulated_risk)}%"
            )
        else:
            st.success(
                f"[OK] **{parameter}** - {current_value} ? {simulated_value} | "
                f"Risk: {round(current_risk)}% ? {round(simulated_risk)}%"
            )

    w1, w2, w3 = st.columns(3)
    with w1:
        st.metric(
            "Machine Analysis Risk",
            f"{current_analysis_risk}%"
        )
    with w2:
        st.metric(
            "What-If Overall Risk",
            f"{whatif_overall_risk}%",
            delta=f"{whatif_overall_risk - current_analysis_risk:+d}%"
        )
    with w3:
        st.metric(
            "Parameters Changed",
            len(whatif_changed)
        )

    if whatif_status == "CRITICAL":
        st.error(f"[ALERT] What-If result: {whatif_overall_risk}% - CRITICAL")
    elif whatif_status == "HIGH RISK":
        st.error(f"[CRITICAL] What-If result: {whatif_overall_risk}% - HIGH RISK")
    elif whatif_status == "MODERATE RISK":
        st.warning(f"[MODERATE] What-If result: {whatif_overall_risk}% - MODERATE RISK")
    elif whatif_status == "EARLY WARNING":
        st.warning(f"[WARNING] What-If result: {whatif_overall_risk}% - EARLY WARNING")
    else:
        st.success(f"[NORMAL] What-If result: {whatif_overall_risk}% - NORMAL")

    if whatif_changed:
        st.info("Changed parameters: " + ", ".join(whatif_changed))
    else:
        st.caption("No What-If values were changed from the Machine Analysis values.")

    st.caption(
        "What-If Analysis is a simulation using the existing risk logic. "
        "It does not retrain the ML model."
    )

# =========================================================
# HISTORY
# =========================================================

if st.session_state.history:

    st.divider()

    st.subheader("[HISTORY] Prediction History")

    history_rows = list(reversed(st.session_state.history))

    with scroll_box(220):
        st.markdown(
            "  \n".join(
                f"**{item['time']}** | **{item.get('machine_id', 'N/A')}** | {item['machine']} | "
                f"Risk: **{item['risk']}%** | **{item['status']}**"
                for item in history_rows
            )
        )

    st.divider()
    st.subheader("[TREND] Risk Trend Graph")

    risk_values = [item["risk"] for item in st.session_state.history]
    st.line_chart(risk_values, height=240)
    st.caption("Shows how the overall machine failure risk changes across predictions.")

    st.subheader("[TREND] Parameter Trend")

    available_parameters = []
    for parameter in ALL_PARAMETERS:
        if any(parameter in item for item in st.session_state.history):
            available_parameters.append(parameter)

    if available_parameters:
        graph_parameter = st.selectbox(
            "Select parameter",
            available_parameters,
            key="history_parameter"
        )

        graph_values = [
            item[graph_parameter]
            for item in st.session_state.history
            if graph_parameter in item
        ]

        if graph_values:
            st.line_chart(graph_values, height=240)
            st.caption(f"Trend of {graph_parameter} across recorded predictions.")
    else:
        st.info("No parameter history is available yet.")

    st.subheader("[DATA] Risk Distribution")
    st.write(
        f"Normal: {normal_count} | Early Warning: {warning_count} | "
        f"Moderate: {moderate_count} | High Risk: {high_count} | "
        f"Critical: {critical_count}"
    )

# =========================================================
# ADVANCED FEATURES
# =========================================================

render_advanced_features(
    machine_id,
    machine_type,
    machine_age,
    operating_hours_per_day_per_day
)

# =========================================================
# FOOTER
# =========================================================

st.caption(
    "Machine Failure Early Warning System | "
    "Predictive Maintenance Project"
)