from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"

MODEL_LABELS = {
    "logistic_regression": "Regresion Logistica",
    "mlp_classifier": "Red Neuronal (MLP)",
}

RANGE_TOLERANCE_RATIO = 0.05
MIN_RANGE_TOLERANCE = 0.01
DEFAULT_FEATURE_VALUE = 0.0

BINARY_HINT = "Usa 1 si aplica y 0 si no."
DEFAULT_VALUE_HINTS = {
    "binary": BINARY_HINT,
    "integer": "Ingresa un número entero dentro del rango observado.",
    "float": "Usa punto decimal y mantente dentro del rango observado.",
    "default": "Ingresa un valor válido según la historia clínica.",
}

FEATURE_LABELS = {
    "male": "Hombre",
    "female": "Mujer",
    "age": "Edad (años)",
    "urban_origin": "Procedencia urbana",
    "rural_origin": "Procedencia rural",
    "homemaker": "Oficio: hogar",
    "student": "Oficio: estudiante",
    "professional": "Oficio: profesional",
    "merchant": "Oficio: comerciante",
    "agriculture_livestock": "Oficio: agro o ganadería",
    "various_jobs": "Oficio: oficios varios",
    "unemployed": "Oficio: desempleado",
    "hospitalization_days": "Días de hospitalización",
    "body_temperature": "Temperatura corporal",
    "fever": "Fiebre",
    "headache": "Dolor de cabeza",
    "dizziness": "Mareos",
    "loss_of_appetite": "Pérdida de apetito",
    "weakness": "Debilidad",
    "myalgias": "Dolor muscular",
    "arthralgias": "Dolor articular",
    "eye_pain": "Dolor ocular",
    "hemorrhages": "Hemorragias visibles",
    "vomiting": "Vómito",
    "abdominal_pain": "Dolor abdominal",
    "chills": "Escalofríos",
    "hemoptysis": "Hemoptisis",
    "edema": "Edema",
    "jaundice": "Ictericia",
    "bruises": "Moretones",
    "petechiae": "Petequias",
    "rash": "Erupción cutánea",
    "diarrhea": "Diarrea",
    "respiratory_difficulty": "Dificultad respiratoria",
    "itching": "Prurito",
    "hematocrit": "Hematocrito",
    "hemoglobin": "Hemoglobina",
    "red_blood_cells": "Glóbulos rojos",
    "white_blood_cells": "Glóbulos blancos",
    "neutrophils": "Neutrófilos",
    "eosinophils": "Eosinófilos",
    "basophils": "Basófilos",
    "monocytes": "Monocitos",
    "lymphocytes": "Linfocitos",
    "platelets": "Plaquetas",
    "AST (SGOT)": "AST (SGOT)",
    "ALT (SGPT)": "ALT (SGPT)",
    "ALP (alkaline_phosphatase)": "Fosfatasa alcalina",
    "total_bilirubin": "Bilirrubina total",
    "direct_bilirubin": "Bilirrubina directa",
    "indirect_bilirubin": "Bilirrubina indirecta",
    "total_proteins": "Proteínas totales",
    "albumin": "Albúmina",
    "creatinine": "Creatinina",
    "urea": "Urea",
}

FEATURE_CUSTOM_HELPERS = {
    "age": "Expresa la edad en años cumplidos (hasta 120).",
    "hospitalization_days": "Cuenta los días desde el ingreso hospitalario.",
    "body_temperature": "Temperatura en grados Celsius. Usa punto decimal: 37.4.",
    "red_blood_cells": "Valor absoluto informado por laboratorio (células por mm3).",
    "white_blood_cells": "Valor absoluto informado por laboratorio (células por mm3).",
    "platelets": "Cuenta de plaquetas por mm3.",
    "AST (SGOT)": "Copia el valor en U/L tal como aparece en laboratorio.",
    "ALT (SGPT)": "Copia el valor en U/L reportado.",
    "ALP (alkaline_phosphatase)": "Copia la actividad de la fosfatasa alcalina en U/L.",
    "total_bilirubin": "Valor en mg/dL.",
    "direct_bilirubin": "Valor en mg/dL.",
    "indirect_bilirubin": "Valor en mg/dL.",
    "total_proteins": "Valor en g/dL.",
    "albumin": "Valor en g/dL.",
    "creatinine": "Valor en mg/dL.",
    "urea": "Valor en mg/dL.",
}

FEATURE_UNIT_OVERRIDES = {
    "age": "años",
    "hospitalization_days": "días",
    "body_temperature": "grados C",
    "hematocrit": "%",
    "hemoglobin": "g/dL",
    "red_blood_cells": "cél/mm3",
    "white_blood_cells": "cél/mm3",
    "neutrophils": "%",
    "eosinophils": "%",
    "basophils": "%",
    "monocytes": "%",
    "lymphocytes": "%",
    "platelets": "cél/mm3",
    "AST (SGOT)": "U/L",
    "ALT (SGPT)": "U/L",
    "ALP (alkaline_phosphatase)": "U/L",
    "total_bilirubin": "mg/dL",
    "direct_bilirubin": "mg/dL",
    "indirect_bilirubin": "mg/dL",
    "total_proteins": "g/dL",
    "albumin": "g/dL",
    "creatinine": "mg/dL",
    "urea": "mg/dL",
}

FEATURE_SECTION_BLUEPRINTS = [
    {
        "id": "profile",
        "title": "Datos básicos y ocupación",
        "description": "Sexo, procedencia y actividad económica. Para campos binarios usa 1=sí y 0=no.",
        "features": [
            "male",
            "female",
            "age",
            "urban_origin",
            "rural_origin",
            "homemaker",
            "student",
            "professional",
            "merchant",
            "agriculture_livestock",
            "various_jobs",
            "unemployed",
            "hospitalization_days",
            "body_temperature",
        ],
    },
    {
        "id": "symptoms",
        "title": "Síntomas y signos",
        "description": "Registra 1 cuando el signo estuvo presente durante el ingreso.",
        "features": [
            "fever",
            "headache",
            "dizziness",
            "loss_of_appetite",
            "weakness",
            "myalgias",
            "arthralgias",
            "eye_pain",
            "hemorrhages",
            "vomiting",
            "abdominal_pain",
            "chills",
            "hemoptysis",
            "edema",
            "jaundice",
            "bruises",
            "petechiae",
            "rash",
            "diarrhea",
            "respiratory_difficulty",
            "itching",
        ],
    },
    {
        "id": "labs",
        "title": "Resultados de laboratorio",
        "description": "Copia los valores cuantitativos reportados por laboratorio (usa punto decimal).",
        "features": [
            "hematocrit",
            "hemoglobin",
            "red_blood_cells",
            "white_blood_cells",
            "neutrophils",
            "eosinophils",
            "basophils",
            "monocytes",
            "lymphocytes",
            "platelets",
            "AST (SGOT)",
            "ALT (SGPT)",
            "ALP (alkaline_phosphatase)",
            "total_bilirubin",
            "direct_bilirubin",
            "indirect_bilirubin",
            "total_proteins",
            "albumin",
            "creatinine",
            "urea",
        ],
    },
]

FEATURE_CONSTRAINT_OVERRIDES = {
    "age": {"min": 0.0, "max": 120.0},
}


def humanize_feature_name(feature_key: str) -> str:
    return FEATURE_LABELS.get(feature_key, feature_key.replace("_", " ").title())


def format_value_for_placeholder(value: float, value_type: str | None) -> str:
    if value is None:
        return ""
    if value_type in {"binary", "integer"}:
        return str(int(round(value)))
    formatted = f"{value:.2f}".rstrip("0").rstrip(".")
    return formatted


def build_placeholder(constraints: Dict[str, float], unit: str | None) -> str:
    if not constraints:
        return ""
    min_val = constraints.get("min")
    max_val = constraints.get("max")
    if min_val is None or max_val is None:
        return ""
    value_type = constraints.get("value_type")
    min_text = format_value_for_placeholder(min_val, value_type)
    max_text = format_value_for_placeholder(max_val, value_type)
    unit_text = f" {unit}" if unit else ""
    if value_type == "binary":
        return "0 o 1"
    return f"{min_text} - {max_text}{unit_text}"


def build_feature_sections(feature_order: List[str]) -> List[Dict[str, object]]:
    sections: List[Dict[str, object]] = []
    assigned: set[str] = set()
    for blueprint in FEATURE_SECTION_BLUEPRINTS:
        features = [f for f in blueprint["features"] if f in feature_order]
        if not features:
            continue
        assigned.update(features)
        sections.append(
            {
                "id": blueprint["id"],
                "title": blueprint["title"],
                "description": blueprint["description"],
                "features": features,
            }
        )
    remaining = [f for f in feature_order if f not in assigned]
    if remaining:
        sections.append(
            {
                "id": "other",
                "title": "Campos adicionales",
                "description": "Variables que no entraron en las secciones anteriores.",
                "features": remaining,
            }
        )
    return sections


def build_feature_metadata(
    feature_order: List[str], feature_constraints: Dict[str, Dict[str, float]]
) -> Dict[str, Dict[str, object]]:
    metadata: Dict[str, Dict[str, object]] = {}
    for feature in feature_order:
        constraints = feature_constraints.get(feature, {})
        unit = FEATURE_UNIT_OVERRIDES.get(feature)
        label = humanize_feature_name(feature)
        helper = FEATURE_CUSTOM_HELPERS.get(feature)
        value_type = constraints.get("value_type")
        if helper is None:
            helper = DEFAULT_VALUE_HINTS.get(value_type, DEFAULT_VALUE_HINTS["default"])
        placeholder = build_placeholder(constraints, unit)
        imputed_value = constraints.get("median")
        if imputed_value is None:
            imputed_value = constraints.get("mean")
        if imputed_value is None:
            imputed_value = DEFAULT_FEATURE_VALUE

        if constraints.get("value_type") in {"binary", "integer"}:
            imputed_value = int(round(imputed_value))

        display_default = DEFAULT_FEATURE_VALUE
        if constraints.get("value_type") in {"binary", "integer"}:
            display_default = int(round(display_default))

        metadata[feature] = {
            "label": label,
            "helper": helper,
            "unit": unit,
            "placeholder": placeholder,
            "value_type": value_type,
            "min": constraints.get("min"),
            "max": constraints.get("max"),
            "step": constraints.get("step"),
            "allowed_values": constraints.get("allowed_values"),
            "default_value": imputed_value,
            "display_default": display_default,
        }
    return metadata


def apply_constraint_overrides(constraints: Dict[str, Dict[str, float]]) -> None:
    for feature, overrides in FEATURE_CONSTRAINT_OVERRIDES.items():
        if not overrides:
            continue
        feature_constraints = constraints.setdefault(feature, {})
        for key, value in overrides.items():
            if value is not None:
                feature_constraints[key] = value


def load_assets() -> Dict[str, object]:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            "Metrics file not found. Run 'python train_models.py' first."
        )

    with METRICS_PATH.open("r", encoding="utf-8") as f:
        metrics_doc = json.load(f)

    feature_order: List[str] = metrics_doc.get("feature_order", [])
    class_labels: List[int] = metrics_doc.get("class_labels", [])
    feature_constraints = metrics_doc.get("feature_constraints", {})
    apply_constraint_overrides(feature_constraints)
    feature_sections = build_feature_sections(feature_order)
    feature_metadata = build_feature_metadata(feature_order, feature_constraints)
    dataset_balance = metrics_doc.get("dataset_balance", {})
    class_display_labels = {
        int(key): value for key, value in metrics_doc.get("class_display_labels", {}).items()
    }

    models: Dict[str, object] = {}
    model_metrics: Dict[str, dict] = {}

    for model_key in MODEL_LABELS:
        model_path = MODELS_DIR / f"{model_key}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model artifact at {model_path}")
        models[model_key] = joblib.load(model_path)
        model_metrics[model_key] = metrics_doc["models"].get(model_key, {})

    return {
        "feature_order": feature_order,
        "models": models,
        "model_metrics": model_metrics,
        "class_labels": class_labels,
        "feature_constraints": feature_constraints,
        "feature_sections": feature_sections,
        "feature_metadata": feature_metadata,
        "dataset": metrics_doc.get("dataset"),
        "dataset_description": metrics_doc.get("dataset_description"),
        "target_column": metrics_doc.get("target_column"),
        "dataset_balance": dataset_balance,
        "class_display_labels": class_display_labels,
    }


ASSETS = load_assets()
TARGET_COL = ASSETS.get("target_column", "outcome")
FEATURE_METADATA = ASSETS.get("feature_metadata", {})
FEATURE_SECTIONS = ASSETS.get("feature_sections", [])
FEATURE_CONSTRAINTS = ASSETS.get("feature_constraints", {})
CLASS_NAME_LOOKUP = {
    int(key): value for key, value in ASSETS.get("class_display_labels", {}).items()
}

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    payload = {
        "feature_order": ASSETS["feature_order"],
        "feature_metadata": FEATURE_METADATA,
        "feature_sections": FEATURE_SECTIONS,
        "models": [
            {"id": key, "label": MODEL_LABELS[key], "metrics": ASSETS["model_metrics"][key]}
            for key in MODEL_LABELS
        ],
        "class_labels": ASSETS.get("class_labels", []),
        "class_display_labels": CLASS_NAME_LOOKUP,
        "dataset": {
            "id": ASSETS.get("dataset"),
            "description": ASSETS.get("dataset_description"),
            "target_column": TARGET_COL,
            "balance": ASSETS.get("dataset_balance"),
        },
    }
    return jsonify(payload)


def get_feature_label(feature: str) -> str:
    return FEATURE_METADATA.get(feature, {}).get("label", feature)


def normalize_feature_value(feature: str, raw_value) -> float:
    label = get_feature_label(feature)
    metadata = FEATURE_METADATA.get(feature, {})
    imputed_value = metadata.get("default_value", DEFAULT_FEATURE_VALUE)

    if isinstance(raw_value, str):
        cleaned = raw_value.strip().replace(",", ".")
        if cleaned == "":
            cleaned = None
    else:
        cleaned = raw_value

    used_default = False
    if cleaned is None or (isinstance(cleaned, float) and pd.isna(cleaned)):
        value = float(imputed_value)
        used_default = True
    else:
        try:
            value = float(cleaned)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}: el valor debe ser numérico.") from exc

    constraints = FEATURE_CONSTRAINTS.get(feature)

    if (
        not used_default
        and constraints
        and constraints.get("min") is not None
        and constraints["min"] > DEFAULT_FEATURE_VALUE
        and value == DEFAULT_FEATURE_VALUE
    ):
        value = float(imputed_value)
        used_default = True

    if constraints and constraints.get("min") is not None and constraints.get("max") is not None:
        span = constraints["max"] - constraints["min"]
        tolerance = max(span * RANGE_TOLERANCE_RATIO, MIN_RANGE_TOLERANCE)
        min_allowed = constraints["min"] - tolerance
        max_allowed = constraints["max"] + tolerance
        if used_default:
            value = min(max(value, constraints["min"]), constraints["max"])
        elif value < min_allowed or value > max_allowed:
            min_text = format_value_for_placeholder(constraints["min"], constraints.get("value_type"))
            max_text = format_value_for_placeholder(constraints["max"], constraints.get("value_type"))
            raise ValueError(
                f"{label}: fuera de rango. Debe estar entre {min_text} y {max_text}."
            )

        value_type = constraints.get("value_type")
        if value_type == "binary":
            if value not in (0, 1):
                raise ValueError(f"{label}: usa 1 si aplica y 0 si no.")
            return int(value)
        if value_type == "integer":
            if not float(value).is_integer():
                raise ValueError(f"{label}: ingresa un número entero.")
            return int(round(value))

    return float(value)


def sanitize_dataframe(df: pd.DataFrame, feature_order: List[str]) -> List[Dict[str, object]]:
    issues: List[Dict[str, object]] = []
    for row_idx, row in df.iterrows():
        for feature in feature_order:
            try:
                df.at[row_idx, feature] = normalize_feature_value(feature, row[feature])
            except ValueError as exc:
                issues.append(
                    {
                        "row": int(row_idx) + 2,
                        "feature": feature,
                        "message": str(exc),
                    }
                )
                if len(issues) >= 15:
                    return issues
    return issues


def parse_features(payload: dict) -> pd.DataFrame:
    features = payload.get("features")
    if not isinstance(features, dict):
        raise ValueError("Missing 'features' field in request body.")

    feature_order: List[str] = ASSETS["feature_order"]
    row = {
        key: normalize_feature_value(key, features.get(key)) for key in feature_order
    }
    return pd.DataFrame([row])


def get_model(model_key: str):
    if model_key not in MODEL_LABELS:
        raise KeyError(f"Model '{model_key}' is not available.")
    return ASSETS["models"][model_key]


def get_prediction_label(prediction_value: int) -> str:
    return CLASS_NAME_LOOKUP.get(int(prediction_value), f"Clase {int(prediction_value)}")


def build_probability_payload(
    proba_values, class_labels: List[int]
) -> List[Dict[str, object]]:
    payload: List[Dict[str, object]] = []
    for label, prob in zip(class_labels, proba_values):
        payload.append(
            {
                "label": int(label),
                "name": get_prediction_label(int(label)),
                "probability": float(prob),
            }
        )
    return payload


@app.post("/api/predict/individual")
def predict_individual():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Invalid JSON body."}), 400

    model_key = payload.get("model", "logistic_regression")
    try:
        model = get_model(model_key)
        features_df = parse_features(payload)
    except (KeyError, ValueError) as error:
        return jsonify({"error": str(error)}), 400

    prediction = int(model.predict(features_df)[0])
    class_labels = list(map(int, getattr(model, "classes_", ASSETS.get("class_labels", []))))
    if hasattr(model, "predict_proba"):
        proba_values = model.predict_proba(features_df)[0]
        probability_payload = build_probability_payload(proba_values, class_labels)
    else:
        probability_payload = None

    response = {
        "model": {
            "id": model_key,
            "label": MODEL_LABELS.get(model_key, model_key),
        },
        "prediction": prediction,
        "prediction_label": get_prediction_label(prediction),
        "probabilities": probability_payload,
        "class_labels": class_labels,
        "class_display_labels": CLASS_NAME_LOOKUP,
    }
    return jsonify(response)


def load_uploaded_dataframe(file_storage) -> pd.DataFrame:
    filename = file_storage.filename or ""
    suffix = filename.lower().split(".")[-1]
    buffer = io.BytesIO(file_storage.read())
    buffer.seek(0)
    if suffix == "csv":
        df = pd.read_csv(buffer)
    elif suffix in {"xlsx", "xls"}:
        df = pd.read_excel(buffer)
    else:
        raise ValueError("Unsupported file format. Use .csv or .xlsx files.")
    return df


def generate_confusion_matrix_image(cm, labels: List[int]) -> str:
    fig, ax = plt.subplots(figsize=(4, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    plt.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")


@app.post("/api/predict/batch")
def predict_batch():
    if "file" not in request.files:
        return jsonify({"error": "Missing file upload named 'file'."}), 400
    model_key = request.form.get("model", "logistic_regression")
    try:
        model = get_model(model_key)
    except KeyError as error:
        return jsonify({"error": str(error)}), 400

    uploaded_file = request.files["file"]

    try:
        df = load_uploaded_dataframe(uploaded_file)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    feature_order: List[str] = ASSETS["feature_order"]

    missing_features = [f for f in feature_order if f not in df.columns]
    if missing_features:
        return (
            jsonify(
                {
                    "error": "Missing required feature columns.",
                    "missing_features": missing_features,
                }
            ),
            400,
        )

    if TARGET_COL not in df.columns:
        return (
            jsonify(
                {
                    "error": f"The uploaded file must include the '{TARGET_COL}' column.",
                }
            ),
            400,
        )

    issues = sanitize_dataframe(df, feature_order)
    if issues:
        return (
            jsonify(
                {
                    "error": "Detectamos valores vacios o fuera de rango. Corrige los campos listados.",
                    "invalid_rows": issues,
                }
            ),
            400,
        )

    X = df[feature_order]
    try:
        y_true = df[TARGET_COL].astype(int)
    except (TypeError, ValueError):
        return (
            jsonify({"error": f"No pudimos convertir la columna '{TARGET_COL}' a enteros (1, 2 o 3)."}),
            400,
        )

    expected_labels = set(ASSETS.get("class_labels", []))
    invalid_targets = sorted({int(value) for value in y_true.unique() if value not in expected_labels})
    if expected_labels and invalid_targets:
        return (
            jsonify(
                {
                    "error": "La columna objetivo contiene valores fuera de las clases esperadas.",
                    "invalid_target_values": invalid_targets,
                    "allowed": sorted(expected_labels),
                }
            ),
            400,
        )

    predictions = model.predict(X)
    predictions = pd.Series(predictions, index=df.index).astype(int)

    model_labels = list(
        map(int, getattr(model, "classes_", sorted(y_true.unique())))
    )
    cm = confusion_matrix(y_true, predictions, labels=model_labels)
    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0, average="weighted"
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0, average="weighted"
        ),
        "f1": f1_score(y_true, predictions, zero_division=0, average="weighted"),
    }
    report = classification_report(
        y_true, predictions, output_dict=True, zero_division=0
    )
    cm_image = generate_confusion_matrix_image(cm, labels=model_labels)

    prediction_labels = predictions.map(lambda value: get_prediction_label(int(value)))
    preview = df.assign(
        prediction=predictions.values,
        prediction_label=prediction_labels.values,
    ).head(10)

    response = {
        "model": {
            "id": model_key,
            "label": MODEL_LABELS.get(model_key, model_key),
        },
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": {
            "labels": model_labels,
            "label_names": [get_prediction_label(label) for label in model_labels],
            "matrix": cm.tolist(),
            "image_png_base64": cm_image,
        },
        "preview": preview.to_dict(orient="records"),
        "total_samples": int(len(df)),
        "class_labels": model_labels,
        "class_display_labels": CLASS_NAME_LOOKUP,
        "dataset_balance": ASSETS.get("dataset_balance"),
    }
    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True)
