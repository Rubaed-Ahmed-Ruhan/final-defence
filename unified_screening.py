"""Inference for the experimental unified classifier and healthy-reference screen."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from inference import Prediction, load_model
from screening import ScreeningResult

PACKAGE = Path(__file__).resolve().parent / "GuavaCare_Improved_Deployment"
MODE = "unified_anomaly_screening"
MODEL_NAME = "Unified MobileNetV2"


@dataclass(frozen=True)
class UnifiedResult:
    prediction: Prediction
    anomaly: float
    threshold: float
    decision: ScreeningResult


def load_config():
    config = json.loads((PACKAGE / "improved_deployment_config.json").read_text(encoding="utf-8"))
    expected = {
        "mode": "Unified Anomaly Screening", "status": "Experimental", "replace_default_mode": False,
        "model_file": "unified_mobilenetv2_best.keras", "reference_features_file": "healthy_reference_features.npy",
        "input_shape": [224, 224, 3], "color_order": "RGB", "resize_method": "bilinear",
        "antialias": False, "normalization": "image / 127.5 - 1.0", "binary_threshold": 0.5,
        "feature_layer": "global_pooling", "feature_dimension": 1280, "feature_normalization": "L2",
        "distance_metric": "cosine", "nearest_neighbors": 5, "healthy_reference_images": 799,
        "anomaly_threshold": 0.2582014799118042, "anomaly_is_confirmed_disease": False,
        "subtype_only_after_diseased": True, "preserve_existing_models": True,
        "scores_are_calibrated": False, "unknown_disease_guaranteed": False,
        "decision_rules": {
            "Diseased": "Binary score >= 0.5",
            "Uncertain": "Binary score < 0.5 and anomaly score > threshold",
            "Healthy": "Binary score < 0.5 and anomaly score <= threshold",
            "Incomplete": "Required model or anomaly computation failed",
        },
    }
    for key, value in expected.items():
        if config.get(key) != value or type(config[key]) is not type(value):
            raise ValueError(f"Unsupported unified deployment setting: {key}")
    return config


def load_bank(path, rows, dimension):
    bank = np.load(path, allow_pickle=False)
    if bank.shape != (rows, dimension) or bank.dtype != np.float32 or not np.isfinite(bank).all():
        raise ValueError("Invalid healthy reference feature matrix.")
    norms = np.linalg.norm(bank, axis=1, keepdims=True)
    if not np.allclose(norms, 1, rtol=0, atol=1e-5):
        raise ValueError("Healthy reference vectors must have unit length.")
    bank = bank / norms
    bank.flags.writeable = False
    return bank


@st.cache_resource(show_spinner=False)
def resources():
    config = load_config()
    bank = load_bank(PACKAGE / config["reference_features_file"], config["healthy_reference_images"],
                     config["feature_dimension"])
    model = load_model(PACKAGE / config["model_file"])
    if model.layers[-1].get_config().get("activation") != "sigmoid":
        raise ValueError("Expected a sigmoid classifier.")
    layer = model.get_layer(config["feature_layer"])
    if tuple(layer.output.shape) != (None, config["feature_dimension"]):
        raise ValueError("Unexpected pooled feature shape.")
    extractor = tf.keras.Model(model.inputs, [model.output, layer.output])
    return model, extractor, bank, config


def anomaly_score(features, bank, k):
    vector = np.asarray(features)
    if vector.shape != (1, bank.shape[1]) or not np.isfinite(vector).all():
        raise ValueError("Invalid query features.")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Cannot normalize query features.")
    distances = np.clip(1 - bank @ (vector[0] / norm), 0, 2)
    return float(np.partition(distances, k - 1)[:k].mean())


def classify(score, anomaly, config):
    if not 0 <= score <= 1 or not 0 <= anomaly <= 2:
        raise ValueError("Invalid unified screening scores.")
    if score >= config["binary_threshold"]:
        return ScreeningResult.DISEASE_SUSPECTED
    if anomaly > config["anomaly_threshold"]:
        return ScreeningResult.UNCERTAIN
    return ScreeningResult.HEALTHY


def evaluate(batch):
    _, extractor, bank, config = resources()
    output, features = extractor([batch], training=False)
    if tuple(output.shape) != (1, 1):
        raise ValueError("Expected one binary disease score.")
    score = float(output[0, 0])
    anomaly = anomaly_score(features, bank, config["nearest_neighbors"])
    return UnifiedResult(Prediction(score), anomaly, config["anomaly_threshold"], classify(score, anomaly, config))

