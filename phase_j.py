"""Phase J feature extraction and selective SVM inference."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from inference import TYPE_CLASSES

PACKAGE = Path(__file__).resolve().parent / "GuavaCare_Subtype_Deployment"
MANIFEST_SHA256 = "aeb728f2a7bf5c12c37f62630f46f0548e3a0d2cfbe1d531e9f11c64e51400d0"


@st.cache_resource(show_spinner=False)
def resources():
    import joblib
    import sklearn

    manifest = (PACKAGE / "sha256_manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Phase J manifest mismatch")
    for name, digest in json.loads(manifest).items():
        if sha256((PACKAGE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Phase J checksum mismatch for {name}")
    if sklearn.__version__ != "1.6.1":
        raise ValueError("The Phase J SVM requires scikit-learn 1.6.1")
    config = json.loads((PACKAGE / "efficientnet_rejection_config.json").read_bytes())
    model = tf.keras.models.load_model(PACKAGE / "efficientnet_feature_extractor.keras", compile=False)
    svm = joblib.load(PACKAGE / "efficientnet_svm.joblib")
    banks = [np.load(PACKAGE / f"efficientnet_reference_{i}.npy", allow_pickle=False) for i in range(3)]
    if (model.output_shape != (None, 1280) or tuple(config["class_names"]) != TYPE_CLASSES
            or list(svm.classes_) != [0, 1, 2] or svm.n_features_in_ != 1280):
        raise ValueError("Incompatible Phase J features or class order")
    return model, svm, banks, config


@dataclass(frozen=True)
class Result:
    predicted: int
    distances: tuple
    thresholds: tuple
    rejection: str | None

    @property
    def verified_class(self):
        return self.predicted if self.rejection is None else -1


def preprocess(image):
    return tf.image.resize(tf.convert_to_tensor(image.convert("RGB"), dtype=tf.float32),
                           (224, 224), method="bilinear", antialias=False)


def classify(features, svm, banks, config):
    features = np.asarray(features, dtype=np.float32)
    norm = np.linalg.norm(features)
    if features.shape != (1280,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid Phase J feature vector")
    vector = features / norm
    predicted = int(svm.predict(vector[None])[0])
    k = config["neighbors"]
    distances = tuple(float(np.sort(1 - bank @ vector)[:k].mean()) for bank in banks)
    thresholds = tuple(config["class_distance_thresholds"])
    rejection = None
    if distances[predicted] > thresholds[predicted]:
        rejection = "distance"
    elif config["require_class_agreement"] and np.argmin(distances) != predicted:
        rejection = "agreement"
    return Result(predicted, distances, thresholds, rejection)


def evaluate(image):
    model, svm, banks, config = resources()
    features = model(preprocess(image)[None], training=False)
    return classify(features[0], svm, banks, config)
