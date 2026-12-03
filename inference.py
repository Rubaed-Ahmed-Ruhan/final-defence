"""Image decoding, preprocessing and inference for the saved classifiers."""

from dataclasses import dataclass
from io import BytesIO
from math import isclose
from pathlib import Path
import warnings
import json

from PIL import Image, UnidentifiedImageError
import tensorflow as tf

IMAGE_SIZE = (224, 224)
DEPLOYMENT_DIR = Path("GuavaCare_Deployment")
with (Path(__file__).resolve().parent / DEPLOYMENT_DIR / "config/deployment_config.json").open(encoding="utf-8") as config_file:
    DEPLOYMENT = json.load(config_file)
MODES = DEPLOYMENT["screening_modes"]
DEFAULT_MODE = DEPLOYMENT["default_mode"]
THRESHOLD = 0.5
if any(mode[key] != THRESHOLD for mode in MODES.values()
       for key in ("healthy_threshold", "diseased_threshold")):
    raise ValueError("The validated screening threshold is 0.5.")
MODEL_PATHS = {name: DEPLOYMENT_DIR / spec["file"] for name, spec in DEPLOYMENT["models"].items()}
RESEARCH_MODELS = tuple(DEPLOYMENT["unseen_disease_research"]["models"])
TYPE_MODEL_PATH = Path("Model/best_guava_grouped_mobilenetv2.keras")
# Output order from the grouped training loader and its saved confusion matrix.
TYPE_CLASSES = ("Anthracnose", "fruit_fly", "healthy_guava")


@dataclass(frozen=True)
class Prediction:
    diseased_score: float

    @property
    def label(self) -> str:
        return "Diseased" if self.diseased_score >= THRESHOLD else "Healthy"


@dataclass(frozen=True)
class TypePrediction:
    probabilities: tuple[float, float, float]

    @property
    def class_index(self) -> int:
        return self.probabilities.index(max(self.probabilities))

    @property
    def label(self) -> str:
        return TYPE_CLASSES[self.class_index]


def decode_image(data: bytes) -> Image.Image:
    """Check the actual format and decode the first frame as RGB."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in {"JPEG", "PNG"}:
                    raise ValueError("Upload an image encoded as JPEG or PNG.")
                source.verify()
        # TensorFlow decoding matches the notebook and ignores EXIF rotation.
        pixels = tf.io.decode_image(data, channels=3, expand_animations=False)
        return Image.fromarray(pixels.numpy())
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("This image is too large. Please upload a smaller photo.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, tf.errors.InvalidArgumentError) as exc:
        raise ValueError("This image could not be read. Please upload a valid JPG, JPEG, or PNG.") from exc


def preprocess_image(image: Image.Image) -> tf.Tensor:
    """Return one float32 RGB image batch in MobileNetV2 input range."""
    pixels = tf.keras.utils.img_to_array(image.convert("RGB"), dtype="float32")
    resized = tf.image.resize(pixels, IMAGE_SIZE, method="bilinear", antialias=False)
    return tf.expand_dims((resized / 127.5) - 1.0, axis=0)


def _load_saved_model(path: Path) -> tf.keras.Model:
    model_file = Path(__file__).resolve().parent / path
    if not model_file.is_file():
        raise FileNotFoundError(f"Missing model file: {path.as_posix()}.")
    return tf.keras.models.load_model(model_file, compile=False)


def load_model(path: Path) -> tf.keras.Model:
    model = _load_saved_model(path)
    if model.input_shape != (None, *IMAGE_SIZE, 3) or model.output_shape != (None, 1):
        raise ValueError("Expected a 224 × 224 RGB input and one sigmoid output.")
    return model


def load_type_model(path: Path) -> tf.keras.Model:
    model = _load_saved_model(path)
    if (
        model.input_shape != (None, *IMAGE_SIZE, 3)
        or model.output_shape != (None, len(TYPE_CLASSES))
        or model.layers[-1].get_config().get("activation") != "softmax"
    ):
        raise ValueError("Expected a 224 × 224 RGB input and three softmax outputs.")
    return model


def predict(model: tf.keras.Model, batch: tf.Tensor) -> Prediction:
    output = model(batch, training=False)
    if output.shape != (1, 1):
        raise ValueError("The model did not return one score for this image.")
    probability = float(output[0, 0])
    if not 0.0 <= probability <= 1.0:
        raise ValueError("The model returned an invalid Diseased score.")
    return Prediction(probability)


def predict_type(model: tf.keras.Model, batch: tf.Tensor) -> TypePrediction:
    """Decode one prediction from the grouped MobileNetV2 in training class order."""
    output = model(batch, training=False)
    if output.shape != (1, len(TYPE_CLASSES)):
        raise ValueError("Expected three probabilities for one image.")
    probabilities = tuple(float(value) for value in output[0])
    if not all(0.0 <= value <= 1.0 for value in probabilities):
        raise ValueError("The disease-type model returned an invalid probability.")
    if not isclose(sum(probabilities), 1.0, abs_tol=1e-5):
        raise ValueError("The disease-type model probabilities do not sum to one.")
    return TypePrediction(probabilities)
