"""Bilingual guava fruit screening with optional model diagnostics."""

from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
import logging
from pathlib import Path

from PIL import Image
import streamlit as st
import tensorflow as tf

import unified_screening as unified
import phase_j
from gradcam import gradcam_heatmap, overlay_heatmap, type_gradcam_heatmap
from inference import (
    DEFAULT_MODE, MODES, MODEL_PATHS, RESEARCH_MODELS, THRESHOLD, TYPE_CLASSES, TYPE_MODEL_PATH, Prediction, TypePrediction,
    decode_image, load_model, load_type_model, predict, predict_type, preprocess_image,
)
from screening import ScreeningResult, combine_binary_labels
from screening_report import DHAKA, build_report
from guavacare_home import show_how_it_works
from ui_content import result_copy, tr

SCREENING_MODES = {**MODES, unified.MODE: {"models": [unified.MODEL_NAME]}}
TYPE_NAME = "Disease Type Model"
LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def cached_model(path: Path) -> tf.keras.Model:
    if path == TYPE_MODEL_PATH:
        return load_type_model(path)
    return load_model(path)


@dataclass
class ScreeningRun:
    mode: str
    models: tuple[str, ...]
    binary: dict[str, Prediction] = field(default_factory=dict)
    anomaly_result: unified.UnifiedResult | None = None
    binary_result: ScreeningResult | None = None
    type_prediction: TypePrediction | None = None
    phase_j_result: phase_j.Result | None = None
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def result(self) -> ScreeningResult | None:
        """Report the primary decision independently of experimental subtype scores."""
        return self.binary_result


def screen_image(batch: tf.Tensor, mode: str = DEFAULT_MODE) -> ScreeningRun:
    """Evaluate the selected primary policy before any subtype follow-up."""
    run = ScreeningRun(mode, tuple(SCREENING_MODES[mode]["models"]))
    if mode == unified.MODE:
        try:
            result = unified.evaluate(batch)
            run.anomaly_result = result
            run.binary[unified.MODEL_NAME] = result.prediction
            run.binary_result = result.decision
        except Exception as exc:
            LOGGER.exception("Unified screening failed")
            run.errors[unified.MODEL_NAME] = str(exc)
    else:
        for name in run.models:
            path = MODEL_PATHS[name]
            try:
                run.binary[name] = predict(cached_model(path), batch)
            except Exception as exc:
                LOGGER.exception("Binary screening failed for %s", path)
                run.errors[name] = f"{path.as_posix()} — {exc}"

        if len(run.binary) == 2:
            run.binary_result = combine_binary_labels(*(run.binary[name].label for name in run.models))
    if run.binary_result is ScreeningResult.DISEASE_SUSPECTED:
        try:
            run.type_prediction = predict_type(cached_model(TYPE_MODEL_PATH), batch)
        except Exception as exc:
            LOGGER.exception("Disease type screening failed for %s", TYPE_MODEL_PATH)
            run.errors[TYPE_NAME] = f"{TYPE_MODEL_PATH.as_posix()} — {exc}"
    return run


def text(key: str, **fields: object) -> str:
    return tr(st.session_state.gc_lang, key, **fields)


def model_name(name: str) -> str:
    return text("type_model") if name == TYPE_NAME else name


def primary_label(run: ScreeningRun) -> str:
    key = {ScreeningResult.HEALTHY: "healthy", ScreeningResult.DISEASE_SUSPECTED: "diseased",
           ScreeningResult.UNCERTAIN: "uncertain", None: "incomplete_label"}[run.binary_result]
    if run.mode == unified.MODE and run.binary_result is ScreeningResult.UNCERTAIN:
        key = "anomaly_uncertain"
    return text("primary") + " · " + text(key)


def show_disclaimer() -> None:
    with st.container(key="gc_disclaimer"):
        st.caption(text("disclaimer"))


def show_screening_result(run: ScreeningRun) -> None:
    result = run.result
    if result is None:
        st.error(text("unified_incomplete" if run.mode == unified.MODE else "result_incomplete"))
    else:
        heading, guidance = result_copy(st.session_state.gc_lang, result, unified=run.mode == unified.MODE)
        if result is ScreeningResult.DISEASE_SUSPECTED:
            verified = run.phase_j_result.verified_class if run.phase_j_result else -1
            english = st.session_state.gc_lang == "en"
            headings = {
                0: ("অ্যানথ্রাকনোজ রোগের সন্দেহ", "Suspected Anthracnose"),
                1: ("ফলের মাছি পোকার আক্রমণের সন্দেহ", "Suspected Fruit Fly Damage"),
            }
            heading = headings.get(verified, ("রোগের সন্দেহ আছে — ধরন অনির্ধারিত",
                                               "Disease Suspected — Type Unknown"))[int(english)]
            if verified in headings:
                guidance = ("Experimental Phase J prediction. An agricultural specialist must confirm the diagnosis."
                            if english else "Phase J-এর পরীক্ষামূলক পূর্বাভাস। রোগ নির্ণয় নিশ্চিত করতে কৃষি বিশেষজ্ঞের পরীক্ষা প্রয়োজন।")
        display, icon = {
            ScreeningResult.HEALTHY: (st.success, "✅"),
            ScreeningResult.UNCERTAIN: (st.info, "🔎"),
        }.get(result, (st.warning, "🔎"))
        display(f"**{heading}**\n\n{guidance}", icon=icon)
    if run.mode == DEFAULT_MODE:
        show_disclaimer()


def show_heatmaps(run: ScreeningRun, image: Image.Image, batch: tf.Tensor) -> None:
    names = list(run.binary)
    if run.type_prediction is not None:
        names.append(TYPE_NAME)
    key = "gc_heatmaps" if run.mode == DEFAULT_MODE else f"gc_heatmaps_{run.mode}"
    if not names or not st.toggle(text("heatmaps_toggle"), key=key):
        return
    st.caption(text("heatmaps_description"))
    if run.mode == unified.MODE:
        st.caption(text("classifier_heatmap"))
    with st.spinner(text("heatmaps_spinner")):
        for column, name in zip(st.columns(len(names)), names):
            with column:
                try:
                    if name == TYPE_NAME:
                        prediction = run.type_prediction
                        label = prediction.label
                        heatmap = type_gradcam_heatmap(cached_model(TYPE_MODEL_PATH), batch, class_index=prediction.class_index)
                    else:
                        label = run.binary[name].label
                        model = unified.resources()[0] if name == unified.MODEL_NAME else cached_model(MODEL_PATHS[name])
                        heatmap = gradcam_heatmap(model, batch, diseased=label == "Diseased")
                    st.markdown(f"**{model_name(name)} · {label}**")
                    st.image(overlay_heatmap(image, heatmap), width="stretch")
                    if not heatmap.any():
                        st.caption(text("heatmaps_empty"))
                except Exception:
                    LOGGER.exception("Grad-CAM failed for %s", name)
                    st.warning(text("heatmaps_error", name=model_name(name)))


def anomaly_details(result: unified.UnifiedResult) -> list[str]:
    status = "anomaly_high" if result.anomaly > result.threshold else "anomaly_within"
    return [f"{text('anomaly_score')} · {result.anomaly:.6f}",
            f"{text('anomaly_threshold')} · {result.threshold}",
            text(status)]


def show_phase_j(result: phase_j.Result | None) -> None:
    en = st.session_state.gc_lang == "en"
    st.markdown("**Phase J · EfficientNetB0 + SVM**")
    st.caption(text("type_experimental"))
    st.caption("Phase J rejected 87 of 102 unlabeled primary field photos. Grad-CAM below explains the existing neural classifiers only."
               if en else "মাঠের ১০২টি শ্রেণিচিহ্নহীন ছবির মধ্যে ৮৭টি Phase J প্রত্যাখ্যান করেছে। নিচের Grad-CAM শুধু আগের নিউরাল মডেলগুলোর ফল ব্যাখ্যা করে।")
    if result is None:
        st.warning(text("model_error"))
        return
    st.write(f"SVM · {text('class_label')} · {TYPE_CLASSES[result.predicted]}")
    reasons = {
        None: ("গৃহীত", "Accepted"),
        "distance": ("প্রত্যাখ্যাত — নির্বাচিত শ্রেণির দূরত্ব সীমা অতিক্রম করেছে।",
                     "Rejected — distance exceeds the predicted class threshold."),
        "agreement": ("প্রত্যাখ্যাত — নিকটতম শ্রেণি ও SVM শ্রেণি ভিন্ন।",
                      "Rejected — nearest class and SVM disagree."),
    }
    st.write(reasons[result.rejection][int(en)])
    st.table({"Class" if en else "শ্রেণি": TYPE_CLASSES,
              "Mean cosine distance (5 neighbors)" if en else "৫ প্রতিবেশীর গড় কোসাইন দূরত্ব": result.distances,
              "Rejection threshold" if en else "প্রত্যাখ্যানের সীমা": result.thresholds})


def show_research_details(run: ScreeningRun, image: Image.Image, batch: tf.Tensor) -> None:
    with st.expander(text("research_details"), expanded=False):
        st.caption(text(run.mode))
        agreement = {
            ScreeningResult.HEALTHY: "both_healthy",
            ScreeningResult.DISEASE_SUSPECTED: "both_diseased",
            ScreeningResult.UNCERTAIN: "uncertain",
            None: "incomplete",
        }
        if run.mode == unified.MODE:
            st.write(primary_label(run))
            if run.anomaly_result is not None:
                for line in anomaly_details(run.anomaly_result):
                    st.write(line)
        else:
            st.write(f"**{text('agreement_title')}** · {text(agreement[run.binary_result])}")
        st.caption(text("threshold", threshold=THRESHOLD))
        for column, name in zip(st.columns(len(run.models)), run.models):
            with column.container(border=True):
                st.markdown(f"**{model_name(name)}**")
                if name in run.errors:
                    st.error(f"{text('model_error')} {run.errors[name]}")
                else:
                    result = run.binary[name]
                    st.write(f"{text('class_label')} · **{result.label}**")
                    st.metric(text("diseased_score"), f"{result.diseased_score:.4f}")

        if run.binary_result is ScreeningResult.DISEASE_SUSPECTED:
            show_phase_j(run.phase_j_result)
        with st.expander("Legacy research · MobileNetV2" if st.session_state.gc_lang == "en"
                         else "পুরোনো গবেষণা · MobileNetV2", expanded=False):
            st.markdown(f"**{model_name(TYPE_NAME)}**")
            st.caption(text("type_experimental"))
            if TYPE_NAME in run.errors:
                st.error(f"{text('model_error')} {run.errors[TYPE_NAME]}")
            elif run.type_prediction is None:
                st.caption(text("type_skipped"))
            else:
                st.write(f"{text('class_label')} · **{run.type_prediction.label}**")
                if run.type_prediction.label == "healthy_guava":
                    st.caption(text("type_conflict"))
                for column, label, probability in zip(st.columns(3), TYPE_CLASSES, run.type_prediction.probabilities):
                    column.metric(label, f"{probability:.9g}")
        show_heatmaps(run, image, batch)


@st.fragment
def show_lodo(batch: tf.Tensor) -> None:
    with st.expander(text("lodo_title")):
        st.caption(text("lodo_description"))
        if st.button(text("lodo_run"), key="gc_lodo_run"):
            results = {}
            for name in RESEARCH_MODELS:
                try:
                    results[name] = predict(cached_model(MODEL_PATHS[name]), batch)
                except Exception:
                    LOGGER.exception("Research prediction failed for %s", name)
                    results[name] = None
            st.session_state.gc_lodo_results = results
        for name, prediction in st.session_state.get("gc_lodo_results", {}).items():
            st.markdown(f"**{name}**")
            if prediction is None:
                st.warning(text("model_error"))
            else:
                st.write(f"{text(prediction.label.lower())} · {text('diseased_score')} {prediction.diseased_score:.4f}")


@st.fragment
def show_report(run: ScreeningRun, image: Image.Image, screened_at: datetime) -> None:
    if run.result is None:
        return
    lang = st.session_state.gc_lang
    heading, guidance = result_copy(lang, run.result, unified=run.mode == unified.MODE)
    predictions = [
        f"{model_name(name)} · {text(prediction.label.lower())} · {text('diseased_score')} {prediction.diseased_score:.4f}"
        for name, prediction in run.binary.items()
    ]
    if run.anomaly_result is not None:
        predictions.extend(anomaly_details(run.anomaly_result))
    include_predictions = st.checkbox(text("report_predictions"), value=True, key="gc_pdf_predictions")
    try:
        data = build_report(image, lang, screened_at, heading, guidance,
                            predictions if include_predictions else [],
                            mode=text(run.mode), primary=primary_label(run))
    except Exception:
        LOGGER.exception("PDF creation failed")
        st.warning(text("report_error"))
        return
    st.download_button(text("report_download"), data, file_name=f"GuavaCare-{screened_at:%Y%m%d-%H%M%S}-{lang}.pdf",
                       mime="application/pdf", icon=":material/download:", on_click="ignore")


def switch_theme() -> None:
    theme = "light" if st.session_state.gc_theme == "dark" else "dark"
    st.session_state.gc_theme = theme
    st.query_params["theme"] = theme


@st.fragment
def theme_control() -> None:
    if "gc_theme" not in st.session_state:
        st.session_state.gc_theme = "dark" if st.query_params.get("theme") == "dark" else "light"
    dark = st.session_state.gc_theme == "dark"
    with st.container(key=f"gc_theme_{st.session_state.gc_theme}", horizontal=True,
                      horizontal_alignment="right"):
        lang = st.session_state.gc_lang
        if st.button("English" if lang == "bn" else "বাংলা", icon=":material/translate:",
                     help=text("language_label"), key="gc_language_switch"):
            st.session_state.gc_lang = "en" if lang == "bn" else "bn"
            st.query_params["lang"] = st.session_state.gc_lang
            st.rerun()
        st.button(text("to_light" if dark else "to_dark"),
                  icon=":material/light_mode:" if dark else ":material/dark_mode:",
                  key="gc_theme_switch", on_click=switch_theme)


def analyze(image, batch, mode):
    run = screen_image(batch, mode)
    if run.binary_result is ScreeningResult.DISEASE_SUSPECTED:
        try:
            run.phase_j_result = phase_j.evaluate(image)
        except Exception:
            LOGGER.exception("Phase J inference failed")
    return run


@st.fragment
def show_advanced(image, batch):
    english = st.session_state.gc_lang == "en"
    with st.expander("Advanced Research" if english else "উন্নত গবেষণা", expanded=False):
        labels = {mode: text(mode) for mode in SCREENING_MODES if mode != DEFAULT_MODE}
        mode = st.selectbox(text("mode_selector"), list(labels),
                            index=None, placeholder="Choose a research mode" if english else "গবেষণার পদ্ধতি বেছে নিন",
                            format_func=labels.__getitem__, key="gc_research_mode")
        if mode:
            with st.spinner(text("checking")):
                research = analyze(image, batch, mode)
            st.caption(text(mode))
            show_screening_result(research)
            show_research_details(research, image, batch)


def main() -> None:
    if "gc_lang" not in st.session_state:
        st.session_state.gc_lang = "en" if st.query_params.get("lang") == "en" else "bn"
    st.set_page_config(page_title=f"GuavaCare AI · {text('hero_title')}", page_icon="🌿", layout="wide")
    st.html(Path(__file__).with_name("ui.css"))
    theme_control()
    st.html(f"""
        <header class="gc-hero" lang="{st.session_state.gc_lang}">
          <div class="gc-hero-copy">
            <span class="gc-hero-brand" lang="en">GuavaCare AI</span>
            <h1>{text('hero_title')}</h1>
          </div>
          <img class="gc-botanical" src="app/static/guava-botanical.webp" alt="">
        </header>
    """)
    with st.container(key="gc_upload"):
        st.write(text("upload_hint"))
        upload = st.file_uploader(
            text("uploader_label"), key="gc_photo", type=["jpg", "jpeg", "png"],
            help=text("upload_hint"),
        )
    image_bytes = upload.getvalue() if upload is not None else None
    image_key = sha256(image_bytes).digest() if image_bytes is not None else None
    if image_key != st.session_state.get("gc_image_key"):
        st.session_state.gc_image_key = image_key
        st.session_state.pop("gc_lodo_results", None)
        st.session_state.pop("gc_research_mode", None)
    if upload is None:
        show_disclaimer()
        show_how_it_works(st.session_state.gc_lang, DEFAULT_MODE, MODES[DEFAULT_MODE]["models"])
        return
    try:
        image = decode_image(image_bytes)
    except ValueError as exc:
        st.error(text("invalid_image"))
        if isinstance(exc.__cause__, (Image.DecompressionBombError, Image.DecompressionBombWarning)):
            st.caption(text("smaller_photo"))
        show_how_it_works(st.session_state.gc_lang, DEFAULT_MODE, MODES[DEFAULT_MODE]["models"])
        return

    with st.spinner(text("checking")):
        batch = preprocess_image(image)
        run = analyze(image, batch, DEFAULT_MODE)
        screened_at = datetime.now(DHAKA)
    with st.container(key="gc_summary"):
        result_column, photo_column = st.columns([3, 2])
        with result_column:
            st.caption(text(run.mode))
            if run.binary_result is not ScreeningResult.UNCERTAIN:
                st.markdown(f"**{primary_label(run)}**")
            show_screening_result(run)
            show_report(run, image, screened_at)
        with photo_column:
            preview = image.copy()
            preview.thumbnail((720, 380))
            st.image(preview, caption=text("preview"))
    with st.container(key="gc_research"):
        show_research_details(run, image, batch)
        show_lodo(batch)
        show_advanced(image, batch)
    show_how_it_works(st.session_state.gc_lang, DEFAULT_MODE, MODES[DEFAULT_MODE]["models"])


if __name__ == "__main__":
    main()
