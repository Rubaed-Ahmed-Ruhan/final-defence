"""Screening, explanation, report and Streamlit regression checks."""
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import pypdfium2 as pdfium
from streamlit.testing.v1 import AppTest
import tensorflow as tf

import app
import gradcam
import unified_screening as unified
from inference import (DEFAULT_MODE, MODES, MODEL_PATHS, TYPE_MODEL_PATH, TYPE_CLASSES,
                       decode_image, load_model, load_type_model, predict, predict_type,
                       preprocess_image)
from screening import ScreeningResult as R
from screening_report import build_report
from ui_content import result_copy, tr


def photo(seed=1):
    image = Image.fromarray(np.random.default_rng(seed).integers(0, 256, (45, 60, 3), dtype=np.uint8))
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def stub(value):
    return Mock(return_value=np.array(value))


class ScreeningTests(unittest.TestCase):
    def test_boundaries_and_failures(self):
        for mode in MODES:
            for a, b, expected in [
                (.4999, .4999, R.HEALTHY), (.5, .5, R.DISEASE_SUSPECTED),
                (.4999, .5, R.UNCERTAIN), (.5, .4999, R.UNCERTAIN),
                (float("nan"), .8, None), (.1, 1.2, None), (-.1, .1, None),
                (None, .8, None),
            ]:
                with self.subTest(mode=mode, a=a, b=b):
                    models = [FileNotFoundError() if a is None else stub([[a]]), stub([[b]]),
                              stub([[.8, .1, .1]])]
                    with patch.object(app, "cached_model", side_effect=models) as loader:
                        run = app.screen_image(None, mode)
                    self.assertIs(run.binary_result, expected)
                    self.assertEqual(run.mode, mode)
                    self.assertEqual(run.models, tuple(MODES[mode]["models"]))
                    paths = [MODEL_PATHS[name] for name in run.models]
                    if expected is R.DISEASE_SUSPECTED:
                        paths.append(TYPE_MODEL_PATH)
                    self.assertEqual([call.args[0] for call in loader.call_args_list], paths)

    def test_subtype_preserves_primary(self):
        for followup, expected in [(stub([[1, 0, 0]]), "Anthracnose"),
                                   (stub([[0, 1, 0]]), "fruit_fly"),
                                   (stub([[0, 0, 1]]), "healthy_guava"),
                                   (FileNotFoundError(), None)]:
            with patch.object(app, "cached_model", side_effect=[stub([[1]]), stub([[1]]), followup]):
                run = app.screen_image(None)
            self.assertIs(run.binary_result, R.DISEASE_SUSPECTED)
            self.assertIs(run.result, R.DISEASE_SUSPECTED)
            self.assertEqual(run.type_prediction.label if run.type_prediction else None, expected)

    def test_real_models(self):
        batches = [preprocess_image(decode_image(photo(seed))) for seed in (1, 2)]
        sample = preprocess_image(Image.new("RGB", (40, 30), (0, 128, 255)))
        self.assertEqual(tuple(sample.shape), (1, 224, 224, 3))
        np.testing.assert_allclose(sample[0, 0, 0], [-1, 128/127.5-1, 1], atol=1e-6)
        for name, path in MODEL_PATHS.items():
            model = load_model(path)
            for batch in batches:
                score = predict(model, batch)
                self.assertTrue(0 <= score.diseased_score <= 1)
                if name.startswith("Original_"):
                    domain = name.split("_")[1].lower()
                    legacy = app.cached_model(Path(f"Model/{domain}_mobilenetv2_binary_best.keras"))
                    self.assertEqual(score, predict(legacy, batch))
                if name in ("Original_Field", "Original_Lab", "D3_CORAL"):
                    for diseased in (True, False):
                        heatmap = gradcam.gradcam_heatmap(model, batch, diseased=diseased)
                        self.assertEqual(heatmap.shape, (7, 7))
                        self.assertTrue(np.all((heatmap >= 0) & (heatmap <= 1)))
                if name == "D3_CORAL":
                    # Observe the actual head call during Grad-CAM reconstruction.
                    head = model.get_layer("binary_prediction")
                    values = []
                    original = head.call
                    def capture(inputs, **kwargs):
                        value = original(inputs, **kwargs)
                        values.append(float(value[0, 0]))
                        return value
                    with patch.object(head, "call", side_effect=capture):
                        gradcam.gradcam_heatmap(model, batch, diseased=True)
                    self.assertLessEqual(abs(values[-1] - score.diseased_score), 1e-6)
        app.cached_model.clear()
        for mode, settings in MODES.items():
            for batch in batches:
                expected = [predict(app.cached_model(MODEL_PATHS[name]), batch) for name in settings["models"]]
                votes = sum(result.diseased_score >= .5 for result in expected)
                with patch.object(unified, "resources", side_effect=AssertionError("unexpected unified load")):
                    run = app.screen_image(batch, mode)
                self.assertEqual(list(run.binary.values()), expected)
                self.assertIs(run.binary_result, (R.HEALTHY, R.UNCERTAIN, R.DISEASE_SUSPECTED)[votes])
                self.assertIsNone(run.anomaly_result)
        subtype = load_type_model(TYPE_MODEL_PATH)
        pred = predict_type(subtype, batches[0])
        self.assertEqual(len(TYPE_CLASSES), len(pred.probabilities))
        heatmap = gradcam.type_gradcam_heatmap(subtype, batches[0], class_index=pred.class_index)
        self.assertEqual(heatmap.shape, (7, 7))
        self.assertTrue(np.isfinite(heatmap).all())
        image = decode_image(photo())
        self.assertEqual(gradcam.overlay_heatmap(image, heatmap).size, image.size)
        zeros = tf.zeros((1, 7, 7, 1))
        self.assertFalse(gradcam._normalized_heatmap(zeros, zeros).any())
        with self.assertRaises(ValueError):
            gradcam._normalized_heatmap(zeros, None)

    def test_unified_boundaries_and_gating(self):
        config = unified.load_config()
        t = config["anomaly_threshold"]
        for score, distance, expected in [
            (.5, t, R.DISEASE_SUSPECTED), (.5, 1, R.DISEASE_SUSPECTED),
            (.4999, np.nextafter(t, 1), R.UNCERTAIN), (.4999, t, R.HEALTHY),
            (.4999, np.nextafter(t, 0), R.HEALTHY),
        ]:
            decision = unified.classify(score, distance, config)
            self.assertIs(decision, expected)
            record = unified.UnifiedResult(unified.Prediction(score), distance, t, decision)
            with patch.object(unified, "evaluate", return_value=record), patch.object(
                app, "cached_model", return_value=stub([[0, 0, 1]])
            ) as loader:
                run = app.screen_image(None, unified.MODE)
            self.assertIs(run.binary_result, expected)
            if decision is R.DISEASE_SUSPECTED:
                loader.assert_called_once_with(TYPE_MODEL_PATH)
                self.assertIs(run.result, R.DISEASE_SUSPECTED)
                self.assertEqual(run.type_prediction.label, "healthy_guava")
            else:
                loader.assert_not_called()
        for score, distance in [(np.nan, t), (-1, t), (2, t), (.8, np.inf), (.8, -1)]:
            with self.assertRaises(ValueError):
                unified.classify(score, distance, config)
        for failure in (FileNotFoundError("reference bank"), ValueError("invalid features")):
            with patch.object(unified, "resources", side_effect=failure), patch.object(app, "cached_model") as loader:
                run = app.screen_image(None, unified.MODE)
                self.assertIsNone(run.result)
                self.assertTrue(run.errors)
                loader.assert_not_called()

    def test_reference_validation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bank.npy"
            for bank in [np.ones((2, 1)), np.zeros((2, 2)), np.eye(2) * 2, np.eye(2) * np.nan]:
                np.save(path, bank.astype(np.float32))
                with self.assertRaises(ValueError):
                    unified.load_bank(path, 2, 2)
        for vector in [np.zeros((1, 2)), np.array([[0, np.nan]]), np.zeros((1, 3))]:
            with self.assertRaises(ValueError):
                unified.anomaly_score(vector, np.eye(2), 1)

    def test_unified_real_inference_and_gradcam(self):
        model, extractor, bank, config = unified.resources()
        raw = np.load(unified.PACKAGE / config["reference_features_file"], allow_pickle=False).astype("float64")
        for seed in (1, 2):
            batch = preprocess_image(decode_image(photo(seed)))
            result = unified.evaluate(batch)
            query = extractor([batch], training=False)[1].numpy()[0].astype("float64")
            cosine = (raw @ query) / (np.linalg.norm(raw, axis=1) * np.linalg.norm(query))
            self.assertAlmostEqual(result.anomaly, np.sort(1 - cosine)[:5].mean(), delta=1e-6)
            direct = float(model(batch, training=False)[0, 0])
            self.assertAlmostEqual(result.prediction.diseased_score, direct, delta=1e-6)
            head = model.layers[-1]
            original = head.call
            captured = []
            def capture(inputs, **kwargs):
                output = original(inputs, **kwargs)
                captured.append(float(output[0, 0]))
                return output
            with patch.object(head, "call", side_effect=capture):
                heatmap = gradcam.gradcam_heatmap(model, batch, diseased=result.prediction.label == "Diseased")
            self.assertAlmostEqual(captured[-1], direct, delta=1e-6)
            self.assertEqual(heatmap.shape, (7, 7))
            self.assertTrue(np.all((heatmap >= 0) & (heatmap <= 1)))

    def test_localized_pdf(self):
        image = decode_image(photo())
        for lang in ("en", "bn"):
            for mode in MODES:
                data = build_report(image, lang, datetime(2026, 11, 27, 20, 15, tzinfo=timezone.utc),
                                    *result_copy(lang, R.UNCERTAIN),
                                    [f"Original_Field · {tr(lang, 'diseased_score')} 0.0569"],
                                    mode=tr(lang, mode), primary=tr(lang, "uncertain"))
                with pdfium.PdfDocument(data) as doc:
                    page = doc[0]
                    self.assertGreater(page.render().to_pil().convert("L").getextrema()[1], 0)
                    content = page.get_textpage().get_text_bounded()
                    self.assertIn("GuavaCare AI", content)
                    self.assertIn("Original_Field", content)
                    self.assertIn("2026-11-28 02:15:00+06:00", content)
                    self.assertIn("Asia/Dhaka", content)
                    self.assertIn("0.0569", content)
                    if lang == "bn":
                        self.assertRegex(content, "[\u0980-\u09ff]")
                    else:
                        self.assertIn(tr(lang, mode), content)
                        self.assertIn("Uncertain — Model Disagreement", content)
                        self.assertIn("Further Inspection Required", content)
                    self.assertNotIn("LODO", content)

    def test_standard_pdf_with_unified_research_in_both_languages(self):
        gui = AppTest.from_file(str(Path(app.__file__)), default_timeout=90)
        image = photo()
        record = unified.UnifiedResult(unified.Prediction(.2), .31, unified.load_config()["anomaly_threshold"], R.UNCERTAIN)
        with patch("streamlit.file_uploader", return_value=BytesIO(image)), patch.object(
            unified, "evaluate", return_value=record
        ), patch("screening_report.build_report", wraps=build_report) as report:
            gui.run()
            gui.selectbox[0].set_value(unified.MODE).run()
            for lang in ("bn", "en"):
                if lang == "en":
                    gui.button(key="gc_language_switch").click().run()
                self.assertFalse(gui.exception)
                args, kwargs = report.call_args
                self.assertEqual(kwargs["mode"], tr(lang, DEFAULT_MODE))
                self.assertNotIn(tr(lang, "anomaly_uncertain"), kwargs["primary"])
                self.assertNotEqual(args[4], tr(lang, "anomaly_guidance"))
                self.assertNotIn(tr(lang, "anomaly_high"), args[5])
                np.testing.assert_array_equal(args[0], decode_image(image))
                with pdfium.PdfDocument(build_report(*args, **kwargs)) as pdf:
                    content = " ".join(page.get_textpage().get_text_bounded() for page in pdf)
                    for value in ("Original_Field", "Original_Lab", "Asia/Dhaka"):
                        self.assertIn(value, content)
                    self.assertGreater(pdf[0].render().to_pil().width, 0)

    def test_unresolved_subtype_in_gui_and_pdf(self):
        app.st.cache_resource.clear()
        self.addCleanup(app.st.cache_resource.clear)
        image = photo()
        record = unified.UnifiedResult(unified.Prediction(.9), .31, unified.load_config()["anomaly_threshold"],
                                       R.DISEASE_SUSPECTED)

        def model_for(path):
            return stub([[1e-8, .99999998, 1e-8]]) if path == TYPE_MODEL_PATH else stub([[.9]])

        with patch("streamlit.file_uploader", return_value=BytesIO(image)), patch.object(
            unified, "evaluate", return_value=record
        ), patch("inference.load_model", side_effect=model_for), patch(
            "inference.load_type_model", side_effect=model_for
        ), patch("screening_report.build_report", wraps=build_report) as report:
            for lang, heading in [
                ("en", "Disease Suspected — Type Unresolved"),
                ("bn", "রোগের সন্দেহ আছে — ধরন অনির্ধারিত"),
            ]:
                gui = AppTest.from_file(str(Path(app.__file__)), default_timeout=90)
                gui.query_params["lang"] = lang
                gui.run()
                for mode in app.SCREENING_MODES:
                    with self.subTest(lang=lang, mode=mode):
                        if mode != DEFAULT_MODE:
                            gui.selectbox[0].set_value(mode).run()
                        self.assertFalse(gui.exception)
                        self.assertTrue(gui.warning)
                        self.assertIn(tr(lang, "type_experimental"), [caption.value for caption in gui.caption])
                        self.assertEqual({metric.label: metric.value for metric in gui.metric
                                          if metric.label in TYPE_CLASSES},
                                         {"Anthracnose": "1e-08", "fruit_fly": "0.99999998", "healthy_guava": "1e-08"})
                        args, kwargs = report.call_args
                        self.assertEqual(args[3], heading)
                        self.assertTrue(args[5])
                        for label in TYPE_CLASSES:
                            self.assertNotIn(label, " ".join(args[5]))
                        with pdfium.PdfDocument(build_report(*args, **kwargs)) as pdf:
                            content = " ".join(page.get_textpage().get_text_bounded() for page in pdf)
                            if lang == "en":
                                self.assertIn(heading, " ".join(content.split()))
                            else:
                                # PDF text extraction can reorder Bengali shaped glyphs.
                                self.assertIn("— ধরন", content)
                                self.assertGreater(pdf[0].render().to_pil().width, 0)
                            self.assertNotIn("Fruit Fly", content)

    def test_gui_workflow(self):
        gui = AppTest.from_file(str(Path(app.__file__)), default_timeout=90)
        with patch("inference.load_model") as loader, patch("streamlit.file_uploader") as upload, patch(
            "screening_report.build_report", wraps=build_report
        ) as report:
            def model_for(path):
                return stub([[.9 if path.stem == "D3_CORAL" else .2]])
            loader.side_effect = model_for
            upload.return_value = None
            gui.run()
            self.assertFalse(gui.radio)
            self.assertEqual(gui.session_state.gc_lang, "bn")
            self.assertEqual(gui.session_state.gc_theme, "light")
            upload.return_value = BytesIO(b"invalid")
            gui.run()
            self.assertTrue(gui.error)
            upload.return_value = BytesIO(photo())
            app.cached_model.clear()
            gui.button(key="gc_language_switch").click().run()
            gui.button(key="gc_theme_switch").click().run()
            self.assertEqual(gui.session_state.gc_theme, "dark")
            self.assertEqual(gui.session_state.gc_lang, "en")
            self.assertIn("Healthy", report.call_args.kwargs["primary"])
            self.assertFalse(any("LODO" in str(c) for c in loader.call_args_list))
            with patch("gradcam.gradcam_heatmap", side_effect=ValueError("missing layer")):
                gui.toggle(key="gc_heatmaps").set_value(True).run()
                self.assertTrue(gui.warning)
                self.assertIn("Healthy", report.call_args.kwargs["primary"])
                gui.toggle(key="gc_heatmaps").set_value(False).run()
            gui.selectbox[0].set_value("domain_adaptive_screening").run()
            self.assertEqual(tr("en", DEFAULT_MODE), report.call_args.kwargs["mode"])
            self.assertIn("Healthy", report.call_args.kwargs["primary"])
            self.assertIn("Further Inspection Required", gui.info[0].value)
            self.assertIn("Do not assume the fruit is healthy.", gui.info[0].value)
            with patch.object(unified, "evaluate", return_value=unified.UnifiedResult(
                unified.Prediction(.2), .31, unified.load_config()["anomaly_threshold"], R.UNCERTAIN
            )):
                gui.selectbox[0].set_value(unified.MODE).run()
                self.assertIn("healthy reference patterns", gui.info[0].value)
                self.assertNotIn("Anomaly threshold", str(report.call_args.args[5]))
                self.assertNotIn("disagree", str(report.call_args).lower())
                gui.selectbox[0].set_value(None).run()
                self.assertNotIn("Anomaly", str(report.call_args))
            gui.button(key="gc_lodo_run").click().run()
            self.assertEqual(set(gui.session_state.gc_lodo_results), {"LODO_A", "LODO_B"})
            self.assertNotIn("LODO", str(report.call_args))
            gui.checkbox(key="gc_pdf_predictions").uncheck().run()
            self.assertEqual(report.call_args.args[5], [])
            upload.return_value = BytesIO(photo(2))
            gui.run()
            self.assertNotIn("gc_lodo_results", gui.session_state)
            np.testing.assert_array_equal(report.call_args.args[0], decode_image(photo(2)))
            self.assertFalse(gui.exception)


if __name__ == "__main__":
    unittest.main()
