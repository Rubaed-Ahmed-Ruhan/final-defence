from io import BytesIO
import unittest
from unittest.mock import patch

import app
import phase_j
from streamlit.testing.v1 import AppTest
from test_screening import photo, stub


class PhaseJTests(unittest.TestCase):
    def test_automatic_subtype_workflow(self):
        gui = AppTest.from_file(app.__file__, default_timeout=90)
        app.st.cache_resource.clear()
        self.addCleanup(app.st.cache_resource.clear)
        record = app.unified.UnifiedResult(app.unified.Prediction(.9), .2, .25,
                                           app.ScreeningResult.DISEASE_SUSPECTED)
        result = phase_j.Result(0, (.1, .4, .5), (.2, .3, .4), None)
        with patch("streamlit.file_uploader", return_value=BytesIO(photo())) as upload, patch(
            "inference.load_model", return_value=stub([[.9]])
        ), patch("inference.load_type_model", return_value=stub([[0, 1, 0]])), patch.object(
            app.unified, "evaluate", return_value=record
        ) as unified, patch.object(phase_j, "evaluate", return_value=result) as evaluate:
            gui.run()
            evaluate.assert_called_once()
            self.assertIn("অ্যানথ্রাকনোজ রোগের সন্দেহ", gui.warning[0].value)
            gui.button(key="gc_language_switch").click().run()
            for mode in app.SCREENING_MODES:
                if mode != app.DEFAULT_MODE:
                    gui.selectbox[0].set_value(mode).run()
                self.assertFalse(gui.exception)
                self.assertIn("Suspected Anthracnose", gui.warning[0].value)
                self.assertIn("Experimental", gui.warning[0].value)
            upload.return_value = BytesIO(photo(2))
            for predicted, reason, expected in [(1, None, "Suspected Fruit Fly Damage"),
                                                (2, None, "Type Unknown"), (1, "distance", "Type Unknown")]:
                evaluate.return_value = phase_j.Result(predicted, result.distances, result.thresholds, reason)
                gui.run()
                self.assertIn(expected, gui.warning[0].value)
            unified.return_value = app.unified.UnifiedResult(app.unified.Prediction(.1), .1, .25,
                                                             app.ScreeningResult.HEALTHY)
            gui.run()
            self.assertIn("Type Unknown", gui.warning[0].value)
            self.assertFalse(gui.radio)
            self.assertFalse(any(x.key == "gc_phase_j" for x in gui.toggle))

