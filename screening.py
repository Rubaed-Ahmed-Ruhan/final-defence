"""Decisions for the binary screen and its conditional disease-type follow-up."""

from enum import Enum


class ScreeningResult(str, Enum):
    HEALTHY = "Healthy / সুস্থ"
    DISEASE_SUSPECTED = "Disease Suspected — Type Unknown / রোগের সন্দেহ আছে — ধরন অজানা"
    UNCERTAIN = "Uncertain / ফলাফল অনিশ্চিত"
    SUSPECTED_ANTHRACNOSE = "Suspected Anthracnose / অ্যানথ্রাকনোজের সন্দেহ"
    SUSPECTED_FRUIT_FLY = "Suspected Fruit Fly Damage / ফলের মাছির আক্রমণের সন্দেহ"
    TYPE_CONFLICT = "type_model_healthy_after_diseased_screen"

    @property
    def heading(self) -> str:
        if self is ScreeningResult.TYPE_CONFLICT:
            return ScreeningResult.DISEASE_SUSPECTED.value
        return self.value


def combine_binary_labels(first_label: str, second_label: str) -> ScreeningResult:
    """Interpret a complete pair of model labels at the inference threshold."""
    valid_labels = ("Healthy", "Diseased")
    if first_label not in valid_labels or second_label not in valid_labels:
        raise ValueError("Expected a Healthy or Diseased label from each binary model.")
    if first_label != second_label:
        return ScreeningResult.UNCERTAIN
    if first_label == "Healthy":
        return ScreeningResult.HEALTHY
    return ScreeningResult.DISEASE_SUSPECTED


def resolve_disease_type(type_label: str | None) -> ScreeningResult:
    """Refine two Diseased votes using the type model's winning class, if available."""
    if type_label is None:
        return ScreeningResult.DISEASE_SUSPECTED
    if type_label == "healthy_guava":
        return ScreeningResult.TYPE_CONFLICT
    if type_label == "Anthracnose":
        return ScreeningResult.SUSPECTED_ANTHRACNOSE
    if type_label == "fruit_fly":
        return ScreeningResult.SUSPECTED_FRUIT_FLY
    raise ValueError(f"Unrecognized disease-type model label: {type_label!r}")
