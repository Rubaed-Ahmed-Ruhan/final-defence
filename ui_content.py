"""Bangla and English display copy for the GuavaCare interface."""

from screening import ScreeningResult


# Each pair contains Bangla first and English second.
_TEXT = {
    "university": ("ড্যাফোডিল ইন্টারন্যাশনাল ইউনিভার্সিটি", "Daffodil International University (DIU)"),
    "report_title": ("ফল পরীক্ষার প্রতিবেদন", "Fruit screening report"),
    "report_time": ("পরীক্ষার সময়", "Screened at"),
    "report_download": ("প্রতিবেদন ডাউনলোড করুন (PDF)", "Download Report (PDF)"),
    "report_predictions": ("প্রতিবেদনে প্রাথমিক পরীক্ষার স্কোর রাখুন", "Include primary screening scores in the report"),
    "report_error": (
        "পিডিএফ তৈরি করা যায়নি। ফলাফল উপরে দেখুন। পিডিএফের জন্য প্রয়োজনীয় প্যাকেজ ও বাংলা ফন্ট ইনস্টল আছে কি না দেখুন।",
        "The PDF could not be created. Your screening result is above. Check the PDF dependencies and installed Bengali font.",
    ),
    "hero_title": (
        "পেয়ারা ফলের স্বাস্থ্য পরীক্ষা",
        "Check the health of your guava fruit",
    ),
    "hero_subtitle": (
        "ফলের একটি পরিষ্কার ছবি দিন। প্রাথমিক ফলাফল দেখে পরের পদক্ষেপ জেনে নিন।",
        "Upload a clear photo of the fruit for an AI screening result and guidance on what to do next.",
    ),
    "upload_title": ("পেয়ারার ছবি দিন", "Upload a guava photo"),
    "upload_hint": (
        "ভালো আলোয় তোলা একটি ছবি বেছে নিন, যাতে পুরো ফলটি দেখা যায়।",
        "Choose a well-lit photo that shows the whole fruit.",
    ),
    "uploader_label": ("ফলের ছবি বেছে নিন (JPG, JPEG বা PNG)", "Choose a fruit photo (JPG, JPEG or PNG)"),
    "preview": ("আপনার দেওয়া ছবি", "Your uploaded photo"),
    "disclaimer": (
        "গবেষণার জন্য তৈরি এই অ্যাপটি ছবি দেখে প্রাথমিক ধারণা দেয়। রোগ নিশ্চিত করতে কৃষি বিশেষজ্ঞের পরামর্শ নিন।",
        "This research prototype gives a preliminary estimate from a photo. Consult an agricultural specialist for a diagnosis.",
    ),
    "result_incomplete": (
        "পরীক্ষা সম্পূর্ণ হয়নি। দুটি প্রাথমিক পরীক্ষার ফল একসঙ্গে পাওয়া যায়নি। গবেষণার বিস্তারিত অংশ দেখুন।",
        "Screening is incomplete. Both primary results are needed. Open Research Details for more information.",
    ),
    "invalid_image": (
        "ছবিটি পড়া যায়নি। একটি বৈধ JPG, JPEG বা PNG ছবি দিয়ে আবার চেষ্টা করুন।",
        "We couldn't read the photo. Try again with a valid JPG, JPEG or PNG image.",
    ),
    "checking": ("ছবিটি পরীক্ষা করা হচ্ছে…", "Checking your photo…"),
    "smaller_photo": ("ছবিটি খুব বড়। ছোট আকারের ছবি বেছে নিন।", "This image is too large. Choose a smaller photo."),
    "research_details": ("গবেষণার বিস্তারিত / Research Details", "Research Details"),
    "agreement_title": ("প্রাথমিক মডেল দুটির সিদ্ধান্ত", "Agreement between the primary models"),
    "both_healthy": ("দুটি মডেলই Healthy দেখিয়েছে।", "Both models predicted Healthy."),
    "both_diseased": ("দুটি মডেলই Diseased দেখিয়েছে।", "Both models predicted Diseased."),
    "inspection_required": ("রোগ বা ক্ষতির সম্ভাবনা — আরও পরীক্ষা প্রয়োজন", "Further Inspection Required"),
    "incomplete": ("দুটি মডেলের ফল একসঙ্গে পাওয়া যায়নি।", "The pair of results is incomplete."),
    "threshold": (
        "রোগের স্কোর {threshold:.1f} বা বেশি হলে প্রাথমিক মডেলটি Diseased দেখায়।",
        "Each primary model reports Diseased at a Diseased score of {threshold:.1f} or higher.",
    ),
    "class_label": ("শ্রেণি", "Predicted class"),
    "diseased_score": ("রোগের স্কোর", "Diseased Score"),
    "unified_anomaly_screening": ("সমন্বিত মডেলে অস্বাভাবিকতা পরীক্ষা (গবেষণামূলক)", "Unified Anomaly Screening (Experimental)"),
    "unified_help": ("সমন্বিত মডেলটি রোগের লক্ষণ খোঁজে। রোগের স্কোর কম হলেও ছবির বৈশিষ্ট্য সুস্থ ফলের উদাহরণ থেকে বেশি আলাদা হলে আরও পরীক্ষা করতে বলা হয়।", "The unified model checks for disease. A low disease score can still lead to referral if the image features differ sufficiently from healthy reference examples."),
    "unified_incomplete": ("পরীক্ষা অসম্পূর্ণ। মডেল বা সুস্থ ফলের সঙ্গে তুলনার ফল পাওয়া যায়নি।", "Screening is incomplete. The classifier or healthy-reference comparison was unavailable."),
    "anomaly_uncertain": ("অনিশ্চিত — সুস্থ ফলের উদাহরণের সঙ্গে অমিল", "Uncertain — Features differ from healthy references"),
    "anomaly_guidance": ("ফলের ছবির বৈশিষ্ট্য সুস্থ ফলের শেখা বৈশিষ্ট্যগুলোর সঙ্গে মেলেনি। ফলটি আরও ভালোভাবে পরীক্ষা করুন।", "The fruit image differs from the learned healthy reference patterns. Further inspection is recommended."),
    "anomaly_score": ("সুস্থ ফল থেকে দূরত্বের স্কোর", "Anomaly score"),
    "anomaly_threshold": ("অস্বাভাবিকতার সীমা", "Anomaly threshold"),
    "anomaly_high": ("সুস্থ ফলের উদাহরণ থেকে দূরত্ব নির্ধারিত সীমার বেশি।", "Distance from healthy references exceeds the anomaly threshold."),
    "anomaly_within": ("সুস্থ ফলের উদাহরণ থেকে দূরত্ব নির্ধারিত সীমার মধ্যে।", "Distance from healthy references is within the anomaly threshold."),
    "classifier_heatmap": ("সমন্বিত মডেলের মানচিত্রটি শুধু রোগ শনাক্তকারী শ্রেণিবিন্যাসকের ফল ব্যাখ্যা করে। সুস্থ ফলের সঙ্গে দূরত্ব আলাদাভাবে গণনা করা হয়।", "The unified Grad-CAM explains the binary classifier. The healthy-reference distance is computed separately."),
    "mode_selector": ("পরীক্ষার পদ্ধতি", "Screening mode"),
    "standard_screening": ("সাধারণ পরীক্ষা (প্রস্তাবিত)", "Standard Screening (Recommended)"),
    "domain_adaptive_screening": ("ডোমেইন-অ্যাডাপ্টিভ পরীক্ষা (গবেষণামূলক)", "Domain-Adaptive Screening (Experimental)"),
    "primary": ("প্রাথমিক সিদ্ধান্ত", "Primary screening decision"),
    "healthy": ("সুস্থ", "Healthy"),
    "diseased": ("রোগের ইঙ্গিত", "Diseased"),
    "uncertain": ("অনিশ্চিত — মডেল দুটির সিদ্ধান্ত ভিন্ন", "Uncertain — Model Disagreement"),
    "incomplete_label": ("অসম্পূর্ণ", "Incomplete"),
    "lodo_title": ("অদেখা রোগের প্রাথমিক পরীক্ষা নিয়ে গবেষণা", "Unseen Disease Screening Research"),
    "lodo_run": ("গবেষণার বিশ্লেষণ চালান", "Run Research Analysis"),
    "lodo_description": (
        "পরীক্ষামূলক মডেল LODO_A-এর প্রশিক্ষণ থেকে ফলের মাছির ক্ষতি এবং LODO_B-এর প্রশিক্ষণ থেকে অ্যানথ্রাকনোজ বাদ দেওয়া হয়েছিল। এদের স্কোর শুধু গবেষণার জন্য। সব অজানা রোগ শনাক্ত করা বা রোগের ধরন চেনার নিশ্চয়তা নেই।",
        "These experimental models were trained with one condition held out: Fruit Fly for LODO_A and Anthracnose for LODO_B. Their scores are for research only. Detection or identification of every unknown disease cannot be guaranteed.",
    ),
    "field_model": ("মাঠের মডেল", "Field Model"),
    "lab_model": ("ল্যাবের মডেল", "Lab Model"),
    "type_model": ("রোগের ধরন চেনার মডেল (পরীক্ষামূলক)", "Disease Type Model (Experimental)"),
    "type_experimental": (
        "রোগের ধরন নিয়ে এই পরীক্ষামূলক পূর্বাভাসগুলো প্রাথমিক মাঠপর্যায়ের ছবিতে স্বাধীনভাবে যাচাই করা হয়নি। ফলাফল শুধু গবেষণার জন্য।",
        "These experimental subtype predictions have not been independently validated on primary field images. Scores are for research only.",
    ),
    "type_unresolved": ("রোগের সন্দেহ আছে — ধরন অনির্ধারিত", "Disease Suspected — Type Unresolved"),
    "type_skipped": (
        "এই ধাপটি চালানো হয়নি। প্রাথমিক ফল Diseased হলে রোগের ধরন পরীক্ষা করা হয়।",
        "This step runs only after a complete Diseased screen. It was skipped for this photo.",
    ),
    "type_conflict": (
        "প্রাথমিক পরীক্ষায় রোগের ইঙ্গিত পাওয়া গেছে। ধরন চেনার মডেলটি সুস্থ ফলের শ্রেণি বেছে নিয়েছে।",
        "Primary screening flagged possible disease. The type model classified the fruit as healthy.",
    ),
    "heatmaps_toggle": ("Grad-CAM ছবিগুলো দেখুন", "Show Grad-CAM overlays"),
    "heatmaps_description": (
        "কমলা রং দেখায় ছবির কোন অংশ মডেলের সিদ্ধান্তে ভূমিকা রেখেছে। রঙের তীব্রতা প্রতিটি ছবির জন্য আলাদাভাবে নির্ধারিত। চিহ্নিত অঞ্চল রোগের ক্ষত নিশ্চিত করে না।",
        "Orange highlights regions that supported the predicted class. Each overlay has its own intensity scale. Highlighted regions do not verify lesions.",
    ),
    "heatmaps_spinner": ("Grad-CAM ছবি তৈরি হচ্ছে…", "Preparing Grad-CAM overlays…"),
    "heatmaps_empty": (
        "এই শ্রেণির জন্য ছবির কোনো অংশ আলাদা করে চিহ্নিত হয়নি।",
        "No region showed positive activation for this class.",
    ),
    "heatmaps_error": (
        "{name} মডেলের Grad-CAM ছবি তৈরি করা যায়নি।",
        "The Grad-CAM overlay for {name} could not be generated.",
    ),
    "language_label": ("ভাষা পরিবর্তন", "Change language"),
    "research_title": (
        "এআই দিয়ে পেয়ারার রোগ শনাক্তকরণে পরীক্ষাগার ও মাঠের পরিবেশের ব্যবধান কমানো",
        "Bridging the Gap Between Laboratory and Field Conditions in AI-Based Guava Disease Detection",
    ),
    "model_error": ("এই মডেলের ফল পাওয়া যায়নি।", "This model could not return a result."),
    "to_light": ("আলো মোডে যান", "Light mode"),
    "to_dark": ("ডার্ক মোডে যান", "Dark mode"),
    "theme_label": ("থিম পরিবর্তন", "Change theme"),
    "light_mode": ("আলো", "Light"),
    "dark_mode": ("অন্ধকার", "Dark"),
}

_GUIDANCE = {
    ScreeningResult.HEALTHY: (
        "ছবিতে ফলটি সুস্থ বলে মনে হয়েছে। নতুন দাগ দেখা দিলে আবার পরীক্ষা করুন।",
        "The fruit appears healthy in this photo. Check again if you notice new marks.",
    ),
    ScreeningResult.UNCERTAIN: (
        "অন্তত একটি এআই মডেল ফলটিকে রোগাক্রান্ত হিসেবে চিহ্নিত করেছে, তবে মডেল দুটির সিদ্ধান্ত মেলেনি। ফলটি সুস্থ বলে ধরে নেবেন না। আক্রান্ত অংশটি ভালো করে দেখুন, অন্য কোণ থেকে আরেকটি পরিষ্কার ছবি তুলুন এবং প্রয়োজনে কৃষি বিশেষজ্ঞের পরামর্শ নিন।",
        "At least one AI model classified the fruit as Diseased, but the models disagree. Do not assume the fruit is healthy. Inspect the affected area, capture another clear image from a different angle, and consult an agricultural expert if needed.",
    ),
    ScreeningResult.SUSPECTED_ANTHRACNOSE: (
        "ফলে অ্যানথ্রাকনোজের লক্ষণ থাকতে পারে। ফলটি স্থানীয় কৃষি কর্মকর্তাকে দেখান।",
        "The fruit may show signs of anthracnose. Show it to a local agricultural officer.",
    ),
    ScreeningResult.SUSPECTED_FRUIT_FLY: (
        "ফলের মাছির আক্রমণে ক্ষতি হয়ে থাকতে পারে। ফলটি স্থানীয় কৃষি কর্মকর্তাকে দেখান।",
        "The fruit may show fruit fly damage. Show it to a local agricultural officer.",
    ),
    ScreeningResult.TYPE_CONFLICT: (
        "রোগের ধরন অনির্ধারিত। প্রাথমিক পরীক্ষায় রোগের ইঙ্গিত মিলেছে, কিন্তু ধরন চেনার পরীক্ষায় ফলটি সুস্থ মনে হয়েছে। ফলটি কৃষি কর্মকর্তাকে দেখান।",
        "The subtype is unresolved. Primary screening flagged disease and the subtype model selected healthy. Ask an agricultural officer to examine it.",
    ),
    ScreeningResult.DISEASE_SUSPECTED: (
        "প্রাথমিক পরীক্ষায় রোগের ইঙ্গিত মিলেছে। রোগের ধরন জানতে ফলটি কৃষি কর্মকর্তাকে দেখান।",
        "Primary screening flagged possible disease. Ask an agricultural officer to examine the fruit and identify the cause.",
    ),
}


def tr(lang: str, key: str, **fields: object) -> str:
    """Return a localized interface string, including any runtime values."""
    return _TEXT[key][1 if lang == "en" else 0].format(**fields)


def result_copy(lang: str, result: ScreeningResult, *, unified: bool = False) -> tuple[str, str]:
    """Present the existing screening outcome and its next step in the selected language."""
    if unified and result is ScreeningResult.UNCERTAIN:
        return tr(lang, "inspection_required"), tr(lang, "anomaly_guidance")
    if result is ScreeningResult.DISEASE_SUSPECTED:
        return tr(lang, "type_unresolved"), _GUIDANCE[result][1 if lang == "en" else 0]
    heading = tr(lang, "inspection_required") if result is ScreeningResult.UNCERTAIN else result.heading
    if lang == "en":
        return heading.partition(" / ")[0], _GUIDANCE[result][1]
    return heading, _GUIDANCE[result][0]
