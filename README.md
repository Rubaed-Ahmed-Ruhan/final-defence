# Bridging the Gap Between Laboratory and Field Conditions in AI-Based Guava Disease Detection

**Research affiliation:** Daffodil International University (DIU) · ড্যাফোডিল ইন্টারন্যাশনাল ইউনিভার্সিটি

This bilingual Streamlit research app screens a guava fruit photograph using the Standard Screening pair.

## Run on Windows

From the repository root, create a fresh environment with 64-bit Python 3.12. The commands use the environment's interpreter directly.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Press Ctrl+C to stop the server. For PDF export, Windows uses Nirmala UI. On other systems install a Bengali and Latin font that permits subset embedding and set `GUAVACARE_REPORT_FONT` to its file path. The interface requests Hind Siliguri and Inter from Google Fonts and uses CSS fallbacks offline.

## Repository contents

The three deployment directories contain the binary and research classifiers, unified anomaly model and reference bank, and Phase J subtype package. Keep the deployment filenames and manifest-covered CSVs intact. The `Model/` directory contains the grouped subtype checkpoint and the original binary checkpoints used by the regression tests. The Streamlit configuration, `static/` illustration and `ui.css` supply the interface. Research diagnostics run from the packaged models. Historical experiment exports and training datasets are outside this application distribution.

Publish the complete checkout using Git. The grouped subtype checkpoint at `Model/best_guava_grouped_mobilenetv2.keras` exceeds the 25 MiB per-file browser upload limit.

## Screen a fruit

Upload a JPEG or PNG. The main result and PDF always use Standard Screening with Original_Field and Original_Lab. Open Advanced Research to run a separate Domain-Adaptive or Unified Anomaly screen on the same photo. Domain-Adaptive Screening uses Original_Field and D3_CORAL. The application reads the pairs from `GuavaCare_Deployment/config/deployment_config.json` and caches each model on first use.

The same RGB image is resized to 224 × 224 using TensorFlow bilinear interpolation without antialiasing and normalized with `pixels / 127.5 - 1.0`. Two full-precision scores below 0.5 yield Healthy. Two scores at or above 0.5 yield Diseased. Disagreement yields Uncertain. An unavailable or invalid required score leaves screening incomplete. Scores are uncalibrated.

Unified Anomaly Screening (Experimental) uses the combined-domain classifier. At a disease score below 0.5, a mean cosine distance above the configured threshold to the five nearest healthy reference examples triggers further inspection. The optional unified Grad-CAM explains the binary classifier. Scores and reference comparisons appear in the advanced research details. The downloadable report uses the Standard Screening result.

## Subtype reporting policy

All three modes automatically run Phase J after a Diseased screen. The main result names a suspected disease only for an accepted disease class. PDF reports retain the unresolved subtype heading. Legacy MobileNetV2 scores are available in a collapsed research section.

The deployed checkpoint reproduced 561 of 576 labels on the original held-out Kaggle split (97.40%). On the unlabeled primary field photos, it selected Fruit Fly for 73 of 78 photos that reached the subtype stage in Standard Screening. Of those 73, 62 scored at least 0.99 for Fruit Fly. With no verified field subtype labels, this concentration cannot establish field accuracy or validate a confidence cutoff. The classifier always chooses among three known classes, so the apparent confidence does not resolve whether an image shows other damage. The reporting policy leaves the type open for expert assessment.

Research Details includes individual scores and optional Grad-CAM overlays. Each overlay highlights regions influencing the chosen class. The separate Unseen Disease Screening Research button runs LODO_A (Fruit Fly excluded) and LODO_B (Anthracnose excluded). These research outputs do not enter screening or its PDF. Unknown disease detection is not guaranteed.

Switch language or theme using the header controls. Download the current completed screen in Bangla or English with optional model details. PDF rendering uses the existing Bengali-capable font configuration, including the optional `GUAVACARE_REPORT_FONT` override.

## Phase J experimental disease identification

Phase J uses the exported EfficientNetB0 feature extractor and scikit-learn 1.6.1 SVM. It resizes RGB pixels to 224 × 224 with bilinear interpolation, retains the float32 0–255 input for embedded preprocessing, and L2-normalizes the 1280-dimensional feature vector. For each class it averages the five smallest cosine distances to that class's reference bank. It applies the exported threshold for the SVM winner. The export disables the optional requirement for agreement with the nearest class.

Accepted Anthracnose and Fruit Fly votes appear as suspected subtypes in the main result card. Rejections and accepted Healthy votes leave the disease type unknown. The table shows distances and thresholds. Grad-CAM continues to explain the existing neural classifiers. PDFs report the primary decision with the subtype unresolved.

The Kaggle export reports 95.60% test accuracy, 99.14% Anthracnose recall, 96.50% Fruit Fly recall, 95.63% named disease accuracy after rejection, 96.04% selective accuracy and 97.89% coverage. On 102 unlabeled primary photos it rejected 87. Independent field subtype accuracy and unknown-disease detection remain unvalidated.

## Verify the installation

Install the pinned requirements using the Windows commands above. The app checks the Phase J manifest and all 13 listed files on first experimental use.

Install the PDF reader for the regression suite, then run both test modules from the repository root.

```powershell
.venv/Scripts/python.exe -m pip install pypdfium2
.venv/Scripts/python.exe -m unittest -v test_screening test_phase_j
```
