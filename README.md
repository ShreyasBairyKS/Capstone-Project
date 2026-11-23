# VisionQAI: Source Code Submission

Source-only consolidation of the bottle-cap, bottle/fill-level, and Himalaya label-inspection work. This is not the dashboard or a packaged application. Datasets, raw sample scans, trained checkpoints, ONNX/TensorRT binaries, generated training outputs, and AI/team planning guides are deliberately excluded.

## Source provenance

| Source branch | Exact revision | Included work |
| --- | --- | --- |
| `add-yolo-training-artifacts` | `93e434ad55ab7d8f5622e819aec362afab6ecc39` | YOLO11 cap segmentation teacher/student scripts; cap inference and quality gate; geometric fill inference, fill gate, and overlays |
| `till-this-sem-working-inference` | `8c5463022c5f6ced574820067e2cae9de450fc10` | MobileNetV3 cap and fill classifiers; bottle/cap detector training; crop extraction, dataset preparation, and standalone inference |
| `himalaya-label-detection` | `4f9330e5a7c454135fa073abda7179cd8553d669` | Grayscale EfficientAD training/export/calibration; template localisation and headless label inspection |

`docs_for_paper/college_report/phase2_report/main.pdf` is the supplied project report from local revision `f7ab909e032dc276444704c7e72b529c6426d81a`. It explains the methodology, architecture, results, and limitations. App screenshots in that report are context only; no application source is included.

The `final` branch starts with an independent source-only commit, so its history does not inherit datasets or model binaries from the development branches. Original folder names are preserved for imports and path conventions; the folder named `YOLOv11seg-X model` contains scripts only.

## Contents

| Location | Purpose |
| --- | --- |
| `YOLOv11seg-X model/YOLO_TrainingScripts/01_*.py` through `07_*.py` | Dataset organisation, teacher training/evaluation, optional legacy soft labels, student feature distillation, comparison, and export |
| `training/train_cap_classifier.py` | Three-class MobileNetV3-Small cap classifier |
| `training/train_detector.py` | Two-class YOLOv8 bottle/cap detector |
| `training/train_fill_classifier.py` | Three-class MobileNetV3-Small fill classifier baseline |
| `scripts/` | Cap/fill crop extraction, dataset merging and validation; water-detector training recipe in `merge_water_datasets.py` |
| `inference/` | Standalone bottle/cap, cap-classifier, and combined cap/fill image/folder/camera inference |
| `pipeline/inference/`, `pipeline/decision/` | Current cap segmentation runtime, export, and asymmetric multi-view gate |
| `pipeline/fill_level/` | Current single-bottle meniscus inference, geometric fill ratio, decision rules, and saved-image rendering |
| `himalaya_label_detection/scripts/` | ROI preparation, grayscale conversion, EfficientAD training, ONNX export, and crop-level calibration/evaluation |
| `himalaya_label_detection/template_roi_pipeline/` | Four-region template localisation, ONNX anomaly scoring, CLI, active threshold profile, and synthetic tests |
| `configs/` | Dataset configuration templates, not datasets |

The only standalone reference images are the four grayscale `roi_N_template.png` files under the label pipeline's `config/roi_templates/`. They are runtime reference crops derived from one industrial scan, retained as the requested reference-image exception; they are not synthetic and do not constitute a redistributed training/test set. Manufacturer ownership still applies. Raw NSC scans, annotations, and sample crop collections are excluded.

## Dependencies

Use Python 3.10-3.12 (3.10 or 3.11 is preferable for the older EfficientAD environment). The preserved cap/fill environment used matching PyTorch 2.4.1 and Torchvision 0.19.1; CUDA and TensorRT must match the target machine.

```powershell
# Cap, bottle, fill training/inference and tests
python -m pip install -r pipeline/requirements.txt

# Label inference and synthetic localisation tests only
python -m pip install -r himalaya_label_detection/template_roi_pipeline/requirements.txt

# All submitted workflows, including EfficientAD training/export
python -m pip install -r requirements.txt
```

GPU users can install the matching Torch pair from the appropriate PyTorch CUDA wheel index first. TensorRT and optional OpenVINO export tooling are installed separately. Ultralytics/Torchvision and EfficientAD may download pretrained initialization assets when training; those assets are not bundled. Dependency manifests are not a complete environment lock, and the custom KD trainer uses version-sensitive Ultralytics internals.

## Cap and bottle workflows

Supply external data and weights. `configs/cap_segmentation_data.yaml` preserves the six segmentation class IDs. `configs/detection_data.yaml` describes the separate two-class bottle/cap detection dataset.

The numbered segmentation scripts retain their original machine-specific dataset/checkpoint constants. Update those constants before training or evaluation; some evaluation/export scripts support weight overrides but still hard-code the dataset path. The intended stages are `01`, `02`, `03`, `05`, `06`, `07`. Stage `04` is a legacy soft-label experiment, not an input to the current feature-distillation student.

```powershell
python scripts/cap_crop_extractor.py --images "D:/external-data/train/images" --labels "D:/external-data/train/labels" --output "D:/external-data/cap-crops" --class-map "0:defective_cap,1:good_cap,2:no_cap" --size 224
python training/train_cap_classifier.py --data-root "D:/external-data/cap-crops" --auto-split --epochs 50 --batch 64 --device 0 --export
python inference/yoloWithClassifier.py --weights "D:/external-weights/bottle-cap.pt" --cls-weights "D:/external-weights/cap-classifier.pth" --source "D:/external-images" --device cpu
```

The cap classifier output order is `good_cap`, `defective_cap`, `no_cap`. Crop extraction defaults to a different source-annotation ID order, shown explicitly above, and accepts detection boxes, not segmentation polygons. Preserve held-out splits when preparing training crops.

For the current cap engine set `VISIONQAI_CAP_MODEL_PATH` to an external student checkpoint or pass `model_path=` to `InferenceEngine`. For exports, run from the submission root:

```powershell
python -m pipeline.inference.export --weights "D:/external-weights/student-best.pt" --format onnx --imgsz 640 --batch 3
```

## Fill-level workflow

Set `VISIONQAI_FILL_MODELS_DIR` to the external model folder. The current engine expects `bottle_detector_best.pt` (or `bottle_detector_best.onnx`) and water `best.pt` (or `water_surface_best.onnx`). TensorRT engines are built/cached on the target GPU. Use `--batch 1` with the shared export CLI for bottle and meniscus models.

The preferred implementation is `pipeline/fill_level/inference/engine.py`, followed by `pipeline/fill_level/decision/gate.py`. It measures liquid height relative to a trimmed bottle box: 0 means empty, 1 means full. Default acceptable limits are 0.40-0.85, with confidence-dependent review routing. It does not measure physical fill volume. `inference/yoloWithFillLevel.py` and the MobileNetV3 fill classifier are earlier independent alternatives, not replacements for this path.

`scripts/merge_water_datasets.py` preserves the water-detector training recipe. Its original generated YAML uses parent-relative split paths; correct those to the actual output dataset root before using it. There is no dedicated bottle-only training script in these snapshots; the available detector trainer predicts bottle and cap.

## Himalaya labels

See [the label workflow README](himalaya_label_detection/template_roi_pipeline/README.md) for grayscale preprocessing, reference rebuilding, external ONNX placement, calibration, and CLI usage. The active profile routes ROI_4 to `new_roi4`; newly exported ROI_4 models must be aligned with that mapping.

```powershell
python himalaya_label_detection/template_roi_pipeline/scripts/run_template_inference.py --input-mode gray --models-root "D:/external-weights/gray_scale_rois" --images "D:/external-images/scan.bmp"
```

## Verification and limits

```powershell
# Defaults to synthetic tests; no datasets or model weights are needed.
python -m pytest -q
python pipeline/test_step2.py
python pipeline/test_fill_step1.py
python pipeline/test_fill_step2.py
```

Real inference checks in the cap/fill verification scripts require `--integration` and separately supplied weights/images. `pytest.ini` excludes those integration checks by default and avoids collecting the weights-dependent classifier CLI as a test.

Submission validation: all 59 Python files passed syntax compilation; 51 synthetic tests passed and four external-model tests were deselected. Validation reused the existing development environment (Torch 2.5.1, Torchvision 0.20.1, Ultralytics 8.3.0, NumPy 1.26.4, ONNX Runtime 1.23.2), not a fresh installation of the historical training requirements. Cap-classifier, bottle-training and label-inference CLI help commands also loaded successfully without weights.

This consolidation preserves the submitted algorithms rather than repairing historical experiments. Known source limitations remain: student KD hook/loss and projector-optimizer wiring needs validation; legacy classifier precision/recall uses binary assumptions; label calibration is provisional, not an independent held-out result, and missing ROI scores/rejection margins need care during threshold fitting. Model-free tests do not establish training correctness or reproduce reported model accuracy. The source-only package cannot perform model inference until the excluded external weights and inputs are supplied.
