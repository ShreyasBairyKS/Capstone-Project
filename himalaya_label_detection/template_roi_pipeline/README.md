# Template-Matching ROI Pipeline

Source-only Himalaya label inspection: localisation, grayscale EfficientAD inference, calibration and model-free tests.
Run the commands below from the submission root.

## Workflow

```text
raw scan (width 1504, height 8000) -> grayscale -> four full-ROI template matches
-> rotate each crop 90 degrees clockwise -> EfficientAD ONNX anomaly maps
-> per-ROI limits -> label PASS/FAIL
```

`roi_template_matcher.py` uses coarse-to-fine matching and selects one complete occurrence per ROI.
The default minimum match score is 0.45; overlapping matches are re-searched.
`inspector.py` handles preprocessing and verdicts; `scripts/run_template_inference.py` provides inference, evaluation and calibration.

## Included References

The user explicitly permits these four essential runtime reference crops.
They are scan-derived grayscale PNG crops from `NSC GOOD IMAGES/1.bmp`, not synthetic images.
The report states industrial scans are not redistributed; these crops are a narrow runtime-asset exception.
Raw scans, datasets, individual samples and annotations are excluded.

| File under `config/roi_templates/` | Width x height | Bytes |
|---|---|---:|
| `roi_1_template.png` | 645 x 1502 | 480306 |
| `roi_2_template.png` | 633 x 984 | 303566 |
| `roi_3_template.png` | 596 x 1776 | 510984 |
| `roi_4_template.png` | 634 x 687 | 202537 |

## Dependencies And Models

```powershell
python -m pip install -r himalaya_label_detection/template_roi_pipeline/requirements.txt
```

This installs inference/test dependencies only. Training/export dependencies are in the shared requirements.
Export needs `onnx` and the training environment. No model binaries are supplied.
Obtain matching grayscale models separately and pass their parent directory with `--models-root`:

```text
<models-root>/ROI_1/weights/model.onnx
<models-root>/ROI_2/weights/model.onnx
<models-root>/ROI_3/weights/model.onnx
<models-root>/new_roi4/weights/model.onnx
```

The default `config/roi_onnx_thresholds.json` uses `input_mode=gray`, `score_stat=mean`,
`models_root=models/gray_scale_rois`, and `model_dirs={"ROI_4": "new_roi4"}`.
An explicit external `--models-root` overrides the root, not the per-ROI folder mapping.
Input is `image`, float32 `[1,3,256,256]`: upright grayscale, direct INTER_AREA resize,
replicated RGB channels, divided by 255, with no external mean/std normalisation.
Output is `anomaly_map`, float32 `[1,1,256,256]`; the score is its mean.

## Inference And Evaluation

```powershell
python himalaya_label_detection/template_roi_pipeline/scripts/run_template_inference.py --input-mode gray --models-root "C:/private/himalaya-models" --images "C:/private/scan.bmp"
python himalaya_label_detection/template_roi_pipeline/scripts/run_template_inference.py --input-mode gray --models-root "C:/private/himalaya-models" --good "C:/private/heldout-good" --bad "C:/private/heldout-bad"
```

Evaluation prints an image-level confusion matrix. Keep holdout scans separate from training and calibration.
Optional `--json-out`, `--csv-out` and `--save-annotated` create results; send outputs outside the source submission.

## Rebuild References

Existing templates suffice for inference. To rebuild, provide your own authorised clean raw scan.
Supply measured integer top-left coordinates in its unrotated frame for ALL four ROIs.
Replace `X1,Y1` through `X4,Y4` below with those measurements, not example/test positions.

```powershell
python himalaya_label_detection/template_roi_pipeline/scripts/build_roi_templates.py --reference "C:/private/clean.bmp" --config-dir "C:/private/rebuilt-config" --coords "ROI_1=X1,Y1" "ROI_2=X2,Y2" "ROI_3=X3,Y3" "ROI_4=X4,Y4"
```

Sizes come from `himalaya_label_detection/config/roi_coord_config.json`.
All four coordinates bypass the builder's excluded `docs/roiN_sample.png` bootstrap images.

## Training And Export

Provide external upright grayscale crops as `<rois-root>/ROI_N/good/` and `bad/`.
`himalaya_label_detection/scripts/create_grayscale_dataset.py` converts colour crops into replicated grayscale.
Its fixed paths are repository `data/rois` and `data/gray_scale_rois`, which are not supplied.

```powershell
python himalaya_label_detection/scripts/train_classifiers.py --rois "C:/private/gray-rois" --annotations "C:/private/annotations" --out "C:/private/retrained-models" --workers 0
python himalaya_label_detection/scripts/export_grayscale_roi_onnx.py --models-root "C:/private/retrained-models"
```

Training uses good images and batch size 1; annotations are optional mask inputs.
Export verifies ONNX against PyTorch. Both scripts use `ROI_1` through `ROI_4`, not `new_roi4`.
Align the profile mapping with regenerated exports and recalibrate.
These helpers can create masks, metadata, checkpoints and legacy thresholds.
The source does not independently reproduce assembly of the final combined `new_roi4` data.

## Limits And Calibration

The supplied thresholds are PROVISIONAL: fitted on 26 good and 14 bad training scans.
Historical checks reported 14/14 bad caught and 0/26 good rejected in-sample.
Split-half checks caught only 8/14 bad and rejected 1/26 good; these are not holdout guarantees.
ROI_4 showed poor separation. The recorded trainer limits rejected all 26 good scans.
The actual default `rejection_margin` is 0.005: ROI FAIL if score > threshold OR
score >= threshold - 0.005. A missing ROI also fails the label unless `--allow-missing` is used.

For calibration, use an existing external working profile retaining `ROI_4=new_roi4`:
```powershell
python himalaya_label_detection/template_roi_pipeline/scripts/run_template_inference.py --input-mode gray --models-root "C:/private/himalaya-models" --thresholds "C:/private/gray-profile.json" --good "C:/private/calibration-good" --bad "C:/private/calibration-bad" --calibrate
```
This overwrites the selected profile. The preserved fitter ignores rejection margins and can misalign missing-ROI arrays.
Legacy trainer calibration uses different normalisation; its thresholds are not interchangeable with the ONNX mean-map profile.
Full grayscale production/holdout validation remains outstanding; algorithms are unchanged.

## Model-Free Tests

```powershell
python -m pytest himalaya_label_detection/template_roi_pipeline/tests/test_template_roi_pipeline.py -q
```

Tests use synthetic scans, fake classifiers and pytest temporary files.
They require the four reference templates but no real ONNX binaries, raw scans or datasets.
