# ML Hand-Gesture Classifier Report Draft

## Dataset
The collected landmark dataset is summarized in `tables/dataset_counts.csv` and Figure `figures/dataset_counts_stacked.png`. Session roles and all-class coverage are explicit. Subject and background counts are TBD because they were not recorded.

## Preprocessing
Table `tables/preprocessing_definition.csv` defines wrist translation, 0-9 scaling, Left-hand mirroring, and the 63-feature representation. Figure `figures/normalization_examples.png` illustrates raw and normalized landmarks. **Why these values:** wrist origin and the 0-9 scale pair were fixed in the shared preprocessing contract to remove translation and hand-size variation.

## Model
Table `tables/model_training_configuration.csv` describes the 63-128-64-3 MLP and its optimizer. **Why dropout 0.2:** it is the specified architecture and regularizes the small landmark model. **Why seed 42:** all comparisons use the same reproducible initialization.

## Training
Figures `figures/final_configuration_history.png` and `figures/session1_heldout_history.png` were regenerated with logging because no epoch history was saved. The final-configuration diagnostic uses the viewed test only as an evaluation curve, never for checkpoint selection. Table `tables/class_weights.csv` and Figure `figures/class_weights.png` show imbalance correction. **Why 22 epochs:** the single held-out fold selected epoch 22 in `results/cv_metrics.json`.

## Optimization (before/after)
Table `tables/optimization_stages.csv` and Figure `figures/optimization_stages.png` show accuracy improving from 85.37% to 93.55%; macro F1 improved from 0.852 to 0.935. V1 scalar values and its confusion matrix are sourced from `results/v1_earlier_run_metrics.json`, transcribed from the earlier run log. V1 per-class report and prediction-derived curves remain TBD because its checkpoint and predictions are unavailable. Table `tables/augmentation_single_fold.csv` shows augmentation improved the single fold from 88.02%/0.886 to 89.30%/0.896. **Why augmentation:** it improved both fold accuracy and macro F1 without consulting test sessions.

The later group-level label-audit experiment is reported in `tables/audited_retrain_before_after.csv` and was rejected. Although it enabled three LOSO folds, viewed-test accuracy fell to 67.41% and none-to-gesture error rose to 77.09%. The relabel rule converted deliberate hard-negative relaxed/claw poses into gestures, producing a severe distribution mismatch.

The subsequent narrow geometry-convention experiment changed only none rows whose five extension checks were all true. This improved interpretation of the Nano validation labels, but the retrained model did not outperform the accepted model on the cleaned Nano threshold metrics. The old viewed test retained the previous ontology and was not treated as a fair model-selection set for this experiment.

A second rejected experiment trained directly from provisional non-thumb rule labels after excluding borderline frames. Sessions 2 and 6 contained only 9 and 1 `none` validation examples, so their near-perfect overall accuracies concealed poor macro F1 and unstable none recall. On the untouched human-labelled Nano session, the candidate substantially reduced accuracy, macro F1, and none recall. This provided direct evidence that a rule-derived label convention could not replace human intent labels.

## Evaluation
Table `tables/final_per_class_metrics.csv` and Figures `figures/final_per_class_metrics.png`, `figures/confusion_counts_v2_rule.png`, `figures/precision_recall_curves.png`, and `figures/reliability_diagram.png` characterize the final model. Train accuracy was 98.72% and viewed-test accuracy was 93.55%, as listed in `tables/train_test_gap.csv`.

The dedicated matrix package under `confusion_matrices/` contains count, recall-normalized, precision-normalized, per-session, per-backend, CV, gesture-only, and command-level views. `confusion_matrices/v1_v2_rule_side_by_side.png` states that v1 comes from the earlier run log. The fresh-test matrix remains pending and requires explicit `--final-eval` authorization.

## Smoothing and decision thresholds
Heatmaps `figures/smoothing_accuracy_heatmap.png`, `figures/smoothing_false_trigger_heatmap.png`, and `figures/smoothing_miss_heatmap.png` support threshold 0.80 and N=7. **Why this value:** `results/smoothing_sweep_heldout.csv` gives 2.11% false triggers and 9.54% misses, the lowest false-trigger result with misses at or below 10%. The 300 ms hold is an operational debounce; command examples are listed in `tables/command_metrics.csv` but contain only two true segments.

## Benchmarks
Table `tables/benchmark_laptop.csv` and Figures `figures/benchmark_classifier_latency.png`, `figures/benchmark_pipeline_latency.png`, and `figures/benchmark_pipeline_stages.png` compare rule-based, PyTorch, and ONNX execution on the laptop. Jetson/TensorRT values remain pending.

## Limitations
Only one complete validation fold exists; test sessions 3 and 4 have been viewed; fresh-test evaluation is pending; subject/background metadata are absent; offline landmark CSVs cannot test hand loss; and laptop timing does not predict Jetson timing. Validation false triggers (2.11%) were optimistic compared with viewed-test false triggers (6.19%).

## Future work (Jetson/TensorRT)
Verify the Nano model and JetPack/TensorRT versions, build FP32 and FP16 engines on-device, measure GPU/RAM and gesture-to-motion latency, test the CSI camera, and validate all arm safety limits. See `ml/README_ML.md`.

## Jetson deployment constraints
The target is an original Jetson Nano 4GB with Ubuntu 18.04, L4T 32.7, JetPack 4.6.x, system Python 3.6, CUDA 10.2, TensorRT 8.2, an NVIDIA PyTorch wheel around 1.10, and a community MediaPipe build. Every version is **to verify on device** and is a deployment risk, not an experimental result. Table `tables/jetson_deployment_constraints.csv` records these pending constraints. The Python syntax audit found the required runtime modules compatible with Python 3.6 syntax, but package-wheel availability remains unresolved.

## Generated figure references
- `figures/accuracy_per_session.png`
- `figures/accuracy_per_session.svg`
- `figures/benchmark_accuracy.png`
- `figures/benchmark_accuracy.svg`
- `figures/benchmark_classifier_latency.png`
- `figures/benchmark_classifier_latency.svg`
- `figures/benchmark_fps.png`
- `figures/benchmark_fps.svg`
- `figures/benchmark_pipeline_latency.png`
- `figures/benchmark_pipeline_latency.svg`
- `figures/benchmark_pipeline_stages.png`
- `figures/benchmark_pipeline_stages.svg`
- `figures/benchmark_ram.png`
- `figures/benchmark_ram.svg`
- `figures/class_weights.png`
- `figures/class_weights.svg`
- `figures/confidence_correct_wrong.png`
- `figures/confidence_correct_wrong.svg`
- `figures/confident_none_errors.png`
- `figures/confident_none_errors.svg`
- `figures/confusion_counts_v2_rule.png`
- `figures/confusion_counts_v2_rule.svg`
- `figures/confusion_normalized_v2_rule.png`
- `figures/confusion_normalized_v2_rule.svg`
- `figures/dataset_counts_stacked.png`
- `figures/dataset_counts_stacked.svg`
- `figures/final_configuration_history.png`
- `figures/final_configuration_history.svg`
- `figures/final_per_class_metrics.png`
- `figures/final_per_class_metrics.svg`
- `figures/normalization_examples.png`
- `figures/normalization_examples.svg`
- `figures/optimization_stages.png`
- `figures/optimization_stages.svg`
- `figures/pca_by_class.png`
- `figures/pca_by_class.svg`
- `figures/pca_by_session.png`
- `figures/pca_by_session.svg`
- `figures/precision_recall_curves.png`
- `figures/precision_recall_curves.svg`
- `figures/reliability_diagram.png`
- `figures/reliability_diagram.svg`
- `figures/session1_heldout_history.png`
- `figures/session1_heldout_history.svg`
- `figures/smoothing_accuracy_heatmap.png`
- `figures/smoothing_accuracy_heatmap.svg`
- `figures/smoothing_false_trigger_heatmap.png`
- `figures/smoothing_false_trigger_heatmap.svg`
- `figures/smoothing_latency.png`
- `figures/smoothing_latency.svg`
- `figures/smoothing_miss_heatmap.png`
- `figures/smoothing_miss_heatmap.svg`
- `figures/smoothing_tradeoff.png`
- `figures/smoothing_tradeoff.svg`

## Generated table references
- `tables/accuracy_per_session.csv`
- `tables/accuracy_per_session.tex`
- `tables/audited_loso_cv.csv`
- `tables/audited_loso_cv.tex`
- `tables/audited_retrain_before_after.csv`
- `tables/audited_retrain_before_after.tex`
- `tables/audited_smoothing_command_metrics.csv`
- `tables/audited_smoothing_command_metrics.tex`
- `tables/augmentation_single_fold.csv`
- `tables/augmentation_single_fold.tex`
- `tables/benchmark_environment.csv`
- `tables/benchmark_environment.tex`
- `tables/benchmark_laptop.csv`
- `tables/benchmark_laptop.tex`
- `tables/benchmark_laptop_webcam.csv`
- `tables/benchmark_laptop_webcam.tex`
- `tables/calibration_bins.csv`
- `tables/calibration_bins.tex`
- `tables/class_weights.csv`
- `tables/class_weights.tex`
- `tables/command_metrics.csv`
- `tables/command_metrics.tex`
- `tables/command_threshold_sweep.csv`
- `tables/command_threshold_sweep.tex`
- `tables/confident_none_errors.csv`
- `tables/confident_none_errors.tex`
- `tables/dataset_counts.csv`
- `tables/dataset_counts.tex`
- `tables/error_types.csv`
- `tables/error_types.tex`
- `tables/false_trigger_validation_vs_test.csv`
- `tables/false_trigger_validation_vs_test.tex`
- `tables/final_configuration_history.csv`
- `tables/final_configuration_history.tex`
- `tables/final_per_class_metrics.csv`
- `tables/final_per_class_metrics.tex`
- `tables/geometry_convention_experiment.csv`
- `tables/geometry_convention_experiment.tex`
- `tables/jetson_deployment_constraints.csv`
- `tables/jetson_deployment_constraints.tex`
- `tables/model_training_configuration.csv`
- `tables/model_training_configuration.tex`
- `tables/onnx_parity.csv`
- `tables/onnx_parity.tex`
- `tables/optimization_stages.csv`
- `tables/optimization_stages.tex`
- `tables/preprocessing_definition.csv`
- `tables/preprocessing_definition.tex`
- `tables/rule_retrained_loso_folds.csv`
- `tables/rule_retrained_loso_folds.tex`
- `tables/rule_retrained_nano_comparison.csv`
- `tables/rule_retrained_nano_comparison.tex`
- `tables/session1_heldout_history.csv`
- `tables/session1_heldout_history.tex`
- `tables/train_test_gap.csv`
- `tables/train_test_gap.tex`
- `tables/viewed_test_command_metrics.csv`
- `tables/viewed_test_command_metrics.tex`

## Dedicated confusion-matrix references
