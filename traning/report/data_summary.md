# Data summary

- Dataset frames: 7386 across sessions 1, 2, 3, 4, 6, 7.
- Only session 1 contains all three classes, so validation is a single fold with no variance estimate.
- Final viewed-test accuracy: 93.55%; macro F1: 0.935.
- Validation frame-level false-trigger rate at threshold 0.80/N=7: **2.11%**.
- Viewed-test frame-level false-trigger rate: **6.19%**. Validation is optimistic relative to viewed test data.
- The re-arm bug allowed classifier `Unknown` gaps to retrigger a held gesture. Fixing re-arm reduced held session-1 commands from **10 to 3**.
- Command metrics use only two true gesture segments in each replay; these are examples, not robust rate estimates.
- Threshold 0.80/N=7 was selected because `smoothing_sweep_heldout.csv` had 2.11% false triggers while keeping gesture misses below 10% (9.54%). Its limitation is one complete validation session.
- Fresh-test results are pending and `fresh_test_session.csv` was not read.
- Subjects/hands/backgrounds: **to be filled by the researcher**; no metadata fields store these quantities.
- Offline files contain detected landmark frames only; hand-lost behavior is not measurable offline.
- Laptop benchmark values are not Jetson values.
- Jetson constraints (Nano 4GB, Ubuntu 18.04, L4T 32.7, JetPack 4.6.x, Python 3.6, CUDA 10.2, TensorRT 8.2, NVIDIA PyTorch around 1.10, and community MediaPipe) are deployment risks **to verify on device**, not results.
- Group-level geometric relabeling was tested on a copy and rejected: viewed-test accuracy fell from 93.55% to 67.41%; none-to-gesture error rose from 13.47% to 77.09%.
- A narrow convention experiment relabelled only none rows with all five extension checks true. Re-scoring the accepted model on cleaned Nano labels increased none recall from 55.43% to 66.43%. The separately retrained candidate did not improve cleaned thresholded metrics and was rejected; see `tables/geometry_convention_experiment.csv`.
- A provisional non-thumb rule labeler produced high LOSO accuracy but severe class-support imbalance. The rule-derived candidate reduced human-labelled Nano accuracy from 81.28% to 71.03% and none recall from 55.43% to 30.76%. It was rejected; see `tables/rule_retrained_loso_folds.csv` and `tables/rule_retrained_nano_comparison.csv`.
