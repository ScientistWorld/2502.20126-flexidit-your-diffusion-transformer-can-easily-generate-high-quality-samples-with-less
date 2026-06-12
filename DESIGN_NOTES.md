# Train/Test Evaluation Design Notes

## What I checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval.train.evaluate` and writes `scoring/scores_train.json`; the test script calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked method discovery. Both scripts enumerate `checkpoints/*/outputs/metadata.json` when no metadata paths are supplied and do not hardcode a method name.
- Checked evaluator attachment to method artifacts. Both slices read generated image artifacts and metadata paths written by methods rather than regenerating samples inline.
- Checked leakage with greps for train/test cross-imports. None were found.
- Checked forbidden paper-agreement metric names in the train/test evaluators, split scripts, and `scoring/reference.json`. None were found.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts. Both passed.

## What I changed

- Added `conditional_mmd` to both `eval/train/evaluate.py` and `eval/test/evaluate.py`.
- The new metric averages the existing polynomial MMD within each class label on the same train/test sample split. This makes the split harder to game with samples that match global image statistics while ignoring class conditioning.
- The split evaluators now require generated artifacts to contain `labels` as well as `images`, and they verify that generated labels match the class-conditioning labels from the real artifact. This keeps the metric tied to the method output contract rather than this implementation's internals.
- Added `conditional_mmd` to `scoring/reference.json` under `synthetic_class_conditioned_generation`.
- Added missing `description` fields to metric definitions in `scoring/reference.json`, including the existing paper-context experiments.

## Runtime concerns for the next iteration

- I did not run the Python evaluators or compute scores in this design-only iteration.
- Existing historical `results` entries in `scoring/reference.json` do not include `conditional_mmd`; the validator permits this for non-primary metrics, but the runner should confirm downstream score comparison displays it cleanly.
- `conditional_mmd` assumes each artifact has at least two samples for at least one label in each split. The current sample count and four-class procedural data should satisfy that, but very tiny future debug artifacts may fail fast.
- The diagnostic split depends on optional `diagnostics.json` slice entries when present and falls back to unsliced diagnostics otherwise. If future method artifacts do not write diagnostics, the train/test scripts will only score the generation experiment unless required methods are loaded from an existing train score file.
