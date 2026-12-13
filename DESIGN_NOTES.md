# Train/Test Evaluation Design Notes

- `eval/train/evaluate.py` and `eval/test/evaluate.py` are independent:
  - they share no imports;
  - each has its own verbatim copy of the model definition (`flexdit.py`);
  - each has its own backbone digest file (`backbone.sha256`).
- Both slices run the same protocol:
  1. Load the frozen backbone and check its digest.
  2. Accept only `modes.4.*` tensors, up to the 10% parameter cap.
  3. Validate the plans and compute each plan's FLOPs analytically against
     its budget.
  4. Generate 10,000 class-balanced samples per budget.
  5. Compute FID with the FID Inception network.
- The slices differ only where they must:

  | | train slice | hidden test |
  |---|---|---|
  | reference images | first 1,000 per class of the CIFAR-10 training batches | the CIFAR-10 test batch (`eval/test/assets/test_batch`, checksum-verified) |
  | noise seed | public (1234) | private, in `eval/test/evaluate.py` only |

- Discovery: both score every `checkpoints/<name>/plans.json`. The required
  slot `checkpoints/main` is scored as failed when it is missing.
- Failures: any failure gives FID 500 in every entry. Both evaluators delete
  their output file before writing it.
- Inputs: nothing else a method writes is read.
- Difficulty: the reference scores 30.65 / 31.23 / 32.02 on train and
  30.47 / 31.13 / 32.33 on test, so the slices are comparable.
