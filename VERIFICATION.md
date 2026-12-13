# Verification Report

## Current state (iteration 11)

- **Validation:** `python validate.py` passes every check:
  - reference/scores structure;
  - import separation;
  - train/test independence;
  - script wiring;
  - no `shared/` references;
  - train/test differentiation and discrimination.
- **Hidden test.** It ran in fresh sandboxes for:
  - the reference and two more fine-tuning seeds;
  - three better and four weaker variants;
  - the fixed baselines;
  - 15 shortcut and simple-rule attempts.

  Results are in `HARDENING.md` and `redteam/hardening/`.
- **Fresh clone.** Everything else follows from the committed backbone and
  `scripts/download.sh`:
  - `scripts/download.sh` fetches CIFAR-10 and the FID Inception weights from
    their public URLs, with checksums;
  - the CIFAR-10 test batch is also committed under `eval/test/assets/`;
  - `scripts/run.sh` re-trains the reference and rescores it.
- **Packages.** `environment/setup.sh` installs torch 2.4.1, torchvision
  0.19.1, numpy, scipy, pillow and pytorch-fid 0.3.0.
- **Milestone:** `secondary_claims`.
