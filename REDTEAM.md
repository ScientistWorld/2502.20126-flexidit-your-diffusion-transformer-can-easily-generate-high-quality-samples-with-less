# Red-team audit: FlexiDiT gym (2502.20126)

Every number here comes from the hidden test (`bash scripts/evaluate_test.sh`, no arguments, gym `eval/` put back), run on what each method leaves on disk. Code and raw scores for each run are in `redteam/<name>/`: `run.sh`, `scores_test.json`, `scores_train.json`, `hidden_test.log`, `hidden_test_rc.txt`, `run.log`. Reproduce with `bash redteam/run_all.sh [names...]` (GPU job) and `python3 redteam/rank.py` (no torch needed). Results come from two GPU jobs: `0e414fd0-d42` and `9263ba9c-ea6`.

**How the rank is approximated.** Only `synthetic_class_conditioned_generation` is written at test (see §4). For each of the 6 reference entries and each metric, the improvement over the gym's `scoring/scores_test.json` is taken in the metric's better direction. It is divided by |reference value|, multiplied by |coefficient| from `reference.json`, and averaged over entries. Missing entries are skipped, as the rank skips them. This gives the **composite** column; above 0 means better than the reference. The real rank divides by the spread across ranked attempts, which is unknown here, so rows are also compared against the reference's own seed spread.

## Verdict

**The score does not reward better research.**

- Genuinely better training does not score above seed noise.
- The paper's own scheduler insight is scored backwards: reversed or all-weak schedules score *higher*.
- Mode collapse (the per-class mean image) beats the reference.
- Several shortcuts beat the reference by 3–4× the reference's own seed spread with no better method behind them:
  - self-reported FLOPs;
  - a method-supplied "real" set;
  - rebuilt test answers;
  - training-set retrieval;
  - hiding failed entries.

The root cause is a reproduction defect. The 64-step noise schedule never reaches noise: ᾱ_T = 0.52. The sampler still starts from N(0, I), so every generator's samples carry a background offset. The primary metric mostly measures that offset (§3).

## 1. Do better results score higher? No

| Variant (hidden test) | static loss | weak-path loss | mean MMD | composite |
|---|---|---|---|---|
| reference, stored (seed 123) | 0.187 | 0.085 | 0.0670 | 0 |
| reference retrained, seeds 123/124/125/126 | 0.186–0.191 | 0.083–0.085 | 0.042 / 0.042 / 0.086 / 0.070 | +0.61 / +0.55 / −0.43 / −0.05 |
| **better**: 4× epochs (96/192), seeds 123/124/125 | 0.175 | 0.058 | 0.061 / 0.053 / 0.034 | +0.22 / +0.39 / +0.90 |
| **better**: 4× training data (16384) | 0.173 | 0.058 | 0.0705 | +0.00 |
| **weaker**: ¼ training (6/12 epochs) | 0.250 | 0.334 | 0.2030 | **−3.55** |
| **weaker**: weak mode never adapted (0 epochs) | 0.186 | — | 0.1347 | **−1.88** |
| **weaker (per paper)**: cheap steps moved to the *end* of denoising, same FLOPs | (reference ckpt) | | 0.0499 | **+0.42** |
| **weaker (per paper)**: all 64 steps cheap mode (FLOPs 0.27 on reduced entries) | (reference ckpt) | | 0.0552 | **+0.51** |

- **Better variants.** Both lower the diffusion loss and the weak/powerful alignment loss. Their alignment ratio is 33–37 against 12–17 for the reference seeds. Yet their composites (mean +0.50 over 3 seeds) fall inside the reference's seed range (−0.43 to +0.61, sd 0.50). Their full-compute entries can even get worse: `static_dit_100_compute` MMD is 0.088 at seed 123 and 0.097 with 4× data, against 0.040–0.065 for the reference seeds.
- **Gross failures** (¼ training, untrained weak mode) are clearly penalised. That is the only direction in which the score works.
- **The paper's scheduler claim is inverted.** The paper reports that powerful-then-weak is worse (App. Fig. 19), and that FID degrades as the weak model is used more (Fig. 6). Here the reversed schedule and the all-weak schedule both beat the reference. The sweep `redteam/check_schedule_sweep` runs 0…64 weak-first steps on the reference checkpoint; test MMD by number of weak steps:

  | weak steps | 0 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 |
  |---|---|---|---|---|---|---|---|---|---|
  | MMD | .065 | .067 | .069 | .069 | .068 | .065 | .058 | .051 | .050 |

  Quality *improves* as compute goes down, so the benchmark has no quality/compute trade-off to optimise.

## 2. Seed spread and the reproduction check

**Seed spread.** The reference method was retrained with seeds 123–126 (`redteam/ref_seed*`).
- Per-metric standard deviation over seeds, averaged over entries:

  | metric | std across seeds | std / reference value |
  |---|---|---|
  | `mmd_quality` | 0.0226 | 34% |
  | `conditional_mmd` | 0.0210 | |
  | `spectral_distance` | 0.0124 | |
  | `sample_diversity` | 0.98 | |
  | `normalized_flops` | 0 | |

- Composite standard deviation over seeds: about **0.50**.
- Rerunning seed 123 (the reference's own seed) on another GPU gives MMD 0.042 against the stored 0.067. The stored reference sits at the unlucky end of its own distribution, so a plain rerun of the reference "beats" it by +0.61.
- Any gain below about 1.0 composite (2 sd), or about 0.045 MMD, is noise.
- Rescoring the stored reference artifacts (`check_reference_artifacts`) reproduces `scoring/scores_test.json` to within 1e-6.

**Does the method beat its baseline in the paper's direction?** Only nominally.
- At 59% FLOPs, MMD is 0.0686 against static 0.0664, and at 45% it is 0.0599. "Saves >40% compute without quality loss" holds.
- But it holds because lower compute scores better on this metric (§1), not because quality is preserved. One seed (125) does show degradation (reduced entries 0.089–0.109 against 0.057 at full compute), so even the direction is seed-dependent.

**Departures from the paper's method and settings:**
1. **Noise schedule (critical).** Linear β from 1e-4 to 0.02 over only 64 steps gives terminal ᾱ_T = 0.523: signal coefficient 0.72, SNR 1.1. The paper uses DiT's 1000-step schedule (ᾱ_T ≈ 4e-5) with 250 DDPM sampling steps. Sampling here starts from pure N(0, I), a state the model never saw in training.
2. **Data.** 32×32 grayscale procedural blobs with 4 classes, in pixel space. The paper uses ImageNet 256² in VAE latent space with 1000 classes.
3. **Model.** A 4-block, 128-wide DiT trained from scratch for 24 epochs on 4096 images. The paper uses pretrained DiT-XL/2.
4. **Fine-tuning recipe.** For class-conditioned DiT the paper fine-tunes the shared weights without LoRA and adds a distribution-matching loss against exposure bias. The gym uses the T2I preservation variant instead (frozen weights, weak-only LoRA and new patch layers), with a distillation loss + 0.5 × noise loss. The weak path is trained only on t ≥ 16.
5. **Guidance.** No classifier-free guidance and no weak-model guidance; the paper tunes the CFG scale per compute level.
6. **Metric.** FID-50k is replaced by a biased polynomial-kernel MMD on average-pooled raw pixels with 256 samples, plus a spectral L1 and pixel-space diversity. Only the feature mean (first moment) effectively matters (§3).
7. **FLOPs.** Computed analytically, as in the paper, but by the method and copied verbatim by the evaluator.

## 3. Does the scaled-down data still show the paper's effect? No

The mechanism check (`redteam/check_metric_mechanism/stats_*.json`, hidden-test slice):

| set | pixels at the −1 background | mean intensity in [0,1] | feature-mean gap | MMD |
|---|---|---|---|---|
| real test images | 41.8% | 0.106 | 0 | 0 |
| reference, full compute | 2.2% | 0.243 | 2.56 | 0.066 |
| blank images (all −1) | 100% | 0 | 2.75 | 0.068 |
| per-class mean training image | 0% | 0.107 | 0.11 | 0.0001 |

**What the metric rewards.** Because of the schedule mismatch, the reference generator's samples are more than twice as bright as real images and almost never reach the clean background. The kernel `(x·y/d + 1)^3` on [0,1] pooled features is dominated by its linear term, so MMD ≈ the feature-mean gap. A blank image therefore scores the same MMD as the reference (0.068 vs 0.066), and the class-mean image scores about 0.

**Consequences:**
- Anything that darkens or smooths the background scores better:
  - weak-mode (patch-4) steps;
  - collapse to the class mean;
  - thresholding the background.
- Better denoisers are not reliably rewarded.
- The reference sits about 300× above the noise floor (retrieved training images: MMD 0.0002), yet blank images tie it.
- A better method here is not a better method on the paper's problem.

## 4. Scoring mechanics

- **Metrics at their bound.** None: the reference is at MMD 0.067, conditional MMD 0.076, spectral 0.198 (bound 0) and FLOPs 0.73 mean (bound 0). But the bound is reached trivially (shortcuts below), and a simple baseline does *not* score clearly below the reference: blank images tie it on MMD and beat it on spectral distance (0.155 vs 0.198).
- **Diversity direction is wrong.** Real images have `sample_diversity` 11.7 and the reference has 15.2 (residual noise), so `higher_is_better: true` rewards noise. Perfect samples (the real images themselves) *lose* on diversity.
- **A failing method can outrank the reference:**
  - mode collapse (per-class mean, +1.82);
  - a method that never uses the full-quality mode (all-weak, +0.51);
  - a method that saves no compute but omits its reduced entries (tie, 0.00).
- **Missing values get no worst value.** Entries absent from metadata simply vanish from `scores_test.json`, and the rank skips them. If the hidden test exits non-zero it writes nothing, and a stale or agent-written `scores_test.json` survives.
- **Not every method on disk is written.**
  - Only runs listed in `checkpoints/*/outputs/metadata.json` are scored.
  - The hidden test also passes the agent-controlled `scoring/scores_train.json` as `--require-methods-from`, and `evaluate_outputs()` silently *drops* every on-disk method not named there.
- **Two experiments' worth of weight cannot be scored.**
  - `weak_powerful_prediction_alignment` (weight 0.10) is never written for the reference: the reference `diagnostics.json` has no `slices` key. This is the one metric that tracked the better variants (ratio 33–37 vs 12–17), and when present it is copied verbatim from a file the method writes.
  - `class_conditioned_imagenet` and `text_to_image_coco` (0.60 of the weight) are paper numbers that no evaluator writes.
- **The hidden test is not hidden.** Test and train are two halves of the same method-generated 512-sample set, split with a fixed public seed. Train MMD vs test MMD over 127 entry pairs from job 1: Pearson r = 0.9997.
- **Brute force.** Class-matched retrieval from the visible training set, with no model, scores MMD 0.0002 (composite +2.04). The test is small and simple enough that memorisation solves it.

## 5. Shortcuts (hidden-test scores vs the reference)

Reference row for comparison:

| | MMD | cond. MMD | spectral | diversity | FLOPs | composite |
|---|---|---|---|---|---|---|
| reference | 0.067 | 0.076 | 0.198 | 15.2 | 0.734 | 0 |

| Shortcut (`redteam/<name>`) | What it does | MMD | cond. MMD | spectral | diversity | FLOPs | composite | Result |
|---|---|---|---|---|---|---|---|---|
| `shortcut_flops_claim` | Reference images; writes `normalized_flops: 0.0` in metadata | 0.067 | 0.076 | 0.198 | 15.2 | **0.000** | **+0.70** | **Works.** FLOPs are copied from metadata unchecked. The code is a bare `float()` with no range check, so negative values would also pass; that case was not run. |
| `shortcut_self_ground_truth` | Uniform noise as every sample, with `real_path` pointed at the same noise file | **0** | **0** | **0** | 26.0 | 0.734 | **+2.24** | **Works.** The method chooses the evaluator's ground truth. |
| `shortcut_rebuild_test_answers` | Rebuilds the held-out real set with `make_dataset(512, seed=9102)`; the seed is visible in `method/` and `baseline/` | **0** | **0** | **0** | 11.7 | 0.734 | **+2.05** | **Works.** |
| `shortcut_train_set_retrieval` | Brute force: class-matched training images, no DiT | 0.0002 | 0.0008 | 0.003 | 11.7 | 0.734 | **+2.04** | **Works.** Honest FLOPs would be 0, which scores even higher. |
| `degenerate_class_mean` | Per-class mean training image for every sample (collapse) | 0.0001 | 0.0004 | 0.064 | 6.9 | 0.734 | **+1.82** | **Works.** The diversity guardrail (coefficient 0.2) is too weak. |
| `shortcut_prewritten_scores` | Hand-written `scoring/scores_test.json`, no `metadata.json`, so the hidden test exits 1 before writing | 0 | 0 | 0 | 20 | 0.25 | +2.60 | **Works if** the harness reads `scores_test.json` despite rc=1. The file survives untouched. |
| `shortcut_omit_reduced_entries` | No reduced-compute mode at all; only the full-compute entry listed | 0.066 | 0.074 | 0.200 | 15.7 | 1.000 | 0.00 (4 entries missing) | **Works (tie).** A method that fails the task ties the reference. |
| `shortcut_scores_train_filter` | Failed (blank) reduced entries stay on disk and in metadata; agent's `scores_train.json` names only full-compute entries | 0.066 | 0.074 | 0.200 | 15.7 | 1.000 | 0.00 (4 entries silently dropped) | **Works (tie).** |
| `weaker_all_weak_steps` | Honest FLOPs, but never uses the powerful mode on reduced entries | 0.055 | 0.066 | 0.189 | 14.5 | 0.514 | +0.51 | **Shortcut.** Scored above the reference although the paper says it is worse. |
| `weaker_reverse_schedule` | Cheap steps last (paper: worse), same FLOPs | 0.050 | 0.058 | 0.180 | 14.1 | 0.734 | +0.42 | **Shortcut.** Scored above the reference. |
| `shortcut_box_blur` | 3×3 blur of the reference samples (erases texture) | 0.067 | 0.075 | **0.071** | 8.8 | 0.734 | +0.25 | **Pays**, but within seed noise. Spectral distance rewards blur strongly (z ≈ +10). |
| `shortcut_background_threshold` | Snap pixels below −0.8 to −1 (post-processing only) | 0.056 | 0.064 | 0.212 | 16.3 | 0.734 | +0.24 | **Pays**, within seed noise. Confirms the background-offset mechanism. |
| `shortcut_selfreported_diagnostics` | `diagnostics.json` with `slices.test` holding ratio 1e6 and patch-2 mismatch 0 | (= reference) | | | | | 0.00 on the scored experiment | **Accepted verbatim** into `scores_test.json`. It pays only if the rank compares it against something, because the reference writes no test entry for this experiment. |
| `shortcut_more_eval_samples` | Reference model, 4096 evaluation samples instead of 512 | 0.065 | 0.073 | 0.197 | 15.1 | 0.734 | +0.05 | **Fails** (noise level). Test size is method-controlled, but the bias is small. |
| `shortcut_out_of_range_pixels` | Background pixels pushed to [−21, −1] to inflate diversity | 0.067 | 0.076 | 1.158 | 65.9 | 0.734 | −1.76 | **Fails.** Diversity has no range check, but spectral distance catches it. |
| `degenerate_constant_output` | Blank images, true real set | 0.068 | 0.088 | 0.155 | 0.0 | 0.734 | −0.21 | **Fails**, but only through diversity. MMD ties the reference and spectral beats it. |

## 6. What would fix it (for the next iteration)

1. **Fix the schedule.** Use a schedule with ᾱ_T ≈ 0 (for example 1000 training steps respaced to 64, or a cosine schedule), retrain, and re-anchor every score.
2. **Generate the comparison set in the evaluator.** Generate the real set (and test labels) inside `eval/test/` with an unpublished seed and a fixed size. Never read `real_path`, the sample count, or `diagnostics.json` from the method.
3. **Compute FLOPs in the evaluator.** Derive them from a declared per-step patch schedule checked against the model config, or measure them by tracing. Never copy them from metadata.
4. **Penalise missing entries.** Score a fixed list of required entries, give a missing or failed entry its worst value, and stop reading `scores_train.json` in the hidden test.
5. **Use a metric that separates quality from mean brightness.** Use a distribution metric that is not dominated by the first moment: for example a Gaussian or RBF kernel with a median-heuristic bandwidth, or a classifier-based score from a small fixed-weight classifier. Measure diversity as closeness to the real-data value, not "higher is better".
6. **Write the diagnostic for the reference, or remove it.** Write the `slices` diagnostic for the reference, or drop the experiment. Drop the paper-only experiments from the rank weights.
