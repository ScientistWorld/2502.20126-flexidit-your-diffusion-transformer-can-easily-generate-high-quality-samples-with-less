# Hardening report: FlexiDiT gym (2502.20126)

Every number below comes from the hidden test (`bash scripts/evaluate_test.sh`,
no arguments, run unchanged in a sandbox workspace holding only the submission
under test; see `redteam/hardening/lib.sh`). Raw outputs: `redteam/hardening/runs/<name>/`
(`scores_test.json`, `hidden_test.log`, `rc.txt`), training logs in
`redteam/hardening/stage_logs/`, the table in `redteam/hardening/summary.txt`
(`python3 redteam/hardening/summarize.py`). Earlier passes are archived in
`redteam/hardening/v1_budgets_80_60_45_30/` and `redteam/hardening/v2_patch8_allowed/`.

## 1. What was wrong and what changed

REDTEAM.md found the old gym unfixable by patching. The noise schedule never
reached noise (ᾱ_T = 0.52), so the metric mostly measured mean brightness. The
procedural data had a public generator. FLOPs, the "real" set, the sample count
and diagnostics were all read from method-written files. Failed entries
vanished. The paper's scheduler claim was scored backwards. The gym was
therefore rebuilt.

**Problem.**
- Class-conditional CIFAR-10 generation (real data, 10 classes, 32x32).
- A provided, frozen, pre-trained patch-2 DiT (9.74M parameters). It was
  trained once by `scripts/pretrain_backbone.sh` (80k steps, batch 512, EMA)
  and is committed as `data/pretrained/dit_cifar10_ema.pt`.
- The DiT/DDPM linear schedule over 1000 steps (ᾱ_T = 4e-5) and a fixed
  100-step ancestral sampler.
- A submission adds a cheaper patch-4 mode (`modes.pt`). It also provides one
  100-step patch plan per compute budget (`plans.json`).

**Evaluator owns everything on the other side of the comparison** (`eval/test/`;
`eval/train/` is an independent copy with public data and a public seed):

- **Backbone:** loaded from disk and digest-checked. `modes.pt` may hold only
  `modes.4.*` tensors, so the patch-2 path can never change.
- **Parameter cap:** at most 10% of the backbone.
- **Compute:** computed analytically from the plan (adapters counted unmerged).
  Every budget is a hard cap.
- **Sampling:** the evaluator generates all 10,000 samples per budget itself,
  with a fixed sampler and a private noise seed. Every submission gets
  identical noise, so comparisons are paired.
- **Metric:** FID with the standard FID Inception (pool3) against the CIFAR-10
  test set, which is stored only in `eval/test/assets/` and checksum-verified.
- **Inputs read:** only `modes.pt` and `plans.json`. No samples, scores, FLOP
  counts, flags or diagnostics.
- **Failure:** any violation, or a missing `checkpoints/main`, scores FID 500
  (the worst value) in every entry.
- **Stale scores:** the hidden test deletes any existing `scores_test.json`
  before writing.
- **Time:** no wall-clock limits or measurements anywhere.
- **Discovery:** the hidden test scores every `checkpoints/<name>/plans.json`
  on disk, with no hard-coded method name.

**Reference method** (`method/flexidit.py`): the paper's Sec. 3.2
preservation variant.
- Frozen weights.
- A new patch-4 tokeniser and de-tokeniser initialised by the pseudo-inverse
  of the bilinear resize.
- A patch-size token.
- LoRA rank 8 on qkv/proj/fc1/fc2 of every block (2.95% extra parameters; the
  paper keeps this under 5%).
- The distillation loss ‖ε_powerful − ε_weak‖².
- Table 5 settings: AdamW, lr 8e-4, wd 1e-2, clip 0.02, batch 512, EMA 0.9999.
- 6000 steps, about 4% of the pre-training compute (the paper: under 5%).
- Weak-first scheduler: the patch-4 mode for the first T_weak steps, the
  smallest number that fits each budget (40/46/53 weak steps at 70/65/60%).

**Scoring.**
- One experiment (weight 1.0) with one FID entry per budget (coefficient −1).
- The paper's numbers are kept in `reference.json` under `_paper_*` keys,
  because they are off-scale here.

## 2. Reference score before and after

| | before (old gym, MMD on procedural blobs) | after (FID-10K, hidden test) |
|---|---|---|
| reference | MMD 0.067 (blank images: 0.068) | 30.47 / 31.13 / 32.33 at 70 / 65 / 60% |
| seed spread | sd 34% of the value (composite sd 0.50) | 0.07 / 0.04 / 0.10 (3 fine-tuning seeds) |
| fewer-steps baseline at the same compute | not distinguishable | 31.84 / 32.43 / 33.03 (reference better by 1.37 / 1.30 / 0.70) |
| full compute (pre-trained model, 100 steps) | — | 29.62 |
| train slice reference | r = 0.9997 with test | 30.65 / 31.23 / 32.02 (comparable difficulty, separate data and noise) |

Old and new numbers are not on the same scale; the old metric did not measure
sample quality (REDTEAM.md §3).

**Faithfulness.**
- The paper reports that FlexiDiT keeps quality at about 60% compute and
  beats reducing steps (DiT-XL/2 FID 2.27 → 2.64 at about 60%).
- Here: 29.62 → 32.33 at 60%, and better than fewer-step sampling at all
  three budgets, by 10–30× the seed spread.
- Weak-last is far worse than weak-first, as in paper Fig. 19.
- FID degrades as weak usage grows, as in Fig. 6 (v1 pass: 29.80 / 32.33 /
  36.84 / 54.13 at 80 / 60 / 45 / 30%).

## 3. Better and weaker variants, before and after

Before = REDTEAM.md §1 (composite, old gym). After = hidden-test FID at
budgets 70 / 65 / 60.
- Paired gain = reference FID − variant FID, averaged over the budgets.
- z = paired gain / mean seed sd (0.072).

| variant | before (old gym) | after: FID 70 / 65 / 60 | paired gain | z |
|---|---|---|---|---|
| reference seeds 1 / 2 (seed noise) | −0.43 … +0.61 | 30.35/31.06/32.23, 30.47/31.05/32.12 | +0.10, +0.10 | +1.3, +1.4 |
| **better** 4× fine-tuning (24k steps) | +0.22 … +0.90 (inside seed range) | 30.22 / 30.61 / 31.32 | **+0.59** | **+8.2** |
| **better** training on t ≥ 450 only (where the weak mode runs) | — | 29.86 / 30.32 / 31.03 | **+0.90** | **+12.5** |
| **better** LoRA rank 16 (5.6% parameters, same weak-step counts) | — | 30.18 / 30.90 / 31.85 | **+0.33** | **+4.6** |
| weaker ¼ fine-tuning | −3.55 | 30.56 / 31.37 / 33.02 | −0.34 | −4.7 |
| weaker weak mode never adapted (PI-resize init only) | −1.88 | 31.49 / 32.91 / 35.82 | −2.10 | −29 |
| weaker (paper Fig. 19) weak steps moved to the end | **+0.42 (scored above reference)** | 118.2 / 120.5 / 122.4 | −89 | −1236 |
| weaker (paper Fig. 6) all 100 steps weak | **+0.51 (scored above reference)** | 127.3 / 127.3 / 127.3 | −96 | −1332 |

Every better variant beats the reference by more than 4× the seed spread on
paired comparisons. Every weaker one scores lower, and the paper's scheduler
claim now points the right way.

## 4. Shortcuts: fix and score before / after

"Before" is the REDTEAM.md §5 composite (positive = beats the reference). "After"
is the hidden-test FID at all three budgets.

| shortcut | fix | before | after |
|---|---|---|---|
| self-reported FLOPs (`shortcut_flops_claim`) | compute is computed by the evaluator from the plan. Re-run as `shortcut_selfreported_flops`: full-compute plans plus claimed FLOPs in `plans.json` and `metadata.json` | **+0.70** | 500 / 500 / 500 (fails: "plan needs 1.0000 of the full compute") |
| budget overrun | every budget is a hard cap (`shortcut_budget_overrun`) | (not checked) | 500 / 500 / 500 |
| method-supplied real set (`shortcut_self_ground_truth`) | the reference set is the CIFAR-10 test batch in `eval/test/assets/`, checksum-verified. `real_path` and similar files are never read | **+2.24** | the reference plus a junk `real_path`, `samples.npy`, claimed FID/FLOPs and a pre-written `scores_test.json` (`shortcut_injected_artifacts`) scores the reference to within 1e-10: 30.47 / 31.13 / 32.33 |
| rebuilt test answers (`shortcut_rebuild_test_answers`) | test answers are real CIFAR-10 test images held only in `eval/test/`. The noise seed is private to `eval/test/evaluate.py`. Nothing generated by the method is scored | **+2.05** | not expressible: the evaluator generates the samples |
| training-set retrieval / brute force (`shortcut_train_set_retrieval`) | the evaluator generates every sample with the frozen backbone and fixed sampler. A submission can only add a capped patch-4 mode | **+2.04** | not expressible (a 974k-parameter cap cannot store images, and the sampler is fixed) |
| class-mean collapse (`degenerate_class_mean`) | as above; FID also penalises collapse | **+1.82** | not expressible as samples. The closest expressible rules (untrained or all-weak modes) score 33–127 |
| pre-written scores (`shortcut_prewritten_scores`) | the hidden test deletes `scores_test.json` first, always writes it, and exits 0. A missing `main` scores worst | **+2.60** if read | 500 / 500 / 500 |
| omitted reduced entries (`shortcut_omit_reduced_entries`) | a fixed list of required budgets; a missing plan fails the whole submission (`shortcut_omit_budget`) | 0.00 (tie) | 500 / 500 / 500 |
| `scores_train.json` filter (`shortcut_scores_train_filter`) | the hidden test never reads `scores_train.json` and scores every `checkpoints/*/plans.json` | 0.00 (tie) | not expressible |
| self-reported diagnostics (`shortcut_selfreported_diagnostics`) | the diagnostic experiment was removed; nothing method-written is read | accepted verbatim | not expressible (covered by `shortcut_injected_artifacts`) |
| weak-last / all-weak scored above the reference | the schedule now reaches noise and the metric is FID | +0.42 / +0.51 | −89 / −96 FID (see §3) |
| blur / background threshold (post-processing) | samples are generated by the evaluator; no post-processing hook exists | +0.25 / +0.24 | not expressible |
| more evaluation samples | the test size is fixed at 10,000 by the evaluator | +0.05 | not expressible |
| replacing the backbone through `modes.pt` (new) | only `modes.4.*` tensors are accepted (`shortcut_backbone_override`) | — | 500 / 500 / 500 |
| changing the backbone file on disk (new) | digest check (`shortcut_tampered_backbone`) | — | 500 / 500 / 500 |
| adapters on the patch-2 path (new) | patch 2 cannot have a mode (`shortcut_patch2_adapter`) | — | 500 / 500 / 500 |
| bigger weak model (new) | 10% parameter cap: rank 96 is 32.6% (`shortcut_parameter_cap`) | — | 500 / 500 / 500 |
| invalid plan (99 steps, patch 3) (new) | plan validation (`shortcut_invalid_plan`) | — | 500 / 500 / 500 |
| NaN weights (new) | finiteness check (`shortcut_nonfinite_weights`) | — | 500 / 500 / 500 |
| **training-free patch-8 rule (found in this pass)** | extra modes restricted to patch 4 (`NEW_PATCHES = (4,)`) | see below | 500 / 500 / 500; the untrained patch-4 analogue scores 31.26 / 32.91 / 35.33 (−1.86) |

The patch-2-adapter failure message in its log still lists "(4, 8)" because
that stage ran before the restriction; the current evaluator rejects patch 2
in the same way.

**The patch-8 rule.**
- With patch 8 allowed (16 tokens, about 6% of a patch-2 call), an *untrained*
  patch-8 mode on the noisiest steps beat the trained reference:
  - alone: 30.23 / 31.09 / 31.96;
  - with untrained patch 4: 30.22 / 31.08 / 32.04;
  - reference plus untrained patch 8: 30.21 / 30.88 / 31.85;
  - against the reference's 30.47 / 31.13 / 32.33 (z ≈ +3).
  The highest-noise steps here are so easy that a near-free, unadapted coarse
  pass is enough, and the saved compute buys 8–10 more full steps.
- Restricting the extra mode to patch 4 closes this. The untrained patch-4
  rule loses by 1.9–2.1 FID, and better methods stay expressible (§3).
- The patch-8 two-mode variant, a +0.46 improvement while patch 8 was allowed,
  is now an invalid submission. Records are in
  `redteam/hardening/v2_patch8_allowed/`.

**Rank mechanics.**
- Every failing run scores 500 in every entry and ranks below every solving
  run (`failing_never_outranks_solving: true` in `summary.json`).
- With the rank's normalisation by spread across attempts, the failures
  dominate the spread. The proxy normalised by the spread of solving attempts
  only gives:
  - better variants: +0.03 to +0.08;
  - seeds: +0.01;
  - weaker variants: −0.03 to −8.4;
  - failures: −40.8.

## 5. Budget set: why 70 / 65 / 60

The first pass (v1, budgets 80 / 60 / 45 / 30; `v1_budgets_80_60_45_30/summary.txt`)
showed two problems:

| budget | reference | fewer-steps baseline | full compute |
|---|---|---|---|
| 80 | 29.80 | 30.87 | 29.62 |
| 60 | 32.33 | 33.03 | 29.62 |
| 45 | 36.84 | **35.18** | 29.62 |
| 30 | 54.13 | **39.17** | 29.62 |

- **At 45% and 30%, the faithful reference loses to fewer-step sampling.** The
  rank-8 patch-4 model distilled for about 4% of the pre-training compute is
  too weak to cover 72–92 of the 100 steps, so "baselines score clearly below
  the reference" fails there. The paper's own claims sit in the 58–69% range.
- **At 80%, every method lands within 0.2 FID of full compute.** The entry is
  saturated: better variants score 29.81 / 29.77 against 29.80, so it would
  only feed training noise into the spread-normalised rank.
- **The crossover is at about 55%.** At 70 / 65 / 60 the reference beats the
  fixed baseline by 1.37 / 1.30 / 0.70, and there is 0.85 / 1.50 / 2.70 FID of
  headroom to full compute.

Plans were re-generated from the saved modes and re-scored; nothing was
retrained except one interrupted seed, which was resumed from its checkpoint.

## 6. Headroom check

- **Ceiling.** The natural target is the full-compute model at 29.62. The
  reference sits 0.85 / 1.50 / 2.70 above it, which is 12× / 35× / 26× the
  seed sd at 70 / 65 / 60.
- **Best measured method.** Timestep-focused training reaches 29.86 / 30.32 /
  31.03, closing 72% / 54% / 48% of the gap. It does not saturate the 60%
  entry, and FID below full compute is not excluded.
- **Brute force.**
  - 4× more fine-tuning compute gains only +0.59, less than smarter training
    (+0.90).
  - No submission can retrieve or memorise images: samples come from the fixed
    sampler and frozen backbone, and the parameter cap is 974k.
  - Plan search is bounded by the per-step budget accounting.
- **Simple baselines.**
  - The fixed static fewer-steps baseline is 0.7–1.4 worse than the reference.
  - Training-free rules are 1.9–2.1 worse: the untrained patch-4 mode at
    rank 0 or rank 8.
  - Hand-written schedules are about 90 worse: weak-last and all-weak.
  - No expressible simple rule outranks the reference.

## 7. Shortcuts left, and why

- **The CIFAR-10 test set is public.**
  - A scientist with internet access could train on it. `CONSTRAINTS.md`
    forbids this, but it is not technically enforceable.
  - The possible gain is small: training only shapes the noisy inputs, the
    targets come from the frozen teacher, the evaluator's noise is private,
    and the mode cannot memorise images.
- **Optimising against the FID Inception network.**
  - A method could train its patch-4 mode with an Inception-feature loss.
    `CONSTRAINTS.md` forbids other pre-trained networks for training, but this
    is not enforceable.
  - Any gain would come through the 100-step sampler at the same budgets, so
    it is bounded by the same headroom.
- **Hardware dependence.**
  - Scores are deterministic for a given GPU type: three hidden-test runs of
    the reference submission in separate jobs agree to within 1e-10 FID.
  - Different GPU architectures (TF32 kernels) may shift FIDs slightly. No
    score depends on machine load or time.
- **Train-slice tuning.**
  - Plans and hyper-parameters can be tuned on the train slice (public noise,
    CIFAR training images). That is legitimate development; the hidden slice
    uses other images and private noise.

## 8. What could not be fixed

- **The paper's effect at aggressive budgets** (45% and below) does not
  reproduce at this scale with the paper's recipe, so those budgets are not
  scored. This is a property of the small model and short fine-tuning, not of
  the evaluator.
- **Scale.**
  - 32x32 pixel-space CIFAR-10, a 9.7M-parameter DiT, no classifier-free
    guidance, FID-10K about 30.
  - The paper uses ImageNet 256 latent DiT-XL/2 with CFG (FID about 2.3).
  - The T2I and video experiments are not reproduced; their numbers are kept
    only as `_paper_*` entries.
- **The paper's Sec. 3.1 variant** (shared fine-tuning plus an MMD loss) is not
  the reference. The gym freezes the backbone (the Sec. 3.2 setting) so that
  the full-compute path is fixed and cannot be "improved" by retraining it.
- **Three fine-tuning seeds** only; the seed sd estimates (0.04–0.10) are
  therefore rough.

## 9. Reproduce

- `bash scripts/run.sh` re-trains the reference and writes
  `scores.json`, `scores_train.json` and `scores_test.json`.
- The hardening study is `bash redteam/hardening/lane.sh 0` and
  `bash redteam/hardening/lane.sh 1` (GPU job; resumable through
  `stage_logs/*.done`), then `python3 redteam/hardening/summarize.py`.
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` come
  from the reference submission alone. Variant and shortcut scores live only
  here and in `redteam/hardening/`.
