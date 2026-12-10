# Automatic quality checking of robot demonstrations: what works, what doesn't

*Robot demo QC project, December 2026. Every number in this report was produced by a script in this repository
(table files in `results/`). Claims are tagged **[F]** fact (with source), **[H]** hypothesis, or **[U]** unknown.*

## 1. Question

Teleoperated demonstration datasets contain failed episodes and episodes that do something other than the instruction.
Human review is the current filter. Can an automatic checker reject bad episodes at a low **false-accept rate (FAR)**,
the share of bad episodes it lets through, while keeping most good ones? And where does automatic checking break?

We compare three signal sources on the same episodes: (1) trivial statistics, (2) a vision-language model (VLM) that
looks at frames plus the instruction, and (3) a small classifier on proprioception, gripper and joint-torque signals.
We also test transfer to another robot and detection of instruction mismatch.

Constraints: 4 CPU cores, 15 GB RAM, no GPU, no paid API. All models run locally; API cost is $0 throughout.

## 2. Data (M1, `docs/01_data_audit.md`)

**Primary: DROID raw 1.0.1** (`gs://gresearch/robotics/droid_raw/1.0.1`). It is the only large, public dataset we found with
operator-recorded failures: 15,156 failure episodes and 59,740 successes in the raw bucket [F, `gsutil ls`].
Labels come from the folder the episode is saved in (`success/` or `failure/`) and from `metadata_*.json`; 12 episodes
contradict their folder [F]. Failure episodes carry only the operator's coarse task category; only 40 of 15,156 have
crowd-written instructions [F].

**Label leak.** `trajectory.h5` contains `observation/controller_info/{success,failure}`, the operator's button press on the
last step. It is the label. Our feature code never reads it [F, `src/qc/proprio.py`].

**Transfer: UCSD pick-and-place (Open X-Embodiment)**, 1,355 episodes (569 success / 786 failure), 50 steps each, 7-D state [F].
Its labels are weaker than they look: 1,305 come from a classifier and 50 from a human, and 555 episodes carry a
"reward is noisy" note [F, episode metadata]. We report the 50 human-labelled episodes separately.

**Rejected:** BC-Z (all 309 sampled episodes are success = 1), RT-1 (no failure flag), LIBERO and RoboMimic
(Hugging Face and Stanford downloads are blocked from our environment; LIBERO demos are successes only by construction [H]).

**Sample.** 3,000 DROID episodes, 1,500 failures each matched to a success **from the same lab** (same task category where
possible). The first 400 rows form the video pilot (390 with usable external-camera video).

## 3. Methods (M2)

| Method | Input | Model |
|---|---|---|
| Always accept | none | constant |
| Episode length | number of steps | logistic regression |
| Motion statistics | path length, speed, idle fraction, displacement | logistic regression |
| Proprio+gripper (+torque) | ~40 hand-built features from `trajectory.h5` | gradient-boosted trees |
| VLM zero-shot | 4 or 8 external-camera frames + instruction | Gemma-4-E2B-it (open weights), P(Yes) |
| VLM embedding probe | last-token hidden state of the VLM | logistic regression |
| Fusion | proprio score + VLM score + embedding | stacked trees |

Evaluation: 5-fold cross-validation grouped by scene, so the same scene never appears in train and test. We report AUC,
balanced accuracy and FAR at a 0.5 threshold, and **FAR@80%**: FAR at the threshold that keeps 80% of good episodes.
AUC intervals are 95% bootstrap CIs (`results/auc_bootstrap_ci.csv`).

## 4. Results

### 4.1 Failure detection on DROID (M2/M3)

**3,000 episodes, no video** (`results/m2_tabular_v2_3000.csv`) [F]:

| Method | AUC [95% CI] | Bal. acc | FAR@80% |
|---|---|---|---|
| Always accept | 0.50 | 0.50 | 1.00 |
| Episode length | 0.61 [0.59, 0.63] | 0.54 | 0.63 |
| Motion statistics | 0.77 [0.75, 0.79] | 0.70 | 0.39 |
| Proprio+gripper GBM | **0.855** | **0.78** | **0.25** |
| Proprio+gripper+torque GBM | 0.855 [0.84, 0.87] | 0.77 | 0.26 |

**390-episode video pilot** (`results/m3_main_pilotv2.csv`) [F]:

| Method | AUC [95% CI] | FAR@80% | CPU s/episode |
|---|---|---|---|
| Proprio+gripper+torque GBM | **0.825** [0.78, 0.86] | 0.27 | 0.01 |
| VLM zero-shot, 4 frames | 0.504 [0.44, 0.56] | 0.78 | 14.9 |
| VLM zero-shot, 8 frames, failure-mode prompt | 0.516 [0.46, 0.58] | 0.80 | 6.7 |
| VLM embedding probe | 0.534 [0.48, 0.59] | 0.78 | 14.9 |
| Fusion (proprio + VLM) | 0.818 [0.78, 0.86] | 0.26 | 14.9 |

The proprio classifier is the only method well above chance. The 2B VLM is at chance with every prompt and frame count we
tried, and adding it to the proprio classifier does not help (0.818 vs 0.825).

**Operating curve** (`results/figures/fig3_operating_curve.png`) [F]: keeping 50% / 80% / 95% of good demos lets through
8% / 26% / 47% of bad ones. A checker at this level can cut review load but cannot replace review.

**Contact-rich vs other** (keyword rule fixed before any results, `CONTACT_KEYWORDS` in `src/qc/common.py`) [F]:
AUC 0.860 vs 0.854 on 3,000 episodes; FAR@80% (per-subset threshold) 0.26 vs 0.23. No meaningful difference for the proprio checker. The VLM is at
chance on both (0.500 vs 0.509). **Torque adds nothing** overall (0.855 with and without) and nothing on contact-rich
tasks (0.860 with and without) [F]. Hypothesis [H]: our torque proxy (measured minus commanded joint torque) is too noisy
on Franka arms to show contact quality.

### 4.2 Is the proprio classifier learning a shortcut? (`results/m3_robustness_proprio.csv`)

| Check | AUC |
|---|---|
| Grouped by scene (main) | 0.855 |
| Grouped by operator | 0.841 |
| Leave one lab out | 0.836 |
| Mean within episode-length quintiles | 0.840 |
| Without end-state features | 0.820 |
| First 50% of each episode only | 0.724 |
| First 25% of each episode only | 0.651 |

The classifier survives operator and lab hold-out, and it is not just using episode length [F]. But much of the signal sits
in the second half of the episode (fig. 2): it recognises failures from **how the episode ends**, often an abort.

### 4.3 Transfer to UCSD pick-and-place (M3, `results/m3_transfer.csv`)

| Method | AUC, all | AUC, 50 human-labelled |
|---|---|---|
| Robot-agnostic proprio GBM trained on DROID | 0.478 | 0.465 |
| Same features, trained on UCSD (in-domain CV, reference) | 0.982 | 0.875 |
| VLM zero-shot (300 episodes) | 0.456 | 0.326 |
| VLM embedding probe trained on DROID (300 episodes) | 0.629 | 0.55 |

**Nothing transfers** [F]. The DROID-trained proprio checker is at chance on UCSD. In-domain UCSD reaches 0.98, but most UCSD
labels come from a classifier, so this probably measures how well we re-learn that classifier [H]; on the 50 human labels
it is 0.875 (n = 50, wide uncertainty). The VLM probe's 0.63 is the only above-chance transfer result, on 300 episodes.

### 4.4 Off-instruction detection (M4, `docs/04_offinstr.md`)

The VLM is tested on 142 successful pilot episodes, each paired with its own crowd instruction, another episode's instruction
from the same lab (*swap*), and a minimally edited instruction (*flip*: verb, colour, direction or spatial relation)
(`results/m4_offinstr.csv`, fig. 4) [F]:

| Test | AUC [95% CI] | FAR of wrong instruction @ 80% correct kept |
|---|---|---|
| swap (different task, same lab) | **0.71** [0.66, 0.76] | 0.51 |
| flip, all minimal edits | 0.50 [0.46, 0.54] | 0.75 |
| flip: spatial relation (in/on → next to) | 0.39 | 0.92 |

The 2B VLM notices a wholly different task but not a minimal edit; it cannot tell "open" from "close" (AUC 0.49). Its P(Yes)
is below 0.5 for every pairing, so only its ranking is usable, and thresholds must be calibrated per dataset [F].
Hypothesis [H]: it matches objects and scene to the text, not outcomes, which is also why it fails at success detection.
For real deviations, DROID offers only a heuristic: in 5.6% of 5,177 successes the crowd description matches a different
task category than the operator chose [F]. These are labelled success, so DROID labels cannot train an
instruction-following checker.

### 4.5 Error analysis (M5, `docs/05_error_analysis.md`)

At the 80%-kept threshold, FAR rises with episode length: 0.02 for the shortest fifth of failures, 0.17, 0.33, 0.39, and
0.39 for the longest [F]. Short failures (aborts) are almost always caught; long, completed-looking failures pass 2 in 5
times. A manual review of the 16 highest-scoring false accepts (4 frames each, my reading) found:

| Code | Missed failure | Count |
|---|---|---|
| A | Wrong end state after a normal-looking motion | 3 |
| B | Side effects (object dropped or knocked over) | 2 |
| C | Subtle quality (pour amount, hanging, small knob state) | 6 |
| D | Final state hidden from the external camera | 4 |
| E | Under-specified task ("do any task") | 1 |

Of 4 false rejects, 3 were valid but unusual motions and 1 looks like a mislabelled success.
FAR by task ranges from 0.17 (open/close slidable) to 0.32 (hang/unhang), and by lab from 0.18 to 0.36 [F].

## 5. What didn't work

1. **Our first sample was lab-confounded.** A non-random success pool (`shuf --random-source=<(yes 0)`) drew successes from only
   5 labs, so most failures were compared with successes from other labs, and lab identity predicted the label. We caught it
   during the robustness checks, rebuilt the sample with strict same-lab matching, and moved the old results to
   `results/v1_lab_confounded/`. Lesson: match failures and successes on lab and scene before measuring anything.
2. **A small open VLM cannot judge success.** Gemma-4-E2B scored at chance (AUC 0.50–0.53) across 4 and 8 frames, two prompts and
   a linear probe on its hidden states. We could not run a large VLM: no GPU and no API key. FailBench (arXiv 2609.03611)
   reports that no model exceeds 0.60 balanced accuracy on contact-intensive assembly tasks and the best macro score is 0.77
   (Gemini 3 Flash) [F, the paper]. So a stronger VLM would probably help on simple tasks [H]; we did not test it [U].
3. **Fusion added nothing** because the VLM catches only 10 failures that proprio misses (out of 190 pilot failures).
4. **Torque added nothing**, including on contact-rich tasks.
5. **Cross-robot transfer failed** for proprio features (AUC 0.48).
6. **UCSD's labels are mostly classifier output**, so in-domain UCSD numbers are not evidence of a good checker.
7. **Data gaps:** 9–10 DROID failures lack the external-camera MP4; DROID failures have no free-text instruction, which limits
   the off-instruction test to successes with crowd instructions.
8. **Minimal instruction edits were undetectable** (AUC 0.50), the case that matters most for mislabelled instructions.

## 6. Limitations

- One primary dataset (DROID, Franka arms), one 2B VLM, CPU only. VLM results come from 390 episodes; CIs are about ±0.06.
- "Failure" means what the DROID operator pressed. Operators stop failed episodes early, which makes failures easier to
  detect than failures that run to completion in a real pipeline [H].
- The manual taxonomy is one reviewer's reading of 20 episodes, 4 frames each.
- Contact-rich is a keyword rule, not a physical measurement.

## 7. Recommendations

1. Use a cheap proprio checker as a **first filter** (AUC 0.86 on DROID, 0.01 s/episode). Treat it as robot- and setup-specific:
   it needs per-robot training labels.
2. Keep human review for **long episodes that look complete**; that is where the checker misses (FAR 0.39).
3. Add an **end-state check** (a capable VLM or object detection, using a frame after the arm retracts, plus the wrist camera)
   aimed at codes A, B and D.
4. Instruction-following needs its own labels: DROID's success flag does not capture it. A small VLM is enough to catch a
   wholly wrong task description (AUC 0.71), not a subtly wrong one.

## Figures

![ROC, pilot](../results/figures/fig1_roc_pilot.png)
*Fig. 1. ROC on the 390-episode video pilot: proprio classifier vs VLM judge vs fusion.*

![Truncation](../results/figures/fig2_truncation.png)
*Fig. 2. Proprio AUC when features use only the first part of each episode.*

![Operating curve](../results/figures/fig3_operating_curve.png)
*Fig. 3. Share of bad episodes accepted vs share of good episodes kept (3,000 episodes).*

![Off-instruction](../results/figures/fig4_offinstr.png)
*Fig. 4. VLM P(Yes) for own, swapped and minimally edited instructions.*

## Reproduce

See `README.md`. Figures: `results/figures/`. Total compute: 4.97 CPU-hours of logged VLM scoring time (sum of per-episode times in the four `results/vlm_*.csv` files), minutes for everything else. API cost: $0.
