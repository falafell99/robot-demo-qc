# Robot demo quality checker

Teleoperated robot demonstration datasets contain failed episodes and episodes that do something other than their
instruction. This project asks whether an automatic checker can reject such episodes while letting few bad ones through,
and which signal works best: simple motion statistics, proprioception and gripper signals, or a small open
vision-language model (VLM) that looks at video frames. It also tests whether a checker trained on one robot works on
another, and whether the VLM notices a wrong instruction.

Full write-up: [`docs/report.md`](docs/report.md) (PDF: [`docs/report.pdf`](docs/report.pdf)).

## Main results

Positive class = good (operator-marked success) episode. AUC with 95% bootstrap CI where computed.
FAR@80% = share of bad episodes accepted at the threshold that keeps 80% of good episodes.
All learned models are evaluated out-of-fold, 5 folds grouped by scene.

| Experiment | Data | Method | AUC [95% CI] | FAR@80% |
|---|---|---|---|---|
| Failure detection | DROID, 3,000 lab-matched episodes | Episode length (logistic regression) | 0.61 [0.59, 0.63] | 0.63 |
| | | Motion statistics (logistic regression) | 0.77 [0.75, 0.79] | 0.39 |
| | | Proprio + gripper + torque, gradient-boosted trees | 0.855 [0.84, 0.87] | 0.26 |
| Failure detection | DROID video pilot, 390 episodes | Proprio + gripper + torque GBM | 0.825 [0.78, 0.86] | 0.27 |
| | | VLM zero-shot (Gemma-4-E2B-it, 4 frames) | 0.504 [0.44, 0.56] | 0.78 |
| | | VLM zero-shot, 8 frames, failure-mode prompt | 0.516 [0.46, 0.58] | 0.80 |
| | | Linear probe on VLM hidden state | 0.534 [0.48, 0.59] | 0.78 |
| | | Fusion (proprio + VLM) | 0.818 [0.78, 0.86] | 0.26 |
| Transfer DROID to UCSD | UCSD pick-and-place, 1,355 episodes | Robot-agnostic proprio GBM trained on DROID only | 0.478 | n/a |
| Wrong instruction | 142 DROID successes | VLM: own vs another task's instruction (swap) | 0.71 [0.66, 0.76] | 0.51 |
| | | VLM: own vs minimally edited instruction (flip) | 0.50 [0.46, 0.54] | 0.75 |

Other findings: the proprio classifier holds up when whole operators (AUC 0.841) or whole labs (0.836) are held out;
torque features add nothing, including on contact-rich tasks; FAR rises with episode length from 0.02 for the shortest
fifth of failures to 0.39 for the longest. Sources: `results/m2_tabular_v2_3000.csv`, `results/m3_main_pilotv2.csv`,
`results/auc_bootstrap_ci.csv`, `results/m3_transfer.csv`, `results/m4_offinstr_ci.csv`, `results/m3_robustness_proprio.csv`,
`results/error_analysis/far_by_length.csv`.

What these numbers do not show:
- That a large VLM would fail. Only one 2B open model was tested, on CPU. A stronger model was not run.
- That the proprio checker works on real pipeline failures. "Failure" is what the DROID operator pressed, and operators
  often stop failed episodes early, which makes them easier to catch. Much of the signal is in the second half of the
  episode (AUC 0.72 with the first 50% only), so the checker mostly recognises how an episode ends.
- That the checker works on other robots. It was at chance on UCSD and would need new labels per robot and setup.
- Anything about instruction-following labels in the wild: the wrong-instruction test uses constructed swaps and edits.
- Precise VLM numbers: the video pilot has 390 episodes, so CIs are about plus or minus 0.06.

## How it works

```mermaid
flowchart LR
    A[DROID raw metadata<br/>public GCS bucket] --> B[Label audit<br/>audit_droid_meta.py]
    A --> C[Lab-matched sample<br/>01_sample_droid.py]
    C --> D[Download trajectory.h5 and MP4<br/>02_fetch_droid.py]
    D --> E[Proprio / gripper / torque features<br/>03b_common_features.py]
    D --> F[VLM judge on frames<br/>05_vlm_judge.py]
    E --> G[Baselines and GBM<br/>04_baselines_tabular.py]
    E --> H[Shortcut checks<br/>11_robustness.py]
    F --> I[Compare and fuse<br/>09_eval_m2_m3.py]
    G --> I
    U[UCSD pick-and-place<br/>OXE TFRecords] --> J[Extract features and frames<br/>06_extract_ucsd.py, 07_vlm_ucsd.py]
    E --> K[Transfer<br/>10_transfer.py]
    J --> K
    C --> L[Off-instruction set<br/>08_build_offinstr.py]
    L --> F
    F --> M[Off-instruction eval<br/>13_eval_offinstr.py, 18_offinstr_ci.py]
    I --> N[Error analysis, CIs, figures<br/>15, 16, 17, 14]
    H --> N
    N --> O[results/ tables and figures<br/>docs/report.md]
```

- **Label audit**: counts DROID success/failure episodes and checks label consistency (12 episodes contradict their folder and are dropped).
- **Sampling**: each failure is matched to a success from the same lab, same task category where possible, so lab identity cannot predict the label.
- **Features** (`src/qc/proprio.py`): about 40 hand-built statistics of joint positions and velocities, end-effector path, gripper and measured-minus-commanded torque, plus a smaller robot-agnostic set used for transfer. The operator's success/failure button stored in `trajectory.h5` (`observation/controller_info/*`) is the label and is never read.
- **Classifiers** (`src/qc/cv.py`): logistic regression for trivial baselines, gradient-boosted trees for proprio features, all out-of-fold with folds grouped by scene.
- **VLM judge** (`src/qc/vlm.py`): Gemma-4-E2B-it with open weights, run locally on CPU. It sees 4 or 8 external-camera frames plus the instruction; the score is P(Yes) / (P(Yes) + P(No)) for "did the robot complete the task". The last-token hidden state is also saved for a linear probe.
- **Fusion**: stacked trees over the proprio score, VLM score and VLM embedding.
- **Transfer**: models trained on DROID only, applied unchanged to UCSD pick-and-place (a different robot).
- **Off-instruction test**: each success episode is scored with its own crowd-written instruction, another episode's instruction from the same lab (swap) and a minimally edited one (flip: verb, colour, direction or spatial relation).
- **Error analysis**: false-accept rate by task, lab, length and contact type, plus a manual review of the 20 worst errors.

## Repository layout

```
README.md                       this file
LICENSE                         MIT licence for the code
requirements.txt                pinned Python dependencies
src/qc/common.py                paths, contact-rich keyword rule, metrics (AUC, FAR, FAR@80%)
src/qc/proprio.py               DROID and robot-agnostic proprio/gripper/torque features
src/qc/cv.py                    grouped out-of-fold training helpers
src/qc/frames.py                frame sampling from MP4 and image grids
src/qc/vlm.py                   Gemma-4-E2B-it judge and prompts
scripts/audit_droid_meta.py     M1: label audit of DROID metadata
scripts/peek_bcz.py             M1: checks success flags in BC-Z shards (dataset rejected)
scripts/peek_tfrec.py           M1: prints fields of an OXE TFRecord
scripts/01_sample_droid.py      lab-matched success/failure sample
scripts/02_fetch_droid.py       downloads trajectory.h5 and MP4 files from GCS
scripts/03_proprio_features.py  full DROID proprio features for a sample
scripts/03b_common_features.py  full plus robot-agnostic features for a sample
scripts/04_baselines_tabular.py trivial and proprio baselines (3,000 episodes)
scripts/05_vlm_judge.py         VLM judge on DROID episodes, resumable
scripts/06_extract_ucsd.py      UCSD metadata, features and 4 frames per episode
scripts/07_vlm_ucsd.py          VLM judge on UCSD
scripts/08_build_offinstr.py    builds the correct / swap / flip instruction set
scripts/09_eval_m2_m3.py        main comparison on the video pilot, incl. probe and fusion
scripts/10_transfer.py          DROID to UCSD transfer
scripts/11_robustness.py        shortcut checks (operator and lab hold-out, length, truncation)
scripts/12_dump_frames.py       frame strips for manual review
scripts/13_eval_offinstr.py     off-instruction evaluation
scripts/14_figures.py           figures in results/figures/
scripts/15_error_analysis.py    FAR breakdowns
scripts/16_real_offinstr_candidates.py  operator category vs crowd description mismatches
scripts/17_bootstrap_ci.py      bootstrap CIs for main AUCs
scripts/18_offinstr_ci.py       bootstrap CIs for off-instruction AUCs
scripts/run_vlm_queue.sh        runs the longer VLM jobs one after another
results/                        all result tables (CSV) and per-episode scores
results/figures/                fig1-fig4 used in the report
results/error_analysis/         FAR breakdowns, manual review codes, mismatch candidates
results/v1_lab_confounded/      superseded results from the first, lab-confounded sample
docs/01_data_audit.md           M1: datasets checked, licences, label leak, decision
docs/02_baselines.md            M2: baseline results
docs/03_main_experiment.md      M3: VLM, fusion, contact-rich split, transfer
docs/04_offinstr.md             M4: wrong-instruction test
docs/05_error_analysis.md       M5: error analysis
docs/report.md, report.pdf      final report
```

## How to reproduce

Hardware used: 4 CPU cores, 15 GB RAM, no GPU, Linux, Python 3.13. Disk: about 10 GB for model weights, about 3.5 GB for
UCSD, and a few GB for 3,000 DROID `trajectory.h5` files plus 400 MP4 sets. No API keys are needed; all data and weights
are read anonymously from public Google Cloud Storage buckets with `gsutil` (Google Cloud SDK).

```bash
git clone https://github.com/falafell99/robot-demo-qc && cd robot-demo-qc
python3 -m venv venv && . venv/bin/activate && pip install -r requirements.txt
export QC_DATA=$PWD/data           # default: ./data
export QC_MODEL=$PWD/models/gemma-4-E2B-it   # default: ./models/gemma-4-E2B-it
mkdir -p $QC_DATA/droid_meta/fail_json $QC_DATA/droid_meta/succ_json_v2
```

Steps, in order (times are wall-clock on the hardware above):

| Step | Command | Time |
|---|---|---|
| 1. List metadata | `gsutil ls "gs://gresearch/robotics/droid_raw/1.0.1/*/failure/*/*/metadata_*.json" > $QC_DATA/droid_meta/fail_meta.txt`, same for `success` | about 1 h |
| 2. Copy metadata | copy all failure JSONs into `$QC_DATA/droid_meta/fail_json/` and a random set of up to 1,500 success JSONs per lab into `$QC_DATA/droid_meta/succ_json_v2/` (e.g. `gsutil -m cp $(cat list) dir/`) | 30-60 min |
| 3. Crowd instructions | `gsutil cp gs://gresearch/robotics/droid_raw/1.0.1/aggregated-annotations-030724.json $QC_DATA/droid_meta/` | seconds |
| 4. Audit | `python scripts/audit_droid_meta.py $QC_DATA/droid_meta/fail_json` | seconds |
| 5. Sample | `python scripts/01_sample_droid.py --n_per_class 1500 --seed 1` then `head -n 401 $QC_DATA/droidv2_sample_1500.csv > $QC_DATA/droidv2_pilot400.csv` | seconds |
| 6. Download | `python scripts/02_fetch_droid.py $QC_DATA/droidv2_pilot400.csv` and `python scripts/02_fetch_droid.py $QC_DATA/droidv2_sample_1500.csv --no_video` | about 30 min |
| 7. Features | `python scripts/03b_common_features.py $QC_DATA/droidv2_sample_1500.csv $QC_DATA/feat_v2_3000.csv` | about 3 min |
| 8. Baselines | `python scripts/04_baselines_tabular.py $QC_DATA/droidv2_sample_1500.csv $QC_DATA/feat_v2_3000.csv v2_3000` | about 1 min |
| 9. Shortcut checks | `python scripts/11_robustness.py` | about 3 min |
| 10. VLM weights | `gsutil -m cp "gs://vertex-model-garden-public-us/gemma4/gemma-4-E2B-it/*" $QC_MODEL/` | about 2 min, 10 GB |
| 11. VLM on pilot | `python scripts/05_vlm_judge.py $QC_DATA/droidv2_pilot400.csv pilotv2`, then `PY=python sh scripts/run_vlm_queue.sh` for the 8-frame, UCSD and off-instruction runs (needs steps 13-14 first) | about 1.3 h for the pilot; about 5 CPU-hours for all VLM runs |
| 12. Main comparison | `python scripts/09_eval_m2_m3.py pilotv2` | seconds |
| 13. UCSD | `gsutil -m cp "gs://gresearch/robotics/ucsd_pick_and_place_dataset_converted_externally_to_rlds/0.1.0/*" $QC_DATA/ucsd/`, `python scripts/06_extract_ucsd.py`, `python scripts/07_vlm_ucsd.py ucsd300 --n 300`, `python scripts/10_transfer.py pilotv2` | about 1 h |
| 14. Off-instruction | `python scripts/08_build_offinstr.py`, `python scripts/05_vlm_judge.py $QC_DATA/offinstr_set.csv offinstr --instr_col instruction`, `python scripts/13_eval_offinstr.py`, `python scripts/18_offinstr_ci.py` | about 1.5 h |
| 15. Analysis | `python scripts/15_error_analysis.py`, `python scripts/16_real_offinstr_candidates.py`, `python scripts/17_bootstrap_ci.py`, `python scripts/14_figures.py` | a few minutes |
| 16. PDF (optional) | `pandoc docs/report.md -s -o report.html && weasyprint -u docs report.html docs/report.pdf` (needs pandoc and `pip install weasyprint`) | seconds |

Total: roughly 8-10 hours, most of it VLM scoring on CPU. Without the VLM (steps 1-9) it is about 2 hours, mostly downloads.
`scripts/18_offinstr_ci.py` runs from the committed `results/` files alone.

## Limits and known issues

- One primary dataset (DROID, Franka arms), one small VLM, CPU only. A larger VLM was not tested because there was no GPU.
- Small N for the VLM results: 390 pilot episodes, 142 off-instruction episodes, 50 human-labelled UCSD episodes.
- Labels are operator button presses. Operators often abort failed episodes early, so failures here are likely easier to detect than in a real pipeline.
- UCSD labels are mostly classifier output (1,305 of 1,355); only 50 are human labels.
- The off-instruction test uses constructed swaps and edits, not real mislabelled episodes.
- The manual error taxonomy is one reviewer reading 4 frames of each of 20 episodes.
- "Contact-rich" is a keyword rule on the task text (`CONTACT_KEYWORDS` in `src/qc/common.py`), fixed before any results.
- The success pool in step 2 was a random draw of metadata files that is not scripted, so a rerun will draw a slightly different 3,000-episode sample; expect numbers close to, not identical to, the committed ones. `droidv2_pilot400.csv` is simply the first 400 rows of the sample.
- About 10 DROID failures lack the external-camera MP4; the pilot therefore has 390 usable episodes, not 400.
- The first sample was lab-confounded (successes came from only 5 labs). It was replaced; its results are kept in `results/v1_lab_confounded/` only for reference.
- Dependency versions in `requirements.txt` were pinned when the repository was published. The analysis code was checked with them; the original runs may have used slightly different minor versions.

## Data sources and licences

- **DROID** raw release 1.0.1, `gs://gresearch/robotics/droid_raw/1.0.1`. Licence: CC BY 4.0.
  A. Khazatsky et al., "DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset", RSS 2024, arXiv:2403.12945.
  This repository contains derived numbers, episode ids and crowd-written instruction strings from DROID, with this attribution.
- **UCSD pick-and-place**, Open X-Embodiment release, `gs://gresearch/robotics/ucsd_pick_and_place_dataset_converted_externally_to_rlds/0.1.0`.
  Y. Feng, N. Hansen, Z. Xiong, C. Rajagopalan, X. Wang, "Finetuning Offline World Models in the Real World", 2023 (https://owmcorl.github.io).
  Open X-Embodiment Collaboration, "Open X-Embodiment: Robotic Learning Datasets and RT-X Models", arXiv:2310.08864.
  No licence is stated for this dataset in its metadata or catalog page, so only derived per-episode scores are committed here, not data.
- **Gemma-4-E2B-it** open weights, `gs://vertex-model-garden-public-us/gemma4/`, Apache 2.0. Weights are not included.
- **FailBench** (arXiv:2609.03611) is cited in the report for comparison only; no data from it is used.

No raw data, videos or model weights are included in this repository.

## Licence

Code: MIT, see [`LICENSE`](LICENSE). Data-derived files in `results/` follow the licences of their source datasets above.
