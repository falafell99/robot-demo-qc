# Milestone 1: Data audit

Legend: **[F]** fact checked here (with source or command), **[H]** hypothesis, **[U]** unknown.

## Environment constraints (affect every later choice)
- Cloud container: 4 CPU, 15 GB RAM, no GPU. **[F]** (`nproc`, `free -g`)
- Network: Google Cloud Storage and PyPI reachable; Hugging Face, Zenodo, TU Wien repository, Stanford downloads, PyTorch CDN blocked by the egress proxy. **[F]** (curl through proxy, 403 connect_rejected)
- VLM: no API key. Open-weight Gemma-4-E2B-it / E4B-it (Apache 2.0) are on the public bucket `gs://vertex-model-garden-public-us/gemma4/`. **[F]**

## Datasets checked

| Dataset | Licence | Size | Failure labels? | How labels were made | Language | Modalities | Reachable here |
|---|---|---|---|---|---|---|---|
| **DROID raw 1.0.1** (`gs://gresearch/robotics/droid_raw/1.0.1`) | CC BY 4.0 [F, DROID paper Sec. I] | RLDS 1.0.1 lists 95,658 episodes [F, dataset_info.json]; paper: 76k successes + "roughly 16k" not successful [F, paper Sec. III-B] | **Yes. Counted 15,156 episodes under `*/failure/`** [F, `gsutil ls`, all metadata files read] | Teleoperator presses success/failure at the end of collection [F, paper III-B: "The data collector also marks whether the collected sequence was a success"]. Self-reported, not reviewed. | Failures: only the operator-chosen **task category** (658 distinct strings, top-14 are dropdown categories). Crowd-written specific instructions exist for only **40 / 15,156** failures [F]. | 3 cameras (2 ext + wrist) MP4/SVO, joint pos/vel, cartesian pose, gripper pos, **measured motor torques** (force proxy), actions | Yes (GCS) |
| BC-Z (OXE `bc_z/1.0.1`) | CC BY 4.0 (OXE) [H] | 39,350 train + 3,914 val | **No in practice**: `episode_success` = 1.0 for all 309 episodes in 8 sampled shards [F]. Failures appear to be filtered out. | DAgger interventions are labelled, success is not informative | Yes | image, EEF pose, gripper | Yes |
| UCSD pick-and-place (OXE) | [U] not stated in RLDS metadata | 1,355 episodes, 3.5 GB | **Yes: 569 success / 786 failure** [F] | **1,305 by a classifier, 50 by a human** (`success_labeled_by`) [F]; 555 episodes carry the disclaimer "reward is noisy for this dataset partition" [F] | 3 instructions ("pick up the red object...", "place the pot in the sink", green object) | image, 7-D state, 4-D action | Yes |
| RT-1 / fractal (OXE) | | 87,212 eps | `aspects/success` field exists but `has_aspects`=0 on all 163 sampled eps [F] | | Yes | | Yes |
| kuka / QT-Opt, mt_opt_sd (OXE) | | 580k / 475k | `success` field present [F, features.json] | autonomous grasping, learned/scripted detectors [H] | trivial ("pick anything") [H] | | Yes, not used: no meaningful instruction |
| ArmNetBench v0.1 (arXiv 2611.03168) | [U] | 3,718 eps (3,118 rollouts) | Yes: 724 success / 106 suboptimal / 2,288 failure [F, paper] | single human operator | task names [U] | 3 cams, joints, gripper | **No (Hugging Face blocked)** |
| FailBench (arXiv 2609.03611) | [U] | 2,197 attempts, 14 sources | Yes: 1,176 fail / 1,021 success [F, paper] | inherited from sources | Yes | video only [H] | **No** |
| REASSEMBLE (arXiv 2502.05086) | [U] | | Yes (contact-rich assembly, F/T) [F, paper title/abstract] | | Yes | video, F/T, audio | **No (TU Wien blocked)** |
| LIBERO | MIT [H] | | **No**: demos are successful by construction; failures need policy rollouts in sim [H] | | Yes | | Not checked further (needs sim + GPU) |
| RoboMimic MG | | lift 1,500 / can 3,900 | No explicit flag; SAC replay buffer with rewards [F, TFDS catalog] | | No language | | Download host blocked |

## Leakage found in DROID (important)
`trajectory.h5` contains `observation/controller_info/success` and `/failure`, which are the operator's button press on the last step (failure episode: `failure` = 1 only at the final index) [F]. These fields, and anything derived from them, are excluded from all features.

## Label-quality notes
- 12 episodes sit in `failure/` folders but have `"success": true` in metadata [F]. We use the folder (and drop the 12 conflicts).
- A Hugging Face discussion on `lerobot/droid_100` reports an episode marked success where the object is dropped [F, source: huggingface.co/datasets/lerobot/droid_100/discussions/2]. So the success class is noisy too [H].
- Operators also chose which episodes to mark as failure; some may be aborted early. Episode length is therefore a likely shortcut [H], which the trivial baseline will measure.

## Decision
- **Primary: DROID raw 1.0.1.** Only accessible real dataset with >15k labelled failures, multi-view video, proprio, gripper and torque, and CC BY 4.0. Instruction = operator task category (the same granularity for successes and failures, to avoid a language shortcut).
- **Transfer: UCSD pick-and-place (OXE).** Different robot (xArm), different labs and tasks. Caveat: mostly classifier labels; we report results on the human-labelled and "not noisy" subsets separately.
- **FailBench claim check:** the paper says "no model exceeds 0.60 balanced accuracy on contact-intensive assembly tasks" (REASSEMBLE subset); the best overall macro balanced accuracy is 0.77 (Gemini 3 Flash) [F, arXiv 2609.03611].
