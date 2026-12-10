# Milestone 5: Error analysis — what the checker misses

Checker analysed: proprio+gripper+torque GBM (best method). Operating point: threshold that keeps 80% of good demos.
Evidence types: **[F]** computed by `scripts/15_error_analysis.py`; **[M]** my manual reading of 4 ext-camera frames per episode
(20 episodes: the 16 highest-scoring false accepts in the pilot and 4 lowest-scoring false rejects; labels in
`results/error_analysis/manual_review.csv`); **[H]** hypothesis.

## Taxonomy

| Code | Failure the checker misses | Evidence | Example (uuid) | Can a better automatic checker fix it? |
|---|---|---|---|---|
| A | **Wrong end state after normal-looking motion.** The arm does a clean pick-and-place, but the object ends beside the target or a second step is never done. | [M] 3/16 | `AUTOLab+cf2a60c6+2023-11-20-11h-03m-04s` (towel left next to the container) | Yes, in principle: needs an end-state check against the instruction (a VLM that works, or object detection). Our 2B VLM did not do it. |
| B | **Side effects**: an object is dropped, knocked over or rolls away while the main motion completes. | [M] 2/16 | `AUTOLab+5d05c5aa+2023-11-12-21h-40m-37s` | Partly: scene-change detection outside the target region. |
| C | **Subtle quality failures** not visible at 4 frames and 400 px (pour amount, hanging quality, small door/knob state). | [M] 6/16 | `REAL+4f8ca688+2023-06-08-12h-15m-55s` (pour) | Hard: needs higher resolution, wrist camera, or task-specific sensors. |
| D | **Occlusion**: the arm or gripper hides the final state from the external camera. | [M] 4/16 | `TRI+938130c4+2023-08-21-14h-18m-10s` | Yes: add the second external / wrist view, or judge a frame after the arm retracts. |
| E | **Under-specified task**: "Do any task, and then reset the scene"; the failure criterion is not knowable from the instruction. | [M] 1/16; [F] such tasks have FAR 0.27–0.30 | `AUTOLab+cf2a60c6+2023-12-17-17h-38m-18s` | No: this is a spec problem (the SOP), not a perception problem. |
| F | **Label noise** in the success class: robot hardly moves, still marked success. | [M] 1/4 false rejects | `WEIRD+9338a0f6+2023-12-04-20h-55m-23s` | Flagging it is correct behaviour; the label is wrong. |
| G | **Atypical but valid motion**: short presses, hesitant lid lifts, contact-heavy door opening look like aborts. | [M] 3/4 false rejects | `WEIRD+e604eeed+2023-11-28-19h-51m-17s` | Partly: per-task normalisation of motion statistics. |

## The main pattern: the checker catches aborted failures and misses "completed-looking" ones
- FAR by episode-length quintile [F]: shortest 0.017, Q2 0.173, Q3 0.325, Q4 0.385, longest 0.391. Short failures are almost
  always caught; long failures pass about 2 in 5 times.
- Using only the first 25% of each episode gives AUC 0.65; the full episode gives 0.86 [F]. The signal is mostly how the episode ends.
- Hypothesis [H]: DROID operators often stop a failed episode early, so many "failures" look like aborts. The ones that run to the
  end with a wrong or subtle outcome (A–D above) are exactly what human review is for, and they are what the checker misses.

## Where the misses concentrate [F]
- **By task:** highest FAR on Hang/unhang (0.32), multi-step "do any N tasks" (0.27–0.30), Fold/spread (0.29), Move object (0.27);
  lowest on Open/close slidable (0.17), Move object into/out of container (0.18), Press button (0.19).
- **By lab:** 0.18 (ILIAD) to 0.36 (RAD), excluding PennPAL (n = 12).
- **Contact-rich vs other:** FAR 0.22 vs 0.30. Contact-rich tasks (open/close, press, lid) have a crisper motion signature.
- **Proprio vs VLM on the 190 pilot failures:** the VLM accepts 148, proprio accepts 51, and 41 pass both, so the VLM catches
  only 10 failures that proprio misses. That is why fusion did not help.

## Instruction-following errors are invisible to the labels
Of 5,177 DROID successes with a specific operator task category and crowd-written descriptions, crowd text matched only a
*different* category in 5.6% (keyword heuristic, `scripts/16_real_offinstr_candidates.py`) [F]. Examples: category "Hang or
unhang object", crowd description "Press a button on the device"; category "Press button", crowd description "Open the trash bin".
These episodes are labelled **success**, so a checker trained on DROID's success labels learns nothing about instruction-following.
Some mismatches are category ambiguity (a rice-cooker lid counted as "hinged") rather than real deviations [M].

## Quantitative: false-accept rate of the proprio GBM at the 'keep 80% of good demos' threshold (3,000 episodes)

### by_task

| task_short                                    |   n_bad |   FAR |
|:----------------------------------------------|--------:|------:|
| Hang or unhang object                         |      74 | 0.324 |
| Do any two tasks consecutively.               |      40 | 0.3   |
| Do any task, and then reset the scene.        |      27 | 0.296 |
| Fold, spread out, or clump object             |      65 | 0.292 |
| Do any three tasks consecutively.             |      33 | 0.273 |
| Move object to a new position and orientation |     261 | 0.272 |
| Open or close hinged object                   |      69 | 0.261 |
| Use cloth to clean something                  |      33 | 0.242 |
| Move lid on or off of container               |      76 | 0.197 |
| Press button                                  |      42 | 0.19  |
| Move object into or out of container          |     267 | 0.176 |
| Open or close slidable objects                |      42 | 0.167 |

### by_lab

| lab      |   n_bad |   FAR |
|:---------|--------:|------:|
| RAD      |      59 | 0.356 |
| RPL      |      64 | 0.312 |
| AUTOLab  |     377 | 0.297 |
| TRI      |     178 | 0.281 |
| CLVR     |      36 | 0.278 |
| IRIS     |      22 | 0.273 |
| GuptaLab |      15 | 0.267 |
| WEIRD    |      56 | 0.25  |
| REAL     |     153 | 0.235 |
| RAIL     |     297 | 0.229 |
| IPRL     |     120 | 0.208 |
| ILIAD    |     111 | 0.18  |
| PennPAL  |      12 | 0     |

### by_length

| length_quintile   |   n_bad |   FAR |
|:------------------|--------:|------:|
| Q1 shortest       |     301 | 0.017 |
| Q2                |     307 | 0.173 |
| Q3                |     292 | 0.325 |
| Q4                |     301 | 0.385 |
| Q5 longest        |     299 | 0.391 |

### by_contact

| contact_rich   |   n_bad |   FAR |
|:---------------|--------:|------:|
| False          |     743 | 0.297 |
| True           |     757 | 0.218 |

### Pilot overlap (190 bad demos)

Accepted by proprio: 51; by VLM: 148; by both: 41; by neither: 32.

## Manual review (frames viewed by the author, 4 ext-camera frames per episode)

|                                                 |   n |
|:------------------------------------------------|----:|
| ('false_accept', 'A_wrong_end_state')           |   3 |
| ('false_accept', 'B_side_effect_drop_or_knock') |   2 |
| ('false_accept', 'C_subtle_not_visible')        |   6 |
| ('false_accept', 'D_occluded_or_out_of_view')   |   4 |
| ('false_accept', 'E_ambiguous_task_spec')       |   1 |
| ('false_reject', 'F_label_noise_suspected')     |   1 |
| ('false_reject', 'G_atypical_but_valid_motion') |   3 |
