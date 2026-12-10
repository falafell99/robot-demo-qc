# Milestone 4: Does the checker notice when an episode doesn't follow its instruction?

Tags: **[F]** computed by the named script, **[M]** my manual reading of frames or text, **[H]** hypothesis, **[U]** unknown.

## Setup
DROID's success flag says nothing about instruction-following, and failures have no free-text instruction. So we test
instruction mismatch **synthetically** on successful pilot episodes that have a crowd-written instruction
(`scripts/08_build_offinstr.py`, set in `$QC_DATA/offinstr_set.csv`):

| Variant | What the VLM sees | n |
|---|---|---|
| correct | the episode's own crowd instruction | 142 |
| swap | the instruction of a different episode **from the same lab** (plausible scene and objects) | 142 |
| flip | a minimal edit of the own instruction: action verb (open↔close, pick up↔put down), colour, direction (left↔right), spatial relation (in/on → next to) | 134 (8 instructions had no editable word) |

Each pairing is scored with the same Gemma-4-E2B judge and 4 external-camera frames as M2
(`scripts/05_vlm_judge.py ... offinstr --instr_col instruction`). A good checker should give a lower P(Yes) to the wrong
instruction. Proprio features cannot see the instruction, so only the VLM is tested here. Evaluation:
`scripts/13_eval_offinstr.py` (AUC, paired win rate, FAR) and `scripts/18_offinstr_ci.py` (bootstrap over episodes).

## Results [F] (`results/m4_offinstr.csv`, `results/m4_offinstr_ci.csv`, fig. 4)

| Test | Episodes | AUC [95% CI] | Paired win rate | FAR of wrong instruction @ 80% correct kept |
|---|---|---|---|---|
| swap (other episode's instruction) | 142 | **0.71** [0.66, 0.76] | 0.75 | 0.51 |
| flip, all minimal edits | 134 | 0.50 [0.46, 0.54] | 0.49 | 0.75 |
| flip: colour | 30 | 0.61 | 0.70 | 0.67 |
| flip: direction | 30 | 0.56 | 0.57 | 0.60 |
| flip: action verb | 35 | 0.49 | 0.49 | 0.74 |
| flip: spatial relation | 39 | 0.39 | 0.26 | 0.92 |
| swap, contact-rich tasks | 71 | 0.71 | 0.73 | 0.55 |
| swap, other tasks | 71 | 0.71 | 0.76 | 0.48 |

*Paired win rate*: share of episodes where the correct instruction gets a higher P(Yes) than the wrong one.
Median latency: 13.3 s per pairing on CPU; API cost $0.

## Reading
- The 2B VLM notices a **wholly different task** (AUC 0.71) but not a **minimal edit** (0.50). It cannot tell "open" from "close"
  (0.49) and actively prefers "next to" over the true "in/on" (0.39) [F].
- Even for swaps, half of the wrong pairings pass at a threshold that keeps 80% of correct ones (FAR 0.51) [F].
- The model's P(Yes) is tiny for every pairing (median 8e-5 for correct instructions, none above 0.5) [F]: it answers "No"
  to almost everything, and only the ranking carries signal. A fixed threshold is useless; the threshold has to be calibrated
  per dataset.
- This matches the success-detection result (M2: AUC 0.50): the model sees *which objects and scene* the text mentions, not
  *what happened to them* [H]. Minimal edits keep the objects and change only the outcome, which is exactly the hard case.
- No contact-rich difference for swaps (0.71 vs 0.71) [F].

## Real off-instruction episodes
Synthetic pairings test whether the judge reads the instruction at all; they are not real deviations. Evidence for real ones [F, `scripts/16_real_offinstr_candidates.py`]:
- Across 5,177 DROID successes, the crowd description matches only a *different* operator category in 5.6% of episodes
  (keyword heuristic). By category this ranges from 0.3% (pour) to 13.5% (open/close hinged).
- In the 400-episode pilot only 3 candidates exist, e.g. operator category "Use cloth to clean", crowd "Open the closet door"
  (`TRI+52ca9b6a+2023-10-19-15h-02m-39s`). Two of the three are category ambiguity (a box or coffee-maker lid counted as
  "hinged" vs "lid") rather than real deviations [M, my reading]. Three episodes are too few to measure detection [U].
- So DROID labels **these episodes as success**: a checker trained on DROID labels cannot learn instruction-following, and
  real off-instruction rates in DROID are unknown beyond this heuristic [U].

## Limitations
- Crowd instructions exist only for successes, so we cannot test "failed AND off-instruction".
- Flip edits are rule-based and occasionally produce an instruction that is still true for the episode (e.g. a symmetric
  object) [H]; this would lower measured flip AUC slightly.
- One small VLM; a larger model may do much better on minimal edits [U].
