# Milestone 2: Baselines

Labels: 1 = good (operator marked success), 0 = bad (operator marked failure). Accept = score ≥ 0.5 (VLM zero-shot: threshold chosen out-of-fold). **FAR** = false-accept rate = share of bad demos passed as good. **FAR@80%good** = FAR when the threshold keeps 80% of good demos. All learned models are out-of-fold, 5 folds grouped by scene. API cost is $0 for every method (local CPU).

## A. 400-episode pilot with video (390 have the ext1 camera; 10 failures have no MP4 in the bucket)

| method                                 | subset       |   n |   bal_acc |   FAR |   AUC |   FAR@80%good |   sec/episode (CPU) |
|:---------------------------------------|:-------------|----:|----------:|------:|------:|--------------:|--------------------:|
| always accept                          | all          | 390 |     0.5   | 1     | 0.5   |         1     |                0.01 |
| always accept                          | contact-rich | 193 |     0.5   | 1     | 0.5   |         1     |                0.01 |
| always accept                          | other        | 197 |     0.5   | 1     | 0.5   |         1     |                0.01 |
| episode length (logreg)                | all          | 390 |     0.506 | 0.863 | 0.562 |         0.721 |                0.01 |
| episode length (logreg)                | contact-rich | 193 |     0.473 | 0.914 | 0.541 |         0.828 |                0.01 |
| episode length (logreg)                | other        | 197 |     0.538 | 0.814 | 0.585 |         0.619 |                0.01 |
| motion stats (logreg)                  | all          | 390 |     0.673 | 0.363 | 0.766 |         0.426 |                0.01 |
| motion stats (logreg)                  | contact-rich | 193 |     0.645 | 0.28  | 0.764 |         0.376 |                0.01 |
| motion stats (logreg)                  | other        | 197 |     0.703 | 0.443 | 0.78  |         0.423 |                0.01 |
| proprio+gripper (GBM)                  | all          | 390 |     0.776 | 0.253 | 0.815 |         0.242 |                0.01 |
| proprio+gripper (GBM)                  | contact-rich | 193 |     0.742 | 0.226 | 0.792 |         0.355 |                0.01 |
| proprio+gripper (GBM)                  | other        | 197 |     0.811 | 0.278 | 0.834 |         0.258 |                0.01 |
| proprio+gripper+torque (GBM)           | all          | 390 |     0.766 | 0.268 | 0.825 |         0.268 |                0.01 |
| proprio+gripper+torque (GBM)           | contact-rich | 193 |     0.752 | 0.237 | 0.817 |         0.29  |                0.01 |
| proprio+gripper+torque (GBM)           | other        | 197 |     0.781 | 0.299 | 0.833 |         0.268 |                0.01 |
| VLM zero-shot (Gemma-4-E2B, 4 frames)  | all          | 390 |     0.486 | 0.553 | 0.504 |         0.779 |               14.9  |
| VLM zero-shot (Gemma-4-E2B, 4 frames)  | contact-rich | 193 |     0.482 | 0.505 | 0.5   |         0.796 |               14.9  |
| VLM zero-shot (Gemma-4-E2B, 4 frames)  | other        | 197 |     0.491 | 0.598 | 0.509 |         0.753 |               14.9  |
| VLM embedding probe (logreg)           | all          | 390 |     0.512 | 0.516 | 0.534 |         0.784 |               14.9  |
| VLM embedding probe (logreg)           | contact-rich | 193 |     0.514 | 0.462 | 0.524 |         0.774 |               14.9  |
| VLM embedding probe (logreg)           | other        | 197 |     0.511 | 0.567 | 0.545 |         0.763 |               14.9  |
| Fusion: proprio+torque+VLM (GBM stack) | all          | 390 |     0.763 | 0.279 | 0.818 |         0.263 |               14.9  |
| Fusion: proprio+torque+VLM (GBM stack) | contact-rich | 193 |     0.757 | 0.237 | 0.81  |         0.323 |               14.9  |
| Fusion: proprio+torque+VLM (GBM stack) | other        | 197 |     0.77  | 0.32  | 0.826 |         0.268 |               14.9  |

## B. Proprio baselines scaled to 3,000 episodes (1,500 failures / 1,500 successes, same-lab matched, 13 labs; 2 successes lack trajectory.h5)

| method                       | subset       |    n |   bal_acc |   FAR |   AUC |   FAR@80%good |
|:-----------------------------|:-------------|-----:|----------:|------:|------:|--------------:|
| always_accept                | all          | 2998 |     0.5   | 1     | 0.5   |         1     |
| always_accept                | contact_rich | 1526 |     0.5   | 1     | 0.5   |         1     |
| always_accept                | other        | 1472 |     0.5   | 1     | 0.5   |         1     |
| length (logreg)              | all          | 2998 |     0.539 | 0.284 | 0.606 |         0.625 |
| length (logreg)              | contact_rich | 1526 |     0.537 | 0.248 | 0.594 |         0.654 |
| length (logreg)              | other        | 1472 |     0.541 | 0.32  | 0.618 |         0.575 |
| motion stats (logreg)        | all          | 2998 |     0.703 | 0.347 | 0.77  |         0.394 |
| motion stats (logreg)        | contact_rich | 1526 |     0.709 | 0.264 | 0.786 |         0.35  |
| motion stats (logreg)        | other        | 1472 |     0.698 | 0.432 | 0.765 |         0.413 |
| proprio+gripper (GBM)        | all          | 2998 |     0.777 | 0.244 | 0.855 |         0.245 |
| proprio+gripper (GBM)        | contact_rich | 1526 |     0.771 | 0.198 | 0.86  |         0.259 |
| proprio+gripper (GBM)        | other        | 1472 |     0.783 | 0.291 | 0.856 |         0.219 |
| proprio+gripper+torque (GBM) | all          | 2998 |     0.77  | 0.253 | 0.855 |         0.257 |
| proprio+gripper+torque (GBM) | contact_rich | 1526 |     0.764 | 0.211 | 0.86  |         0.264 |
| proprio+gripper+torque (GBM) | other        | 1472 |     0.777 | 0.295 | 0.854 |         0.23  |

## C. Shortcut checks for the proprio+gripper+torque GBM (3,000 episodes)

| check                                                                                                                                |    n |   bal_acc |   AUC |
|:-------------------------------------------------------------------------------------------------------------------------------------|-----:|----------:|------:|
| A. grouped by scene (main)                                                                                                           | 2998 |     0.77  | 0.855 |
| B. grouped by operator (user_id)                                                                                                     | 2998 |     0.769 | 0.841 |
| C. leave-one-lab-out                                                                                                                 | 2998 |     0.765 | 0.836 |
| D. mean AUC within length quintiles                                                                                                  |  nan |   nan     | 0.84  |
| E. features from first 50% of each episode only                                                                                      | 2998 |     0.657 | 0.724 |
| E. features from first 25% of each episode only                                                                                      | 2998 |     0.606 | 0.651 |
| F. without end-state features ['net_disp', 'start_end_ratio', 'grip_final', 'grip_closed_at_end', 'tau_ext_last20_mean', 'speed_q3'] | 2998 |     0.753 | 0.82  |
