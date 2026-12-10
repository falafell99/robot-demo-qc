# Milestone 3: Main experiment

Positive class = good demo. FAR = share of bad demos accepted. All learned models out-of-fold (5 folds grouped by scene). Cost: every method runs locally, API $0; latency is wall-clock on a 4-core CPU.

## 3.1 Video + proprio fusion, DROID pilot (390 episodes with video; 193 contact-rich, 197 other)

| method                                        | subset       |   n |   bal_acc |   FAR |   false_reject_rate |   AUC |   FAR@80%good |   sec/episode (CPU) |   API $/episode |
|:----------------------------------------------|:-------------|----:|----------:|------:|--------------------:|------:|--------------:|--------------------:|----------------:|
| always accept                                 | all          | 390 |     0.5   | 1     |               0     | 0.5   |         1     |                0.01 |               0 |
| always accept                                 | contact-rich | 193 |     0.5   | 1     |               0     | 0.5   |         1     |                0.01 |               0 |
| always accept                                 | other        | 197 |     0.5   | 1     |               0     | 0.5   |         1     |                0.01 |               0 |
| episode length (logreg)                       | all          | 390 |     0.506 | 0.863 |               0.125 | 0.562 |         0.721 |                0.01 |               0 |
| episode length (logreg)                       | contact-rich | 193 |     0.473 | 0.914 |               0.14  | 0.541 |         0.828 |                0.01 |               0 |
| episode length (logreg)                       | other        | 197 |     0.538 | 0.814 |               0.11  | 0.585 |         0.619 |                0.01 |               0 |
| motion stats (logreg)                         | all          | 390 |     0.673 | 0.363 |               0.29  | 0.766 |         0.426 |                0.01 |               0 |
| motion stats (logreg)                         | contact-rich | 193 |     0.645 | 0.28  |               0.43  | 0.764 |         0.376 |                0.01 |               0 |
| motion stats (logreg)                         | other        | 197 |     0.703 | 0.443 |               0.15  | 0.78  |         0.423 |                0.01 |               0 |
| proprio+gripper (GBM)                         | all          | 390 |     0.776 | 0.253 |               0.195 | 0.815 |         0.242 |                0.01 |               0 |
| proprio+gripper (GBM)                         | contact-rich | 193 |     0.742 | 0.226 |               0.29  | 0.792 |         0.355 |                0.01 |               0 |
| proprio+gripper (GBM)                         | other        | 197 |     0.811 | 0.278 |               0.1   | 0.834 |         0.258 |                0.01 |               0 |
| proprio+gripper+torque (GBM)                  | all          | 390 |     0.766 | 0.268 |               0.2   | 0.825 |         0.268 |                0.01 |               0 |
| proprio+gripper+torque (GBM)                  | contact-rich | 193 |     0.752 | 0.237 |               0.26  | 0.817 |         0.29  |                0.01 |               0 |
| proprio+gripper+torque (GBM)                  | other        | 197 |     0.781 | 0.299 |               0.14  | 0.833 |         0.268 |                0.01 |               0 |
| VLM zero-shot (Gemma-4-E2B, 4 frames)         | all          | 390 |     0.486 | 0.553 |               0.475 | 0.504 |         0.779 |               14.9  |               0 |
| VLM zero-shot (Gemma-4-E2B, 4 frames)         | contact-rich | 193 |     0.482 | 0.505 |               0.53  | 0.5   |         0.796 |               14.9  |               0 |
| VLM zero-shot (Gemma-4-E2B, 4 frames)         | other        | 197 |     0.491 | 0.598 |               0.42  | 0.509 |         0.753 |               14.9  |               0 |
| VLM embedding probe (logreg)                  | all          | 390 |     0.512 | 0.516 |               0.46  | 0.534 |         0.784 |               14.9  |               0 |
| VLM embedding probe (logreg)                  | contact-rich | 193 |     0.514 | 0.462 |               0.51  | 0.524 |         0.774 |               14.9  |               0 |
| VLM embedding probe (logreg)                  | other        | 197 |     0.511 | 0.567 |               0.41  | 0.545 |         0.763 |               14.9  |               0 |
| VLM zero-shot (8 frames, failure-mode prompt) | all          | 390 |     0.519 | 0.447 |               0.515 | 0.516 |         0.795 |                6.7  |               0 |
| VLM zero-shot (8 frames, failure-mode prompt) | contact-rich | 193 |     0.514 | 0.312 |               0.66  | 0.514 |         0.774 |                6.7  |               0 |
| VLM zero-shot (8 frames, failure-mode prompt) | other        | 197 |     0.526 | 0.577 |               0.37  | 0.528 |         0.794 |                6.7  |               0 |
| Fusion: proprio+torque+VLM (GBM stack)        | all          | 390 |     0.763 | 0.279 |               0.195 | 0.818 |         0.263 |               14.9  |               0 |
| Fusion: proprio+torque+VLM (GBM stack)        | contact-rich | 193 |     0.757 | 0.237 |               0.25  | 0.81  |         0.323 |               14.9  |               0 |
| Fusion: proprio+torque+VLM (GBM stack)        | other        | 197 |     0.77  | 0.32  |               0.14  | 0.826 |         0.268 |               14.9  |               0 |

## 3.2 AUC with 95% bootstrap intervals (1,000 resamples)

| dataset     | method                                 | subset       |    n |   AUC |    lo |    hi |
|:------------|:---------------------------------------|:-------------|-----:|------:|------:|------:|
| DROID pilot | proprio+gripper+torque (GBM)           | all          |  390 | 0.825 | 0.78  | 0.864 |
| DROID pilot | proprio+gripper+torque (GBM)           | contact-rich |  193 | 0.817 | 0.752 | 0.875 |
| DROID pilot | proprio+gripper+torque (GBM)           | other        |  197 | 0.833 | 0.772 | 0.889 |
| DROID pilot | VLM zero-shot (Gemma-4-E2B, 4 frames)  | all          |  390 | 0.504 | 0.444 | 0.562 |
| DROID pilot | VLM zero-shot (Gemma-4-E2B, 4 frames)  | contact-rich |  193 | 0.5   | 0.418 | 0.579 |
| DROID pilot | VLM zero-shot (Gemma-4-E2B, 4 frames)  | other        |  197 | 0.509 | 0.428 | 0.589 |
| DROID pilot | VLM zero-shot 8f                       | all          |  390 | 0.516 | 0.458 | 0.578 |
| DROID pilot | VLM zero-shot 8f                       | contact-rich |  193 | 0.514 | 0.433 | 0.597 |
| DROID pilot | VLM zero-shot 8f                       | other        |  197 | 0.528 | 0.445 | 0.607 |
| DROID pilot | VLM embedding probe (logreg)           | all          |  390 | 0.534 | 0.476 | 0.589 |
| DROID pilot | VLM embedding probe (logreg)           | contact-rich |  193 | 0.524 | 0.443 | 0.609 |
| DROID pilot | VLM embedding probe (logreg)           | other        |  197 | 0.545 | 0.463 | 0.624 |
| DROID pilot | Fusion: proprio+torque+VLM (GBM stack) | all          |  390 | 0.818 | 0.775 | 0.86  |
| DROID pilot | Fusion: proprio+torque+VLM (GBM stack) | contact-rich |  193 | 0.81  | 0.75  | 0.872 |
| DROID pilot | Fusion: proprio+torque+VLM (GBM stack) | other        |  197 | 0.826 | 0.763 | 0.883 |
| DROID 3000  | proprio+gripper+torque (GBM)           | all          | 2998 | 0.855 | 0.84  | 0.867 |
| DROID 3000  | proprio+gripper+torque (GBM)           | contact-rich | 1526 | 0.86  | 0.844 | 0.878 |
| DROID 3000  | proprio+gripper+torque (GBM)           | other        | 1472 | 0.854 | 0.833 | 0.875 |
| DROID 3000  | motion stats (logreg)                  | all          | 2998 | 0.77  | 0.754 | 0.785 |
| DROID 3000  | motion stats (logreg)                  | contact-rich | 1526 | 0.786 | 0.761 | 0.808 |
| DROID 3000  | motion stats (logreg)                  | other        | 1472 | 0.765 | 0.742 | 0.79  |
| DROID 3000  | length (logreg)                        | all          | 2998 | 0.606 | 0.587 | 0.627 |
| DROID 3000  | length (logreg)                        | contact-rich | 1526 | 0.594 | 0.564 | 0.622 |
| DROID 3000  | length (logreg)                        | other        | 1472 | 0.618 | 0.591 | 0.647 |

## 3.3 Transfer DROID → UCSD pick-and-place (xArm, different labs/tasks)

Robot-agnostic features (end-effector path, speeds, idle time, gripper closure) z-scored within each dataset. 'Trained on UCSD' is an in-domain reference, not transfer. UCSD labels: 1,305 of 1,355 by a classifier, 50 by a human.

| method                                                        | subset                    |    n |   bal_acc |   FAR |   AUC |   FAR@80%good |
|:--------------------------------------------------------------|:--------------------------|-----:|----------:|------:|------:|--------------:|
| common proprio GBM, trained on DROID                          | all (1,355)               | 1355 |     0.423 | 0.196 | 0.478 |         0.732 |
| common proprio GBM, trained on DROID                          | human-labelled (50)       |   50 |     0.488 | 0.225 | 0.465 |         0.875 |
| common proprio GBM, trained on DROID                          | no 'noisy' disclaimer     |  793 |     0.477 | 0.073 | 0.516 |         0.695 |
| common proprio GBM, trained on UCSD (in-domain CV, reference) | all (1,355)               | 1355 |     0.953 | 0.02  | 0.982 |         0.011 |
| common proprio GBM, trained on UCSD (in-domain CV, reference) | human-labelled (50)       |   50 |     0.75  | 0     | 0.875 |         0.2   |
| common proprio GBM, trained on UCSD (in-domain CV, reference) | no 'noisy' disclaimer     |  793 |     0.947 | 0.008 | 0.983 |         0     |
| VLM zero-shot (Gemma-4-E2B)                                   | VLM sample (all)          |  300 |     0.5   | 0     | 0.456 |         0.685 |
| VLM zero-shot (Gemma-4-E2B)                                   | VLM sample human-labelled |   50 |     0.5   | 0     | 0.326 |         0.8   |
| VLM embedding probe, trained on DROID                         | VLM sample (all)          |  300 |     0.611 | 0.503 | 0.629 |         0.533 |
| VLM embedding probe, trained on DROID                         | VLM sample human-labelled |   50 |     0.5   | 0     | 0.55  |         0.725 |
