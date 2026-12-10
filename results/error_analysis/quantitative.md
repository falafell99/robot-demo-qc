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
