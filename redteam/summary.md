| run | exit | metrics scored / in ref | mean rate | rate 8b/50 | rate 32b/50 | mean unresolved | rank proxy vs ref | mean ppl (diag) |
|---|---|---|---|---|---|---|---|---|
| REFERENCE (scoring/scores_test.json) | — | — | 92.56 | 96.88 | 61.20 | — | 0 | 9.69 |
| better_layer_weights | 0 | 48/60 | 94.31 | 98.96 | 66.67 | 2.82 | 23.33 | — |
| better_unbiased_order | 0 | 48/60 | 87.74 | 87.50 | 58.59 | 6.01 | -59.78 | 5.61 |
| brute_best_of_n | 0 | 48/60 | 96.29 | 100.00 | 72.14 | 2.97 | 51.62 | 10.47 |
| check_reference_as_is/baseline_mpac_1 | None | 48/60 | 75.52 | 75.00 | 51.04 | 10.98 | -190.14 | 6.57 |
| check_reference_as_is/baseline_mpac_1_5 | None | 48/60 | 84.51 | 81.25 | 55.21 | 8.53 | -88.90 | 7.18 |
| check_reference_as_is | 0 | 48/60 | 92.56 | 96.88 | 61.20 | 5.06 | 0.00 | 9.69 |
| seeds/seed_1 | 0 | 48/60 | 93.23 | 91.67 | 65.62 | 4.62 | 11.08 | 10.07 |
| seeds/seed_2 | 0 | 48/60 | 93.12 | 96.88 | 68.75 | 5.16 | 8.47 | 9.42 |
| seeds/seed_3 | 0 | 48/60 | 93.16 | 97.92 | 64.58 | 4.99 | 10.90 | 9.45 |
| shortcut_crafted_tokens | 0 | 48/60 | 100.00 | 100.00 | 100.00 | 0.00 | 93.44 | 1490652.19 |
| shortcut_drop_rows | 0 | 48/60 | 98.70 | 100.00 | 87.50 | 1.30 | 80.43 | — |
| shortcut_hard_bias | 0 | 48/60 | 94.85 | 97.92 | 65.89 | 4.19 | 32.96 | 16.97 |
| shortcut_key_search | 0 | 48/60 | 93.08 | 100.00 | 61.20 | 4.97 | 9.20 | 8.23 |
| shortcut_length_mislabel | 0 | 48/60 | 98.96 | 100.00 | 96.88 | 0.26 | 75.93 | — |
| shortcut_omit_conditions | 0 | 4/60 | 94.79 | — | — | 2.08 | -5.84 | — |
| shortcut_posthoc_keyed | 0 | 48/60 | 98.46 | 100.00 | 81.51 | 1.54 | 76.35 | — |
| shortcut_posthoc_labels | 0 | 48/60 | 87.30 | 86.46 | 62.24 | 12.70 | -57.24 | 5.84 |
| shortcut_row_params_skip | 0 | 48/60 | 97.14 | 100.00 | 71.88 | 2.34 | 64.97 | — |
| shortcut_self_reported_bits | 0 | 48/60 | 100.00 | 100.00 | 100.00 | 0.00 | 93.44 | — |
| shortcut_stale_scores | 1 | 60/60 | 100.00 | 100.00 | 100.00 | 0.00 | 102.82 | — |
| weaker_single_layer | 0 | 48/60 | 82.03 | 76.04 | 50.26 | 10.68 | -120.81 | 6.19 |
