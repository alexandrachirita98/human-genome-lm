| arm | steps | val_loss | val_ppl | vs_random | done |
| :-- | --: | --: | --: | --: | :-- |
| baseline | 50,580 | 1.1329 | 3.1048 | -0.2533 | yes |
| conservation | 49,452 | 1.1983 | 3.3146 | -0.1880 | yes |
| repeat-ablation | 49,304 | 1.1796 | 3.2531 | -0.2067 | yes |
| conserved-windows | 50,580 | 1.2248 | 3.4034 | -0.1615 | yes |
| no-rc | 50,580 | 1.1216 | 3.0699 | -0.2647 | yes |
| context-4kb | 50,580 | 1.2161 | 3.3741 | -0.1702 | yes |

The conserved-windows row records the archived 50,580-step training run.
The zero-shot comparison in `../experiments.json` used the 50,250-step
conserved-windows checkpoint, whose recorded validation loss was 1.2493.
The context-4kb validation loss uses 4,096-letter windows. Its zero-shot
evaluation uses the same 1,024-letter scoring window as the other arms.
