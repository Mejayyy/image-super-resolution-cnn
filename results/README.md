# Results

| File | Contents | Made with |
|---|---|---|
| `validation.json` | Scores of the networks in `weights/` and the two baselines | `superres evaluate --weights weights/*.pt --self-ensemble` |
| `degradation.json` | Error of each candidate downscaling operator, estimated kernel | `superres analyze --limit 1000` |
| `history/` | Learning rate, training error and validation scores per epoch | written by `superres train` |
| `ablation.csv` | The RDN trained with parts of the recipe switched off | the runs below |
| `course_validation.json` | Scores of the best networks from the course version | the same evaluation on the original weights |
| `course_sweep.csv` | All 133 course runs with a complete log | the same evaluation on the original weights |

The course weights are not part of the repository. Their logged validation errors were reproduced to within
0.1 before measuring PSNR and SSIM, which the original runs did not record.

## Ablation runs

```bash
superres train --config configs/rdn.toml --output runs/ablation_schedule --set epochs=40 dihedral_aug=false redegrade_prob=0
superres train --config configs/rdn.toml --output runs/ablation_flips --set epochs=40 redegrade_prob=0
superres train --config configs/rdn.toml --output runs/ablation_crops --set epochs=40
```

The scores in `ablation.csv` are those of the last epoch in the matching file in `history/`. The first row is the
original RDN from `course_validation.json` and the last row is the published RDN, `history/rdn.csv`.
`mse_without_averaging` scores the last-step weights stored in `state.pt`.
