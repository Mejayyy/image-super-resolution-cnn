# Results

| File | Contents | Made with |
|---|---|---|
| `validation.json` | Scores of the networks in `weights/` and the two baselines | `superres evaluate --weights weights/*.pt --self-ensemble` |
| `degradation.json` | Error of each candidate downscaling operator, estimated kernel | `superres analyze --limit 1000` |
| `history/` | Learning rate, training error and validation scores per epoch | written by `superres train` |
| `course_validation.json` | Scores of the best networks from the course version | the same evaluation on the original weights |
| `course_sweep.csv` | All 133 course runs with a complete log | the same evaluation on the original weights |

The course weights are not part of the repository. Their logged validation errors were reproduced to within
0.1 before measuring PSNR and SSIM, which the original runs did not record.
