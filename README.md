# Image Super-Resolution with CNNs

[![tests](https://github.com/Mejayyy/image-super-resolution-cnn/actions/workflows/tests.yml/badge.svg)](https://github.com/Mejayyy/image-super-resolution-cnn/actions/workflows/tests.yml)

4x upscaling of 32x32 images with three convolutional networks written in PyTorch: **SRCNN**, **ESPCN** and **RDN**.

![The same validation images upscaled by every method](assets/comparison.png)

*Validation images with their PSNR, higher is better. The RDN column uses self-ensembling.*

This started as an entry for the Deep Learning course competition at the University of Bucharest and was later reworked. The networks stayed the same. What changed is how they are trained, starting from a question the course version had answered wrong: how were the low-resolution images made?

- **The downscaling kernel was recovered from the data.** It is anti-aliased bicubic, not the average pooling assumed at first, and it reproduces 88% of the input pixels exactly.
- **A 4x smaller network now beats the best course model.** The 5.5 M parameter RDN reaches 23.86 dB (MSE 326.1). The course version needed 22.6 M parameters for 23.06 dB (MSE 388.2).
- **Every number is measured with the code in this repository** on 1,250 validation images. The retrained networks never used them, not even for choosing an epoch.

## Results

| | Parameters | GMACs | MSE | PSNR (dB) | SSIM | MSE of the course version |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic interpolation | | | 607.0 | 21.05 | 0.660 | |
| Iterative back-projection | | | 537.8 | 21.58 | 0.687 | |
| SRCNN | 16 K | 0.26 | 481.5 | 22.05 | 0.713 | 499.7 |
| ESPCN | 256 K | 0.26 | 413.1 | 22.77 | 0.747 | 455.9 |
| RDN | 5.5 M | 5.7 | 326.1 | 23.86 | 0.794 | 394.3 |
| **RDN + self-ensemble** | 5.5 M | 45.3 | **315.5** | **24.01** | **0.799** | |
| RDN with 16 blocks, course version only | 22.6 M | 23.1 | 388.2 | 23.06 | 0.760 | |

MSE is on the 0-255 scale. GMACs are billions of multiply-accumulate operations per image. Self-ensembling averages the predictions for the 8 flips and rotations of the input.

![Validation error against network size](assets/results.png)

SRCNN and ESPCN cost the same to run, because SRCNN filters the upscaled 128x128 image while ESPCN works on the 32x32 input. ESPCN fits 16 times more parameters into that budget and ends up with 14% less error.

## What changed

### 1. Finding the real downscaling kernel

![Candidate operators and the recovered kernel](assets/degradation.png)

The competition did not say how its inputs were made. The course version compared four pooling variants, settled on 4x4 average pooling and built a loss function on it. Its error of 20.5 against the real inputs was small enough to look right, but not zero. Anti-aliased bicubic interpolation brings it down to 0.16.

To make sure this was not a lucky match, `superres analyze` also solves for the kernel by least squares without assuming its shape. The result is within 1.6% of the bicubic kernel.

### 2. A better training recipe

The learning rate now warms up and follows a cosine decay, and the final network is a running average of the weights. Images are randomly flipped and rotated. With the exact downscaling operator, any high-resolution crop can also become a new training pair, so half of the batches are random 96x96 crops that are downscaled again on the GPU.

Training also takes 100 epochs instead of the 35 to 40 used before, but length alone does not explain the gain. After 10 epochs the RDN was already at an MSE of 375.8, better than the 394.3 that the course version reached after 40. How much each part of the recipe contributes was not measured separately.

The recovered kernel is useful even without a network. Iterative back-projection corrects an image until it downscales to the given input. It learns nothing, and still beats 43 of the 133 networks trained during the course.

### 3. Dropping the consistency loss

The course version added a second term to the loss, the error between the downscaled output and the input. It made results worse in 31 of 42 comparisons at otherwise equal settings. It relied on average pooling, so it rewarded slightly wrong images. There was also little to gain: the outputs of the original RDN already downscale back to the input with an MSE of 0.46, next to a total error of 394.3.

All 133 course runs are listed in [`results/course_sweep.csv`](results/course_sweep.csv), with metrics measured again from the saved weights.

## Usage

Python 3.11 or newer is required.

```bash
git clone https://github.com/Mejayyy/image-super-resolution-cnn.git
cd image-super-resolution-cnn
pip install -e .
```

On Windows, `pip` installs PyTorch without GPU support. Install a CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) first if you want to train.

### Upscale your own images

Trained weights are included.

```bash
superres predict photo.png --weights weights/rdn.pt --output upscaled
```

Any input size works. These 128x128 images were upscaled to 512x512 by the RDN, which never saw inputs larger than 32x32 in training:

![Bicubic interpolation and the RDN on 128x128 inputs](assets/larger_inputs.jpg)

The networks were trained on clean, bicubically downscaled images. They sharpen, but do not remove noise or JPEG artifacts.

### Train and evaluate

The dataset belongs to a course competition (`unibuc-sres-2025` on Kaggle) and is not included. The code expects its original layout in `data/`, or in any folder passed with `--data-dir`:

```
data/
├── train.csv          id, input_image, target_image
├── train/             7,000 pairs, 32x32 and 128x128
├── validation.csv
├── validation/        1,250 pairs
├── test_input.csv     id, input_image
└── test_input/        500 images, 32x32
```

```bash
superres analyze                                             # find the downscaling kernel
superres train --config configs/rdn.toml                     # about 30 minutes on an RTX 4050 laptop GPU
superres train --config configs/rdn.toml --resume            # continue after an interruption
superres evaluate --weights weights/*.pt --self-ensemble     # the results table
superres submit --weights weights/rdn.pt --self-ensemble     # write and check submission.csv
```

Any setting can be changed from the command line, for example `--set epochs=40 redegrade_prob=0`. The paper-sized RDN is `--set model_args.blocks=16 model_args.layers=8`.

The tests use a small synthetic dataset, so they need neither the competition data nor a GPU:

```bash
pip install -e ".[dev]"
pytest
```

## Project layout

```
src/superres/
├── models.py          SRCNN, ESPCN, RDN
├── degradation.py     downscaling operators, kernel estimation, back-projection
├── data.py            loading and augmentation
├── training.py        training loop
├── inference.py       self-ensembling, tiling for large images
├── metrics.py         MSE, PSNR, SSIM
├── submission.py      Kaggle file format
├── config.py          TOML settings
└── cli.py             the superres command
configs/               one file per network
weights/               trained networks
results/               measured results behind every table and figure
scripts/               figure generation
tests/
```

## Method notes

- Metrics are computed on 8-bit RGB images and averaged per image. SSIM uses the standard 11x11 Gaussian window and agrees with scikit-image.
- Training uses Adam with warm-up and cosine decay, mixed precision and an exponential moving average of the weights. The saved model is the average after the last epoch. The course runs kept their best epoch on the validation set, which slightly favours them in the comparison.
- No image appears in more than one split.

## References

- C. Dong et al., [Image Super-Resolution Using Deep Convolutional Networks](https://arxiv.org/abs/1501.00092), 2015 (SRCNN)
- W. Shi et al., [Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network](https://arxiv.org/abs/1609.05158), 2016 (ESPCN)
- Y. Zhang et al., [Residual Dense Network for Image Super-Resolution](https://arxiv.org/abs/1802.08797), 2018 (RDN)
- M. Irani and S. Peleg, Improving Resolution by Image Registration, 1991 (back-projection)

## License

The code is released under the [MIT License](LICENSE).
