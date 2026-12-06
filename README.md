<div align="center">

# JEPAMatch: Geometric Representation Shaping for Semi-Supervised Learning

**Ali Aghababaei-Harandi**, **Aude Sportisse**, **Massih-Reza Amini**
Université Grenoble Alpes, CNRS, LIG, Grenoble, France

[![arXiv](https://img.shields.io/badge/arXiv-2604.21046-b31b1b.svg)](https://arxiv.org/abs/2604.21046)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.txt)

</div>

JEPAMatch adds a representation loss to FlexMatch. Besides choosing pseudo-labels with
class-wise thresholds, it shapes the latent space into compact, well-separated class
clusters. Better representations give better pseudo-labels, and better pseudo-labels give
higher accuracy. JEPAMatch trains for 2¹⁷ steps instead of the usual 2²⁰.

<p align="center">
  <img src="assets/architecture.png" width="850" alt="JEPAMatch architecture">
</p>

## How it works

- **Curriculum level.** This is FlexMatch. The weak view gives a pseudo-label, a per-class
  threshold decides whether to keep it, and the strong view learns from the kept labels.
- **Representation level.** A JEPA loss pulls every view of an image (weak, strong and 6
  small local crops) toward the mean of its local crops. **Adaptive Class-wise SIGReg**
  first keeps the space close to an isotropic Gaussian, then moves each confident sample
  to its class centre and shrinks the clusters. A repulsion loss keeps the class centres apart.

Code: [`jepamatch.py`](semilearn/algorithms/jepamatch/jepamatch.py) and
[`jepa_modules.py`](semilearn/nets/jepa_modules.py).

## What changed since the paper

The class centres used by Adaptive SIGReg are now an **EMA over batches**
(`proto_mode: ema`, the default) instead of the mean of the current batch. With 100 classes,
most classes have only one or two confident samples in a batch, so the batch mean is noisy.
In our tests the EMA centres gave cleaner pseudo-labels and higher accuracy.
Set `proto_mode: batch` to reproduce the paper's numbers.

## Results (paper, error rate %, 3 seeds)

| Method | Iter. | CIFAR-100 (400) | CIFAR-100 (2.5K) | CIFAR-100 (10K) | STL-10 (40) | STL-10 (1K) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| FixMatch | 2²⁰ | 46.42 ± 0.82 | 28.03 ± 0.16 | 22.20 ± 0.12 | 35.97 ± 4.14 | 6.25 ± 0.33 |
| FlexMatch | 2²⁰ | 39.94 ± 1.62 | 26.49 ± 0.20 | 21.90 ± 0.15 | 29.15 ± 4.16 | 5.77 ± 0.18 |
| FreeMatch | 2²⁰ | 37.98 ± 0.42 | 26.47 ± 0.20 | 21.68 ± 0.03 | 15.56 ± 0.55 | 5.63 ± 0.15 |
| SoftMatch | 2²⁰ | 37.10 ± 0.77 | 26.66 ± 0.25 | 22.03 ± 0.03 | 21.42 ± 3.48 | 5.73 ± 0.24 |
| CrMatch | 2²⁰ | 39.45 ± 1.69 | 25.43 ± 0.14 | 20.40 ± 0.08 | -- | 4.89 ± 0.17 |
| SimMatch | 2²⁰ | 37.81 ± 2.21 | 25.07 ± 0.32 | 20.58 ± 0.11 | -- | -- |
| FlatMatch | 2²⁰ | 38.76 ± 1.62 | 25.38 ± 0.85 | 19.01 ± 0.43 | 16.20 ± 4.34 | 4.82 ± 1.21 |
| Suave* | 2²⁰ | 35.40 | 23.00 | **18.40** | -- | -- |
| RegMixMatch* | 2²⁰ | 35.27 | 23.78 | 19.41 | **11.74** | 4.66 |
| **JEPAMatch** | **2¹⁷** | **34.25 ± 1.97** | **22.59 ± 1.17** | 18.55 ± 0.85 | 13.44 ± 3.2 | **4.28 ± 1.43** |

\*standard deviation not reported. The paper also covers Tiny-ImageNet, class imbalance, and JEPAMatch on top of FreeMatch and
SoftMatch.

## Getting started

```bash
git clone https://github.com/aah94/JEPAMatch.git
cd JEPAMatch
pip install -r requirements.txt

# train: CIFAR-100, 400 labels, WRN-28-8
python train.py --c config/classic_cv/jepamatch/jepamatch_cifar100_400_0.yaml

# evaluate a checkpoint
python eval.py --c config/classic_cv/jepamatch/jepamatch_cifar100_400_0.yaml \
               --load_path saved_models/classic_cv/jepamatch_cifar100_400_0/model_best.pth
```

Training needs a GPU. Configs for CIFAR-100, STL-10, CIFAR-10 and SVHN are in
[`config/classic_cv/jepamatch/`](config/classic_cv/jepamatch). They use `num_workers: 1`;
set it to 8–16 if your machine has the cores, because data loading is the bottleneck.

To compare runs (pseudo-label accuracy, share of unlabeled data used, test accuracy and time
per 1000 steps), run `python scripts/compare_curves.py RUN_DIR ... --plot curves.png`.
It works for FlexMatch runs as well.

## Main options

```yaml
beta: 0.2             # weight of SIGReg inside the representation loss
lambda_rep: 0.5       # weight of the representation loss
repulsion_coef: 1000  # weight of the repulsion loss
warmup_ratio: 0.25    # share of training with plain SIGReg, before class-wise shaping
proto_mode: ema       # class centres: ema (default) or batch (paper)
proto_m: 0.99         # momentum of the EMA class centres
num_local: 6          # number of local crops
local_size: 20        # local crop size in pixels
```

The repulsion loss is very small by nature, so the code multiplies it by 1000. The paper's
equation does not show this weight, but every reported result used it.

This repository is a fork of [USB](https://github.com/microsoft/Semi-supervised-learning), so
FixMatch, FlexMatch, FreeMatch, SoftMatch and the other USB methods run with the same data
pipeline and training loop.

## Citation

```bibtex
@article{aghababaeiharandi2026jepamatch,
  title   = {{JEPAMatch}: Geometric Representation Shaping for Semi-Supervised Learning},
  author  = {Aghababaei-Harandi, Ali and Sportisse, Aude and Amini, Massih-Reza},
  journal = {arXiv preprint arXiv:2604.21046},
  year    = {2026}
}
```

JEPAMatch builds on [LeJEPA](https://arxiv.org/abs/2511.08544),
[FlexMatch](https://arxiv.org/abs/2110.08263) and [USB](https://arxiv.org/abs/2208.07204).
MIT license, see [LICENSE.txt](LICENSE.txt).
