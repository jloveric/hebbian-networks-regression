# Supervised Hebbian Class Networks: Regression Without Backpropagation

This repository implements the experiments from [Supervised Hebbian Class Networks: Regression Without Backpropagation](https://arxiv.org/abs/2612.01030) (arXiv:2612.01030, 2026).

Run these commands from the repository root. The curve fit uses NumPy. The two image experiments use the Mojo kernels in [hebbian_fit/_hebbian_gpu.mojo](hebbian_fit/_hebbian_gpu.mojo). The published runs used Python 3.12 and an NVIDIA RTX 5070 Laptop GPU.

```bash
uv sync --locked --python 3.12 --extra gpu
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
```

For the curve fit alone, omit `--extra gpu`. The GPU build defaults to `sm_120`. On another NVIDIA GPU, set `HEBBIAN_GPU_TARGET` to its compute capability, for example `sm_89` for capability 8.9. The first GPU run compiles the kernels.

## Scalar curve fitting

```bash
python coordinates.py sine
```

This trains four network sizes with seeds 7, 8 and 9. Compare `runs/sine/table.json` with the median test RMSEs below. The curve and the close-up of the discontinuity are in `runs/sine/sine.png`.

| Hidden layers × width | Median test RMSE |
| --- | ---: |
| 1 × 512 | 0.10257 |
| 4 × 64 | 0.02276 |
| 12 × 64 | 0.01095 |
| 24 × 64 | 0.00961 |

## Implicit image representation

```bash
python coordinates.py image
```

The input is the included 128 × 128 crop of NASA’s Apollo 17 photograph. The expected sum of squared RGB errors over all pixels is **11.42**. The command writes the fitted image beside the photograph in `runs/image/earth.pdf` and shows each layer’s contribution in `runs/image/earth-layers.pdf`.

## Image generation with the CelebA autoencoder

Download the aligned JPEG archive (`img_align_celeba.zip`) and the official split (`list_eval_partition.txt`) from the [CelebA dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html). Set the paths below. If the ZIP already contains the official TXT or CSV split, omit `--partitions "$splits"`.

```bash
images=/path/to/img_align_celeba.zip
splits=/path/to/list_eval_partition.txt
export OPENBLAS_NUM_THREADS=2
python celeba.py tolerance "$images" --partitions "$splits"
python celeba.py control "$images" --partitions "$splits"
```

The runs use the same initial weights and training images. Each selects the checkpoint with the lowest reconstruction error on 512 validation images and evaluates all 19,962 test images. Compare the per-image scores in `runs/celeba/<run>/results.json` with the table.

| Run | Training tolerance | Validation | Test |
| --- | ---: | ---: | ---: |
| `tolerance` | 13.5% | 156.37 | 151.32 |
| `control` | 0% | 167.39 | 163.18 |

The `tolerance` run also fits the code distribution and generates the paper’s 36 images using seeds 0 through 35. Open `runs/celeba/tolerance/generated.png` for the grid and `reconstruction.png` in the same directory for the first test image and its reconstruction. To resume interrupted CelebA training, repeat the same command.

## Earlier step-size comparisons

To reproduce the earlier implicit image comparison at epoch 100, run the following. The expected summed errors are 469.12 with a shared step and 209.71 with larger steps near the output.

```bash
OPENBLAS_NUM_THREADS=1 python coordinates.py image-steps
```

For the earlier CelebA comparison with a 2,040-neuron decoder hidden layer, use the same dataset paths. The expected mean test errors are 171.15 and 171.74, respectively.

```bash
python celeba.py narrow-votes "$images" --partitions "$splits"
python celeba.py narrow-fixed "$images" --partitions "$splits"
```
