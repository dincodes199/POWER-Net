# POWER-Net: Physics-Oriented Weighted Residual Refinement for Lightweight Underwater Image Enhancement

Official PyTorch implementation of **POWER-Net** (IEEE ICIP 2026 Workshop, CVUIA).

The paper will appear in the IEEE Xplore ICIP 2026 Workshop Proceedings; the link will be added here once it is online.

POWER-Net combines a parameter-free physics front-end with a lightweight residual refiner:

1. **ChromaDepth** – a zero-parameter depth proxy from the channel range, smoothed by a luminance-guided filter.
2. **BackgroundLight** – a small MLP (83 parameters) that estimates the veiling light from the brightest pixels and the image mean.
3. **PhysicsCore** – inverts the image-formation model `I = J·T + B·(1 − T)` with a wavelength-dependent transmission `t_R = t_B^α_R`, `t_G = t_B^α_G` (3 learnable scalars).
4. **Residual refiner** – a compact encoder–decoder (NAFNet-style blocks, transposed-attention bottleneck) that takes the input, the physics estimate and the transmission map and predicts a gated residual on top of the physics estimate.

| | Params | FLOPs (256×256) | UIEB PSNR | UIEB SSIM |
|---|---|---|---|---|
| POWER-Net | 0.21M (207,031) | 3.92G | 22.10 | 0.895 |

FLOPs are counted as 2 × MACs (thop).

## Installation

```bash
git clone https://github.com/dincodes199/POWER-Net.git
cd POWER-Net
pip install -r requirements.txt
```

## Pretrained model

Download `powernet_uieb.pth` from the [Releases](../../releases) page and put it in `weights/`.

## Data

Paired data are read from `input/` and `target/` sub-folders with matching, sorted file names:

```
datasets/UIEB/
├── train_data/{input,target}/   # 790 training pairs
└── val_data/{input,target}/     # 100 test pairs
```

Unpaired sets (U45, C60) only need a folder of input images.

## Test (PSNR / SSIM)

```bash
python test.py --weights weights/powernet_uieb.pth --data datasets/UIEB/val_data --save results/uieb
```

Images are processed at full resolution. SSIM is the MATLAB-style SSIM (11×11 Gaussian window, σ = 1.5, averaged over RGB) in `metrics.py`.

## Enhance your own images

```bash
python enhance.py --weights weights/powernet_uieb.pth --input path/to/images --output results/mine
```

## Train

```bash
python train.py --opt options/train_uieb.yml
```

Loss: Charbonnier + (1 - MS-SSIM) + 2 x Laplacian-gradient L1. Adam (lr 2e-4, cosine decay to 1e-6 after 3 warm-up epochs), batch 8, 256x256 patches, 200 epochs, seed 4.

The released checkpoint `powernet_uieb.pth` reproduces the results of the paper on the 100 UIEB test images (22.10 dB / 0.895 with `test.py`).

## Citation

```bibtex
@inproceedings{kumar2026powernet,
  title     = {{POWER-Net}: Physics-Oriented Weighted Residual Refinement for Lightweight Underwater Image Enhancement},
  author    = {Kumar, Koyyada Dinesh and Sahoo, Sujit Kumar},
  booktitle = {Proceedings of the IEEE International Conference on Image Processing (ICIP) Workshops},
  year      = {2026}
}
```

## Contact

Koyyada Dinesh Kumar, Indian Institute of Technology Goa.
