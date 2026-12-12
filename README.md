# EfficientNetV2-DCM

This repository provides the PyTorch implementation of EfficientNetV2-DCM and the experimental scripts accompanying our paper, **A Wind-Conditioned Multimodal Fusion Network Based on EfficientNetV2 for Dust Concentration Monitoring**.

EfficientNetV2-DCM estimates coal dust concentration from **one RGB image** and the **wind speed measured at the time of capture**. It returns a concentration estimate and a sample-specific standard deviation, both in mg/m³.

[How to use](#how-to-use) · [Dataset](#2-prepare-the-dataset) · [Training](#4-train-efficientnetv2-dcm) · [Inference](#5-predict-from-one-image) · [Evaluation](#6-evaluate-the-held-out-test-groups) · [Original experiments](#original-experiments) · [Citation](#citation)

## Model overview

An image captures the appearance of airborne dust. Wind speed provides context for interpreting that appearance. The model uses the measured speed to adjust the image features before regression.

```mermaid
flowchart TD
    I["RGB image · 224 × 224"] --> B["EfficientNetV2-S"]
    B --> P["Weighted multi-pooling"]
    P --> F["Three vector-level FiLM layers"]
    W["Wind speed · m/s"] --> F
    F --> H["Heteroscedastic regression head"]
    H --> M["Mean concentration μ"]
    H --> V["Log variance log σ²"]
```

| Component | Implementation in [model.py](model.py) | What it does |
| --- | --- | --- |
| Visual backbone | `tf_efficientnetv2_s` via `timm` | Extracts the last convolutional feature map. |
| Weighted multi-pooling (WMP) | `LAMP` and `ECA` | Reweights channels and concatenates global average and maximum pooling outputs. |
| Feature-wise linear modulation (FiLM) | `FiLMStackVector` | Each layer maps wind speed to a scale adjustment γ and a shift β, then computes `(1 + γ) × features + β`. |
| Heteroscedastic regression head (HRH) | `HeteroscedasticHead` | Predicts μ and log σ². The training loss is the Gaussian negative log-likelihood up to an additive constant. |

The paper reports the following results on the wind-tunnel test set.

| Model | MAE (mg/m³) ↓ | RMSE (mg/m³) ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| EfficientNetV2-DCM | 41.07 | 57.71 | 0.96 |

To run the model, request or download the images through the [dataset record](https://doi.org/10.57760/sciencedb.33212) or use your own labeled data. The repository includes example result tables but does not include the original split file or a trained DCM checkpoint. Train a model in step 4 or supply compatible weights for step 5. A new split may yield different results.

## How to use

Use [dcm.py](dcm.py) for a single training run, evaluation or inference. It calls the model and training functions in [model.py](model.py) and accepts paths on the command line. Run the commands below from the repository root.

### 1. Install the environment

```bash
git clone https://github.com/abandonedhh/EfficientNetV2-DCM.git
cd EfficientNetV2-DCM
conda create -n efficientnetv2-dcm python=3.9 -y
conda activate efficientnetv2-dcm
```

Choose **one** PyTorch installation for your machine. These commands target Linux or Windows on x86-64.

**CPU quick start** with Python 3.9

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

**Paper environment** with CUDA 11.3

```bash
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

For other CUDA versions, select a matching pair of packages from the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/). Then install the remaining dependencies and verify the environment.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import sys, torch, torchvision, timm; print(sys.version); print(torch.__version__, torchvision.__version__, timm.__version__); print('CUDA available', torch.cuda.is_available())"
python dcm.py --help
```

**Try it without downloading images or pretrained weights.** The following command creates temporary test images, trains for one CPU batch, reloads the checkpoint and compares single-image output with batch evaluation. All three tests should pass. Temporary files are removed automatically.

```bash
python -m unittest discover -s tests -v
```

<details>
<summary>Experimental environment reported in the paper</summary>

| Component | Configuration |
| --- | --- |
| Operating system | Ubuntu 18.04 |
| Python | **3.9** |
| PyTorch / torchvision | 1.11.0 / 0.12.0 |
| NumPy | 1.25.0 |
| CUDA / cuDNN | 11.3 / 8 |
| CPU / system memory | Intel Xeon Platinum 8570 / 48 GB |
| GPU | NVIDIA GeForce RTX 4090 |
| Development environment | PyCharm 2022.1.3 |

The CLI also runs on CPU. The dependency file pins `timm` for the EfficientNetV2-S backbone, so the main workflow does not depend on the availability of `torchvision.models.efficientnet_v2_s`.

</details>

### 2. Prepare the dataset

**Dataset DOI** · [10.57760/sciencedb.33212](https://doi.org/10.57760/sciencedb.33212) on Science Data Bank

The wind-tunnel study used 7,500 images collected at five representative wind speeds of 0.23, 0.52, 1.07, 1.48 and 1.97 m/s. Each acquisition group contains 30 consecutive frames captured at 1 Hz under a fixed fan setting.

Place each acquisition group in a separate folder. Here are valid example paths relative to the repository root.

```text
data/wind_0.23/group_001/Image_0001_34.9.jpg
data/wind_0.23/group_001/Image_0002_35.1.jpg
data/wind_0.23/group_002/Image_0001_72.6.jpg
data/wind_1.48/group_003/Image_0001_159.6.jpg
```

| Path element | Meaning | Example |
| --- | --- | --- |
| Data root | Parent directory of all wind folders, passed to `--data` | `data` |
| First folder | Wind speed in m/s. Numeric folder names also work. | `wind_0.23` or `0.23` |
| Second folder | One acquisition group. Its name is used as part of the group ID. | `group_001` or `avg_35.0` |
| Last number before the extension | Calibrated concentration for this particular frame in mg/m³ | `Image_0001_34.9.jpg` → `34.9` |

The loader accepts `.jpg`, `.jpeg`, `.png` and `.bmp` files and converts images to RGB. For your own data, align each image with its calibrated sensor reading by timestamp. Append that reading after the final underscore and keep the extension. Do not append a frame index after the label.

**Keep one recording together.** If two recordings have the same average concentration, give them distinct group folders. Splitting consecutive frames from one recording across subsets can make evaluation overly optimistic.

### 3. Check images and group assignments

```bash
python dcm.py check --data data
```

This decodes the images, previews a parsed label and wind speed, and reports the number of groups and images per subset. Check that the preview matches the filename and wind folder. With 250 complete groups, the counts should match the paper.

| Subset | Acquisition groups | Images | Purpose |
| --- | ---: | ---: | --- |
| Training | 200 | 6,000 | Update model weights |
| Validation | 25 | 750 | Schedule the learning rate and select the checkpoint |
| Test | 25 | 750 | Evaluate the selected checkpoint |

By default, `dcm.py` sorts the relative group paths, shuffles them with seed 42 and assigns approximately 80%, 10% and 10% of the **groups** to training, validation and testing. At least three groups are needed. A generated split matches the study's grouping rule, but its membership can differ from the original split.

To use a known split, create a UTF-8 CSV with one row per group, using forward slashes on every platform. The following example corresponds to the three folders above.

```csv
group,split
wind_0.23/group_001,train
wind_0.23/group_002,val
wind_1.48/group_003,test
```

Pass `--split my_split.csv` to **both** `check` and `train`. Each folder must appear once. All three subsets must be present.

### 4. Train EfficientNetV2-DCM

For a first run with your own images, use a small batch and random initialization. This command works offline after dependency installation.

```bash
python dcm.py train --data data --out runs/trial --epochs 1 --batch-size 4 --workers 0 --device cpu --no-pretrained
```

To train with the model settings described in the paper, use the following command. The first run downloads pretrained **backbone** weights through `timm`. The task-specific layers learn from your labeled images.

```bash
python dcm.py train --data data --out runs/dcm --epochs 100 --film-layers 3 --batch-size 64 --workers 16
```

If you have the original group assignments, append `--split my_split.csv` to that command. Choose a new output directory for each experiment. The CLI refuses to overwrite a nonempty training directory.

The paper used 16 data-loading workers. On a laptop or in a restricted environment, start with `--workers 0` to load images in the main process. This keeps the split and model configuration unchanged.

| Setting | Value |
| --- | --- |
| Training transform | Random resized crop to 224 × 224, horizontal flip, color jitter and ImageNet normalization |
| Validation and inference | Resize the shorter side to 256, center crop to 224 × 224 and apply the same normalization |
| Optimizer | AdamW with learning rate `1e-4` and weight decay `1e-4` |
| Scheduler | `ReduceLROnPlateau` on validation loss, factor 0.5, patience 3 |
| Checkpoint criterion | Lowest validation MAE |
| CLI defaults | 100 epochs, 3 vector-level FiLM layers, batch size 64, 0 workers and automatic CUDA/CPU selection |

The CLI writes `best_model.pth`, `history.json` and `split.csv` to the run directory. Keep the split file with the checkpoint. To compare FiLM depths on the same groups, reuse that file.

```bash
python dcm.py train --data data --split runs/dcm/split.csv --out runs/film1 --film-layers 1
```

### 5. Predict from one image

Replace `frame.jpg` with an image path and `1.48` with its measured wind speed in m/s. For inference, the image filename can be arbitrary. No concentration label or group folder is needed.

```bash
python dcm.py predict --checkpoint runs/dcm/best_model.pth --image frame.jpg --wind 1.48
```

The command prints a JSON object with two fields.

| Field | Meaning |
| --- | --- |
| `mean_mg_m3` | Predicted concentration μ in mg/m³ |
| `std_mg_m3` | Predicted standard deviation σ in mg/m³, computed as `exp(0.5 × log_variance)` |

The standard deviation describes the model's estimated variability for this observation. A Gaussian interval of μ ± 1.96σ has **nominal** 95% coverage. Measure coverage on held-out data before interpreting it as a calibrated interval.

The checkpoint loader also recognizes the vector and feature-map FiLM weights produced by the original `model.py` using `timm`. Load only checkpoints from trusted sources.

<details>
<summary>Use the model from Python</summary>

```python
from pathlib import Path

import torch
from PIL import Image

from dcm import load_model
from model import val_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = load_model(Path("runs/dcm/best_model.pth"), device)

with Image.open("frame.jpg") as image:
    x = val_transform(image.convert("RGB")).unsqueeze(0).to(device)
wind = torch.tensor([1.48], dtype=torch.float32, device=device)

with torch.no_grad():
    mu, log_var, gammas, betas = net(x, wind)
    sigma = torch.exp(0.5 * log_var)

print(f"Concentration = {mu.item():.2f} mg/m³")
print(f"Predicted standard deviation = {sigma.item():.2f} mg/m³")
```

For a batch of size `B`, use images of shape `[B, 3, 224, 224]` and wind speeds of shape `[B]` or `[B, 1]`. Both `mu` and `log_var` have shape `[B]`. The other two outputs contain the FiLM scale adjustments and shifts for analysis.

</details>

### 6. Evaluate the held-out test groups

Keep the data tree unchanged between training and evaluation. This command loads the best checkpoint and the adjacent `split.csv`, checks group assignments and evaluates only the test groups.

```bash
python dcm.py evaluate --data data --checkpoint runs/dcm/best_model.pth
```

| Output under `runs/dcm/` | Contents |
| --- | --- |
| `best_model.pth` | Model state, selected epoch, validation MAE, FiLM depth and group assignments |
| `history.json` | Training and validation loss and MAE for each epoch |
| `split.csv` | Relative acquisition folder and subset for each group |
| `test/metrics.json` | Number of test images, MAE, RMSE, R² and MAPE |
| `test/evaluation_results_uncertainty.csv` | Per-image target, mean, standard deviation, interval limits, wind speed and relative path |

MAE and RMSE use mg/m³. R² is undefined for constant targets. MAPE excludes zero targets. Undefined metrics appear as `null`. The CSV stores μ ± σ and μ ± 1.96σ before any uncertainty calibration.

## Original experiments

### FiLM comparison

[model.py](model.py) retains the original experiment loop. To run it, set `ROOT_DIR` to the parent of the wind folders and adjust `SAVE_DIR`, `BATCH_SIZE` and `NUM_WORKERS` as needed. Then run the script.

```bash
python model.py
```

| Behavior | `python dcm.py train` | `python model.py` |
| --- | --- | --- |
| Purpose | Train a selected configuration | Compare FiLM configurations |
| Default runs | One, with three vector-level layers | Five vector depths (1–5) and one feature-map configuration |
| Partition | Acquisition groups, approximately 80/10/10 | Image-level 80/20 split stratified by concentration bin |
| Default epochs | 100 | 12 per configuration |
| Evaluation | Separate test command using the best validation checkpoint | Final-epoch validation metrics in `results.json` |
| Output root | `runs/dcm/` | `evaluation_results/` |

The original loop writes `summary.json` and `summary_mae.png` plus per-run checkpoints, metrics, training curves, FiLM histograms and visualization files. Its visualization helper fixes wind speed at zero and can fall back to averaged activations. Use these images for diagnostics and check the gradient path before drawing conclusions about wind conditioning.

### Baselines and figures

The following files support separate experiments. Their filenames preserve the original figure numbering. Some numbers differ from the revised paper, so use the plot description to identify each figure.

| Files | Purpose and required inputs |
| --- | --- |
| [baseline.py](baseline.py) | EfficientNetV2 with a separate wind branch. Set `DATA_ROOT` and `WINDOW_SPEEDS`. It expects numeric folder names and learns the group-average label. |
| [ConvNeXt V2](ConvNeXt%20V2.py), [MaxViT](MaxViT.py), [Swin Transformer V2](Swin%20Transformer%20V2.py) | Separate comparison scripts. Update the local data paths and check each model's transform and split settings. |
| [MobileNetV3](MobileNetV3.py), [MobileNetV4](MobileNetV4.py), [MobileMamba](MobileMamba.py), [VMamba](VMamba.py) | Additional comparison scripts with their own loaders and training settings. |
| [EfficientNetV2-PET.py](EfficientNetV2-PET.py) | Profiles S, M and L backbones. The script initializes fresh regression heads. Load trained weights and check device settings before comparing accuracy. |
| `Fig.7.PET scores.py` and `Fig.9.FiLM layer number.py` | Plot arrays defined inside each script. Replace those arrays when plotting new results. |
| `Fig.8.Scatter plot.py` | Reads `evaluation_results_uncertainty.csv` from the working directory. Vertical bars represent μ ± σ. The shaded band comes from a separate regression fit. |
| `Fig.10(a).K-means clustering.py` | Reads [alertscore_results.csv](alertscore_results.csv), clusters the scores and writes `alertscore_results_2.csv`. |
| `Fig.10(b).Classification Map.py` | Reads `alertscore_results.csv` and uses boundaries defined in the script. |
| `Fig.11.Confusion Matrix.py` | Expects `evaluation_results _test.csv` (including the space) with `Level` and `AlertLevel` columns. Set its input path to your labeled CSV. |

Install the optional plotting packages if you need these figures. Some comparison models also require `opencv-python`, `thop` or a different `timm` or `torchvision` version.

```bash
python -m pip install pandas==2.2.3 scipy==1.13.1 scikit-learn==1.5.2 seaborn==0.13.2 statsmodels==0.14.4
```

For example, generate the scatter plot from your own test predictions. Run the plotting script from the folder containing the CSV.

```bash
cd runs/dcm/test
python "../../../Fig.8.Scatter plot.py"
cd ../../..
```

The plot is saved as `regression_with_uncertainty.png`. The classification map and confusion matrix scripts both write `confusion_matrix_highres.png`, so use separate working directories or rename the first output. For held-out classification experiments, select thresholds on validation data and keep them fixed on the test set.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `No samples found` | Pass the directory immediately above the wind folders. Check the two directory levels, file extensions and final numeric labels. |
| Wrong wind speed or concentration | Inspect the first parsed sample from `check`. Use `wind_1.48` and a name like `Image_0001_34.9.jpg`. |
| Missing group or split mismatch | Keep the same folder names and use the `split.csv` saved alongside the selected checkpoint. |
| Pretrained weights cannot be downloaded | Cache the `timm` weights in advance or use `--no-pretrained` for random initialization. Inference loads the local checkpoint directly. |
| CUDA unavailable or out of memory | Use `--device cpu` for a small run or reduce `--batch-size`. Set `--workers 0` if multiprocessing causes errors. |
| `libtorch_cpu.so` fails to load on a newer Linux system | Create a clean Python 3.9 environment and use the CPU quick-start package pair above. |
| Checkpoint keys or tensor shapes differ | Verify that training and inference use the same backbone provider and model definition. The CLI expects a checkpoint containing `model_state_dict`. |

## Citation

If you use EfficientNetV2-DCM in your research, please cite **A Wind-Conditioned Multimodal Fusion Network Based on EfficientNetV2 for Dust Concentration Monitoring** and reference the [code repository](https://github.com/abandonedhh/EfficientNetV2-DCM). If you use the images, please also cite the [dataset](https://doi.org/10.57760/sciencedb.33212).
