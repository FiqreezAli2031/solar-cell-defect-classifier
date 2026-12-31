# Solar Cell Defect Classifier

Deep learning image classification of photovoltaic (PV) solar cells from
electroluminescence (EL) images. Each cell image is classified as
**functional** or **defective** so that cracked or degraded cells can be found
automatically during module production, incoming inspection and solar farm
maintenance.

This repository is my individual project for IMJ41203 Artificial
Intelligence, Assignment 2 (Deep Learning for Real-World Applications).

- Live dashboard: https://solar-cell-defect-classifier-sqcn6jvonqzgakkappldh2k.streamlit.app/
- Case: image classification
- Models compared: Custom CNN (from scratch), MobileNetV2 and ResNet50
  (ImageNet transfer learning)
- Selected model for deployment: ResNet50 (best test set results and the fewest
  missed defects)

## Results on the held out test set (394 images)

| Model | Accuracy | Precision | Recall | F1 (defective) | ROC AUC | Params (M) | Size (MB) | CPU time per image (ms) |
|---|---|---|---|---|---|---|---|---|
| Custom CNN | 77.9% | 64.1% | 66.7% | 0.653 | 0.835 | 2.4 | 9.5 | 25.3 |
| MobileNetV2 | 87.8% | 82.1% | 78.0% | 0.800 | 0.940 | 2.2 | 9.2 | 16.0 |
| ResNet50 | 93.1% | 92.1% | 85.4% | 0.886 | 0.971 | 23.5 | 94.4 | 68.8 |

Precision, recall and F1 are for the defective class. CPU time is the average over 50 runs with batch size 1 on my laptop CPU.

### Harder check with 5-fold cross-validation

All 394 test cells come from PV modules that are also in the training set, so the
random split is too easy. Here blocks of neighbouring cells stay in the same fold.

| Model | Accuracy | F1 (defective) | ROC AUC |
|---|---|---|---|
| Custom CNN | 72.6% | 0.583 | 0.764 |
| MobileNetV2 | 84.5% | 0.723 | 0.873 |
| ResNet50 | 84.7% | 0.737 | 0.868 |

On the 2,072 cells whose module was never used for training or early stopping,
ResNet50 reached 83.4% and MobileNetV2 83.7%, so about 83% is the safer estimate
for new modules. Details are in `results/reliability.txt` and
`results/module_check.txt`.

The first table comes from `results/test_metrics.csv`, produced by
`src/evaluate.py`. Training logs are in `logs/` and figures in `results/`.

## Dataset

ELPV dataset, *A Benchmark for Visual Identification of Defective Solar Cells
in Electroluminescence Imagery* (Buerhop-Lutz et al., 2018).

- Source: https://github.com/zae-bayern/elpv-dataset
- 2,624 grayscale cell images, 300 x 300 pixels, from 44 PV modules
- Labels: expert defect probability (0, 0.33, 0.67, 1) and module type
  (mono or poly)
- Licence: CC BY-NC-SA 4.0. The full dataset is not copied into this repository.
  The 8 images in `examples/` and the cell images shown in `results/` and the
  notebook come from ELPV and stay under the same licence.

In this project a cell with defect probability of 0.5 or more is labelled
defective, giving 1,803 functional and 821 defective cells. The data is split
70/15/15 into train, validation and test sets, stratified by class and module
type with seed 42. The split is saved in `data/splits.csv`.

### Getting the data

```bash
python src/download_data.py
```

This downloads the dataset archive from GitHub and extracts the images and
`labels.csv` into `data/elpv/`. No login is needed. The script always downloads
commit 9fbc5da, the version used here, because newer versions have an extra column.

## Repository layout

```
app.py                 Streamlit dashboard (real-time inference)
requirements.txt       Python packages
src/common.py          paths, transforms and dataset class
src/download_data.py   downloads the ELPV dataset
src/prepare_data.py    binary labels, stratified split, dataset figures
src/models.py          Custom CNN, MobileNetV2 and ResNet50 definitions
src/train.py           training with validation and early stopping
src/evaluate.py        test set metrics, confusion matrices, ROC curves
src/error_analysis.py  test accuracy by module type and defect probability
src/cross_validate.py  5-fold cross-validation with neighbouring cells kept together
src/reliability.py     confidence intervals, McNemar test, threshold check
src/module_check.py    checks the splits against the module numbers of the dataset
src/gradcam.py         Grad-CAM heat maps (used by the dashboard and the report)
notebooks/             Google Colab notebook for training and testing
tests/                 automated checks for the split, models and dashboard
models/                trained weights (.pt) for the three models
results/               metrics tables, reports and figures
logs/                  training and evaluation logs
examples/              sample test set images for the dashboard
.streamlit/config.toml dashboard theme
data/splits.csv        train / validation / test split
```

## How to run

Python 3.10 or newer is needed. A CUDA GPU is optional but makes training much
faster.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of PyTorch. For GPU training install
PyTorch from https://pytorch.org first.

### Google Colab

Open `notebooks/train_on_colab.ipynb` in https://colab.research.google.com,
choose a GPU under Runtime > Change runtime type and run the cells in order. Do
not install `requirements.txt` there, because it would replace the GPU version of
PyTorch with the CPU version.

### Local computer

Full pipeline:

```bash
python src/download_data.py
python src/prepare_data.py
python src/train.py --model custom_cnn
python src/train.py --model mobilenet_v2
python src/train.py --model resnet50
python src/evaluate.py
python src/error_analysis.py
python src/gradcam.py
python src/cross_validate.py --model custom_cnn
python src/cross_validate.py --model mobilenet_v2
python src/cross_validate.py --model resnet50
python src/reliability.py
```

Cross-validation trains 15 models. It is only needed to repeat the
reliability check and does not change the weights in `models/`.

Run the automated checks (needs the dataset split and trained weights, which
are already in the repository):

```bash
pip install pytest
python -m pytest tests
```

Run the dashboard locally:

```bash
streamlit run app.py
```

On Windows you can also double-click `run_dashboard.bat`. It creates the
environment on first use if it is missing and then starts the dashboard.

The trained weights in `models/` are already included, so the dashboard works
without retraining.

## Training setup

| Setting | Custom CNN | MobileNetV2 | ResNet50 |
|---|---|---|---|
| Initial weights | random | ImageNet | ImageNet |
| Learning rate (AdamW) | 1e-3 | 3e-4 | 1e-4 |
| Max epochs | 60 | 30 | 30 |
| Early stopping patience | 20 | 12 | 12 |

Common settings are batch size 32, input 224 x 224, cosine learning rate
schedule, weight decay 1e-4, class weighted cross entropy, mixed precision on
GPU, and augmentation with flips, small affine changes and brightness and
contrast jitter. The checkpoint with the best validation F1 score is kept.

## Dashboard

The Streamlit app loads the trained model and lets the user

- upload a cell image (or pick a test set example) and get the decision,
  defect probability and inference time,
- see a Grad-CAM heat map that shows which part of the cell drove the score,
- read a short guide on what a good and a bad cell look like,
- get a warning when the image is in colour, not square or cannot be opened,
- change the model and the decision threshold from the sidebar,
- inspect many images at once in the batch tab and download the results,
- view the test set metrics of all three models.

## References

- Buerhop-Lutz, C. et al. (2018). A Benchmark for Visual Identification of
  Defective Solar Cells in Electroluminescence Imagery. EU PVSEC.
- Deitsch, S. et al. (2019). Automatic classification of defective
  photovoltaic module cells in electroluminescence images. Solar Energy, 185,
  455-468.
- Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear
  Bottlenecks. CVPR.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep
  Networks via Gradient-based Localization. ICCV.

## Acknowledgement

The dataset belongs to its authors (see above). Pretrained ImageNet weights
come from torchvision. Claude Code (Anthropic) was used as an AI assistant. It
wrote the code, ran the scripts and drafted the documentation under my
direction. All results were produced by running the scripts in this
repository.
