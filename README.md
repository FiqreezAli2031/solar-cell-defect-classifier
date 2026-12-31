# Solar Cell Defect Classifier

Deep learning image classification of photovoltaic (PV) solar cells from
electroluminescence (EL) images. Each cell image is classified as
**functional** or **defective** so that cracked or degraded cells can be found
automatically during module production, incoming inspection and solar farm
maintenance.

This repository is my individual project for IMJ41203 Artificial
Intelligence, Assignment 2 (Design and Development of Deep Learning Solutions
for Real-World Applications).

- Live dashboard: https://solar-cell-defect-classifier-sqcn6jvonqzgakkappldh2k.streamlit.app/
- Case: image classification
- Models compared: Custom CNN (from scratch), MobileNetV2 and ResNet50
  (ImageNet transfer learning)
- Selected model for deployment: ResNet50 (best average over 5-fold
  cross-validation on unseen modules)

## Results

All tests use PV modules that the models have never seen.

### Independent test set (416 cells from 7 modules)

| Model | Accuracy | Precision | Recall | F1 (defective) | ROC AUC | Params (M) | Size (MB) | CPU time per image (ms) |
|---|---|---|---|---|---|---|---|---|
| Custom CNN | 79.3% | 79.5% | 31.3% | 0.449 | 0.791 | 2.4 | 9.5 | 21.3 |
| MobileNetV2 | 68.5% | 43.4% | 56.3% | 0.490 | 0.749 | 2.2 | 9.2 | 14.4 |
| ResNet50 | 70.9% | 46.3% | 50.0% | 0.481 | 0.777 | 23.5 | 94.4 | 44.5 |

Precision, recall and F1 are for the defective class. The custom CNN has the
highest accuracy but misses 77 of 112 defects. Module 37 causes 58 of the 65
false alarms of ResNet50. It has a cell design that no other module has.

### 5-fold cross-validation (all 2,624 cells from 44 modules)

| Model | Accuracy | Precision | Recall | F1 (defective) | ROC AUC |
|---|---|---|---|---|---|
| Custom CNN | 75.3% | 64.8% | 59.8% | 0.604 | 0.790 |
| MobileNetV2 | 81.7% | 74.5% | 71.4% | 0.714 | 0.864 |
| ResNet50 | 82.6% | 75.9% | 71.5% | 0.721 | 0.876 |

ResNet50 has the best average on every metric and was selected. Its lead over
MobileNetV2 is small and could be chance, so MobileNetV2 is the better choice when
speed or file size matters more.

### Second test on Google Colab

The run in `notebooks/colab_run_module_split.ipynb` was made before the saved split
was reused. It has a different set of 7 unseen test modules (414 cells). ResNet50
reached 78.7% accuracy, MobileNetV2 75.9% and the custom CNN 59.4%. MobileNetV2 found
the most defects (69 of 116).

### Effect of data leakage

A first version used a random split, where all 394 test cells shared a module with
the training set. ResNet50 reached 93.1% there, which is too optimistic. Those
results are kept in `results/random_split/`.

Details are in `results/reliability.txt`, `results/error_analysis.txt` and
`results/split_check.txt`. Training logs are in `logs/`.

## Dataset

ELPV dataset, *A Benchmark for Visual Identification of Defective Solar Cells
in Electroluminescence Imagery* (Buerhop-Lutz et al., 2018).

- Source: https://github.com/zae-bayern/elpv-dataset
- 2,624 grayscale cell images, 300 x 300 pixels, from 44 PV modules
- Labels: expert defect probability (0, 0.33, 0.67, 1), module type
  (mono or poly) and module number
- Licence: CC BY-NC-SA 4.0. The full dataset is not copied into this repository.
  The 8 images in `examples/` and the cell images shown in `results/` and the
  notebook come from ELPV and stay under the same licence.

In this project a cell with defect probability of 0.5 or more is labelled
defective, giving 1,803 functional and 821 defective cells.

The data is split by whole PV modules so that no module is in more than one set.
This avoids data leakage, because cells of the same module look alike.

| Set | Modules | Functional | Defective | Total |
|---|---|---|---|---|
| Training | 32 | 1,317 | 591 | 1,908 |
| Validation | 5 | 182 | 118 | 300 |
| Test | 7 | 304 | 112 | 416 |

The split uses `StratifiedGroupKFold` with seed 42 and is saved in
`data/splits.csv`. `src/split_check.py` confirms that no module is shared. The
saved split is reused when it exists, because scikit-learn versions divide the
modules differently with the same seed.

### Getting the data

```bash
python src/download_data.py
```

This downloads the dataset archive from GitHub and extracts the images and
`labels.csv` into `data/elpv/`. No login is needed. The script always downloads
commit 5384058, the version used here, so later changes to the dataset cannot
change the results.

## Repository layout

```
app.py                 Streamlit dashboard (real-time inference)
requirements.txt       Python packages
src/common.py          paths, transforms and dataset class
src/download_data.py   downloads the ELPV dataset
src/prepare_data.py    binary labels, split by module, dataset figures
src/split_check.py     checks that no module is in more than one set
src/make_examples.py   picks unseen test cells for the dashboard examples and video
src/models.py          Custom CNN, MobileNetV2 and ResNet50 definitions
src/train.py           training with validation and early stopping
src/evaluate.py        test set metrics, confusion matrices, ROC curves
src/error_analysis.py  test accuracy by module type and defect probability,
                       figure with correct and wrong predictions
src/cross_validate.py  5-fold cross-validation with whole modules kept together
src/reliability.py     confidence intervals and threshold check
src/gradcam.py         Grad-CAM heat maps (used by the dashboard and the report)
notebooks/             Google Colab notebook for training and testing, and two
                       saved Colab runs (random split and module split)
tests/                 automated checks for the split, models and dashboard
models/                trained weights (.pt) for the three models
results/               metrics tables, reports and figures
results/random_split/  results of the first random split, kept for comparison
logs/                  training and evaluation logs
examples/              unseen test cells and a sample video for the dashboard
.streamlit/config.toml dashboard theme
data/splits.csv        saved train / validation / test split and folds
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
choose a GPU under Runtime > Change runtime type and run the cells in order. It
clones this repository, so no upload is needed. Do
not install `requirements.txt` there, because it would replace the GPU version of
PyTorch with the CPU version.

### Local computer

Full pipeline:

```bash
python src/download_data.py
python src/prepare_data.py
python src/make_examples.py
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
python src/split_check.py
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

- check one cell from an uploaded file, a camera photo or an unseen example, and
  get the predicted class, confidence, defect probability and inference time,
- see a Grad-CAM heat map that shows which part of the cell drove the score,
- compare the prediction with the expert label for the example cells,
- inspect many images at once in the batch tab and download the results,
- run a video like a production line, where every checked frame gets a new
  prediction and the running reject count and speed are shown,
- change the model and the decision threshold from the sidebar,
- view the test set metrics of all three models.

Files that cannot be opened are refused with a message. Images that are in
colour, not square, too small or blank are also stopped, because the models only
learned from grayscale EL images of single cells.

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
