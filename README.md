# Brain Tumor MRI Classification (Transfer Learning)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-transfer_learning-EE4C2C?logo=pytorch&logoColor=white)
![Notebook](https://img.shields.io/badge/Jupyter-1_notebook-F37626?logo=jupyter&logoColor=white)

Four-class classification of brain MRI slices (`glioma`, `meningioma`, `pituitary`, `notumor`) with a pretrained ResNet18, comparing two transfer-learning strategies: feature extraction (frozen backbone) and fine-tuning (last residual block unfrozen at a lower learning rate).

> **Educational project, not for clinical use.** Nothing here is a diagnostic tool or has been validated on patient data.

## Highlights

- **Two strategies, one pipeline:** ResNet18 (ImageNet weights) with a new dropout + linear head, trained as (A) head only and (B) `layer4` + head with discriminative learning rates (1e-5 backbone, 1e-3 head).
- **Held-out test set:** model selection uses a stratified 85/15 train/validation split of `Training/`; the provided `Testing/` folder is evaluated once at the end.
- **Evaluation beyond accuracy:** per-class precision/recall/F1, confusion matrices, per-class recall, one-vs-rest ROC curves and a misclassified-image error analysis.
- **Early stopping** on validation loss (patience 3, up to 15 epochs).

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle): 7,023 grayscale MRI slices, pre-split into `Training/` (5,712 images) and `Testing/` (1,311 images) with one subfolder per class. The data is **not included in this repo**.

## Results

**The saved notebook has no recorded outputs**, so this repo reports no metrics. Run the notebook to produce the training curves, test accuracy and macro F1, confusion matrix and ROC curves. Results will vary slightly between runs (random initialisation, augmentation, split). The notebook's write-up section is a guide to what to check after running, not a set of findings.

## Approach

1. EDA: class counts, sample images, image size and colour-mode check.
2. Preprocessing: grayscale to 3 channels, resize to 224x224, ImageNet normalisation; training-only augmentation (random horizontal flip, rotation up to 10 degrees).
3. Models: ResNet18 with a new 4-way head, as feature extraction or fine-tuning.
4. Selection by best validation accuracy, then a single evaluation on the test set.

## Project structure

```
brain-tumor-mri-transfer-learning/
├── brain_tumor_mri_transfer_learning.ipynb
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Mark-be4o/brain-tumor-mri-transfer-learning.git
cd brain-tumor-mri-transfer-learning
pip install -r requirements.txt
jupyter notebook
```

**Data.** The notebook downloads the dataset with `kagglehub`, which needs a free Kaggle account and API credentials. Alternatively, download and unzip it yourself and set `DATA_ROOT` in the data-acquisition cell to the folder containing `Training/` and `Testing/`. A GPU (CUDA or Apple MPS) is used if available; CPU works but is slow.

## Limitations and next steps

- The validation split is random over images; if slices from the same patient appear in both splits, validation scores can be optimistic. The dataset has no patient IDs to split on.
- No cross-validation or repeated runs, so run-to-run variance is not quantified.
- Class imbalance is not handled explicitly; try class-weighted loss or oversampling.
- Try stronger backbones (EfficientNet, ViT) and separate tumor-type classification from tumor vs. no-tumor detection.

## License

MIT, see [LICENSE](LICENSE).

## Author

Mark Ayman · [GitHub](https://github.com/Mark-be4o)
