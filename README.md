# MultiClassOcularDisease
# 🔬 Multi-Class Ocular Disease Classification
### CLIP + ViT with Adaptive Cross-Modal Fusion Module (ACFM)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

This project tackles multi-class ocular disease classification by combining the strengths of two powerful vision-language and vision transformer models — **CLIP** and **ViT** — through a custom-designed **Adaptive Cross-Modal Fusion Module (ACFM)**. The goal is to accurately classify retinal and eye images across six disease categories, with full explainability analysis.

The work is built upon and extends the original Kaggle notebook by **[alihassanml](https://www.kaggle.com/code/alihassanml/multi-class-ocular-disease/notebook)**, with architectural modifications and added experimental components.

---

## 🏥 Disease Classes

| Class | Description |
|---|---|
| `cataract` | Clouding of the eye's natural lens |
| `conjunctivitis` | Inflammation of the conjunctiva |
| `diabetic_retinopathy` | Retinal damage due to diabetes |
| `glaucoma` | Optic nerve damage from elevated pressure |
| `normal` | Healthy eye with no disease |
| `uveitis` | Inflammation of the uveal tract |

---

## 🧠 Architecture

```
Input Image
    │
    ├──► CLIP Processor (openai/clip-vit-base-patch32)  ──► CLIP Embeddings (512-dim)
    │                                                               │
    └──► ViT Processor  (google/vit-base-patch16-224)   ──►  ViT Embeddings (768-dim)
                                                                    │
                                            ┌───────────────────────┘
                                            │
                                   ┌────────▼─────────┐
                                   │       ACFM        │
                                   │ (Adaptive Cross-  │
                                   │  Modal Fusion)    │
                                   └────────┬─────────┘
                                            │
                                   Fused Representation
                                            │
                                   ┌────────▼─────────┐
                                   │    Classifier     │
                                   └────────┬─────────┘
                                            │
                                   6-Class Prediction
```

**Key innovation — the ACFM** learns soft attention weights over the CLIP and ViT embedding streams, dynamically balancing each modality's contribution depending on the input image, rather than using a fixed concatenation or average.

---

## 📊 Baseline Comparisons

The notebook benchmarks the ACFM model against a range of classical and deep learning baselines:

| Model | Type |
|---|---|
| SVM | Classical ML (on CLIP/ViT features) |
| Random Forest | Classical ML (on CLIP/ViT features) |
| XGBoost | Gradient Boosting |
| DenseNet-121 | CNN Baseline |
| DenseNet-169 | CNN Baseline |
| **ACFM (Ours)** | **Dual-stream Transformer Fusion** |

---

## 📁 Project Structure

```
├── notebook.ipynb              # Main experiment notebook
├── model_comparison.png        # Bar chart comparing all models
├── confusion_matrix.png        # Confusion matrix (raw counts)
├── confusion_matrix_normalized.png
├── roc_curves.png              # One-vs-rest ROC curves per class
├── precision_recall_curves.png
├── tsne_embeddings.png         # t-SNE of fused ACFM embeddings
├── attention_weights_per_class.png  # XAI: ACFM attention per class
├── training_curves.png
├── class_distribution.png
├── sample_images_per_class.png
├── per_class_accuracy.png
└── model_comparison_table.csv
```

---

## ⚙️ Setup & Installation

```bash
pip install torch torchvision torchaudio \
            scipy matplotlib seaborn scikit-learn \
            xgboost transformers Pillow tqdm
```

**Pretrained models used (auto-downloaded via HuggingFace):**
- `openai/clip-vit-base-patch32`
- `google/vit-base-patch16-224`

---

## 🗂️ Dataset

The notebook uses the **Multi-Class Ocular Disease Image Dataset** available on Kaggle:

```
dataset/
├── train/
│   ├── cataract/
│   ├── conjunctivitis/
│   ├── diabetic_retinopathy/
│   ├── glaucoma/
│   ├── normal/
│   └── uveitis/
├── valid/
└── test/
```

> Update `DATA_DIR` in the notebook to point to your local dataset path if running outside Kaggle.

---

## 🔬 Explainability (XAI)

This project includes a **Confidence-Aware XAI (CA-XAI)** analysis that inspects the ACFM's learned attention weights per disease class. This reveals which visual modality (CLIP or ViT) the model relies on more heavily for each condition — providing a transparent, interpretable view into the fusion mechanism.

Visualizations generated:
- **t-SNE** of fused embeddings across the test set
- **Per-class ACFM attention weights** (CLIP vs. ViT contribution)

---

## 📈 Generated Visualizations

The notebook automatically saves 11 publication-ready figures:

- Class distribution (train/val/test)
- Sample images per class
- Training & validation curves
- Per-class accuracy
- Confusion matrices (raw + normalized)
- ROC curves (one-vs-rest, per class)
- Precision-recall curves
- Model comparison bar chart
- t-SNE embedding visualization
- ACFM attention weight analysis

---

## 🙏 Acknowledgements & Credits

This work is based on and extends the original notebook by:

**Ali Hassan** — [@alihassanml on Kaggle](https://www.kaggle.com/code/alihassanml/multi-class-ocular-disease/notebook)

His notebook laid the foundational pipeline for multi-class ocular disease classification using deep learning on this dataset. The architecture, ACFM fusion module, and additional experiments in this repository were built on top of his work with modifications and enhancements.

A huge thank you to Ali Hassan for sharing his work openly — it made this project possible. Please check out and upvote his original notebook on Kaggle. 🌟

---

## 📄 License

This project is released under the [MIT License](LICENSE). The original work by Ali Hassan retains its own terms as published on Kaggle.

---

> *Built for research and educational purposes in the domain of medical image classification and AI-assisted ophthalmology.*
