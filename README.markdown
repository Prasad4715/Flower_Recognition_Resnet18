<div align="center">

# 🌸 Flower Recognition using ResNet-18

**Deep Learning · Computer Vision · Transfer Learning**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![ResNet18](https://img.shields.io/badge/ResNet-18-0891B2?style=for-the-badge)
![Gradio](https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

An image classification system that recognizes five flower categories using a pretrained ResNet-18 architecture and an interactive Gradio interface.

![Images](https://img.shields.io/badge/Dataset-2%2C575_Images-blue)
![Classes](https://img.shields.io/badge/Classes-5-orange)
![Accuracy](https://img.shields.io/badge/Peak_Validation_Accuracy-89.71%25-success)

[Open in Google Colab](https://colab.research.google.com/github/Prasad4715/Flower_Recognition_Resnet18/blob/master/Lab4%20Flower%20Recogition.ipynb) | [Dataset](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)

</div>

---

## Project Overview

Flower Recognition is a deep learning-based image classification project developed using PyTorch and transfer learning. The system adapts a pretrained ResNet-18 model to identify five different flower categories from uploaded images.

The project covers image preprocessing, model customization, training, validation, checkpoint management and interactive inference through Gradio.

## Key Features

- ResNet-18 pretrained on ImageNet.
- Five-class flower image classification.
- Image preprocessing and normalization.
- Custom classification head with dropout.
- Adaptive learning rate scheduling.
- Early stopping and best-model checkpointing.
- GPU and CPU support.
- Interactive Gradio prediction interface.
- Predicted class, confidence score and class-wise probabilities.

## Supported Flower Categories

| Class ID | Flower |
|---|---|
| 0 | Daisy |
| 1 | Dandelion |
| 2 | Rose |
| 3 | Sunflower |
| 4 | Tulip |

## Model Architecture

```mermaid
flowchart TD
    A[Input Flower Image] --> B[Resize to 224 x 224]
    B --> C[Tensor Conversion and Normalization]
    C --> D[Pretrained ResNet-18]
    D --> E[512-Dimensional Feature Vector]
    E --> F[Dropout 0.5]
    F --> G[Fully Connected Layer]
    G --> H[Five Class Logits]
    H --> I[Softmax During Inference]
    I --> J[Predicted Flower and Confidence]
```

The original ResNet-18 classification layer is replaced with a custom classification head containing a dropout layer and a fully connected layer with five output units.

## Dataset

**Source:** [Flowers Recognition — Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)

The recorded training run used 2,575 images organized into five flower categories.

| Dataset split | Images | Percentage |
|---|---:|---:|
| Training | 2,060 | 80% |
| Validation | 515 | 20% |
| Total | 2,575 | 100% |

Expected dataset structure:

```text
flowers/
├── daisy/
├── dandelion/
├── rose/
├── sunflower/
└── tulip/
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| PyTorch | Model training and inference |
| Torchvision | Pretrained architecture and image transformations |
| ResNet-18 | Feature extraction and classification |
| NumPy | Numerical operations |
| Matplotlib | Visualization utilities |
| Pillow | Image processing |
| Gradio | Interactive prediction interface |
| Google Colab | GPU-enabled development environment |

## Training Configuration

| Parameter | Configuration |
|---|---|
| Architecture | ResNet-18 |
| Pretrained weights | ImageNet |
| Input dimensions | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Dropout | 0.5 |
| Learning rate scheduler | ReduceLROnPlateau |
| Early stopping patience | 5 |
| Current notebook epoch setting | 5 |

## Model Performance

The following results are taken from the historical 20-epoch training outputs preserved in the notebook.

| Metric | Recorded result |
|---|---:|
| Highest validation accuracy | 89.71% |
| Lowest validation loss | 0.3390 |
| Final training accuracy | 100.00% |
| Final validation accuracy | 88.74% |
| Best-loss checkpoint epoch | 15 |
| Validation accuracy at best-loss epoch | 89.32% |

### Selected Training Results

| Epoch | Training Accuracy | Validation Accuracy | Validation Loss |
|---:|---:|---:|---:|
| 1 | 69.66% | 67.38% | 1.4087 |
| 5 | 89.61% | 84.08% | 0.4377 |
| 10 | 98.11% | 88.16% | 0.3768 |
| 14 | 99.90% | 89.71% | 0.3565 |
| 15 | 99.81% | 89.32% | 0.3390 |
| 20 | 100.00% | 88.74% | 0.3536 |

These are historical validation results, not independently measured test-set accuracy. The current notebook uses a different epoch setting, and its results may vary when rerun.

## Prediction Workflow

```mermaid
flowchart LR
    A[Upload Image] --> B[Preprocessing]
    B --> C[Trained ResNet-18]
    C --> D[Softmax Probabilities]
    D --> E[Predicted Class]
    D --> F[Confidence Score]
    D --> G[Class-wise Probabilities]
```

## Interactive Gradio Interface

The Gradio interface allows users to upload a flower image and receive:

- Predicted flower category.
- Model confidence score.
- Probability distribution across all five classes.

The interface is launched from the Google Colab notebook. No permanent hosted application is currently documented.

## Repository Structure

```text
Flower_Recognition_Resnet18/
├── Lab4 Flower Recogition.ipynb
├── best_flower_model.pth
├── requirements.txt
└── README.markdown
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Prasad4715/Flower_Recognition_Resnet18.git
cd Flower_Recognition_Resnet18
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Open the notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Prasad4715/Flower_Recognition_Resnet18/blob/master/Lab4%20Flower%20Recogition.ipynb)

### 4. Prepare the dataset

Download the dataset from Kaggle and upload it to Google Drive.

Update the dataset path in the notebook:

```python
dataset_path = "/content/drive/MyDrive/Flowers/flowers"
```

### 5. Enable GPU acceleration

In Google Colab, select:

Runtime → Change runtime type → GPU

### 6. Train and evaluate the model

Execute the notebook cells sequentially to initialize the model, train it, evaluate validation performance and save the best checkpoint.

### 7. Run interactive predictions

Execute the final Gradio cell to launch the prediction interface and upload a flower image.

## Model Checkpoint

The project includes a PyTorch model checkpoint named `best_flower_model.pth`.

The notebook saves and loads model weights using the following Google Drive path:

```text
/content/drive/MyDrive/best_flower_model.pth
```

To reuse existing weights, place the checkpoint at this location or update the notebook's checkpoint path.

## Engineering Concepts

This project demonstrates practical implementation of:

- Convolutional neural networks.
- Residual learning.
- Transfer learning.
- Image preprocessing.
- Dropout regularization.
- Learning rate scheduling.
- Early stopping.
- Model checkpointing.
- Softmax-based image classification.
- Interactive model inference.

## Known Limitations

- The historical training results indicate overfitting.
- Training and validation subsets currently share an underlying dataset transform, which overwrites the intended training augmentation.
- The current notebook epoch setting differs from the saved historical training run.
- Independent test-set evaluation and class-wise performance metrics are not yet available.
- Some PyTorch and Torchvision arguments require modernization for newer library versions.

## Future Improvements

- Correct training and validation transformation handling.
- Introduce reproducible dataset splitting.
- Add confusion matrix and classification reports.
- Evaluate precision, recall and F1-score.
- Compare alternative pretrained architectures.
- Separate training and inference into reusable modules.
- Deploy a standalone prediction application.

## Author

**Prasad Tribhuvan**

Artificial Intelligence & Data Science

[GitHub](https://github.com/Prasad4715) | [LinkedIn](https://www.linkedin.com/in/prasad-tribhuvan-96a664234/)

---

<div align="center">

Developed using PyTorch, Transfer Learning and Computer Vision.

</div>
