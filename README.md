# Project Overview

This project presents a deep learning-based approach for detecting urban
land cover changes from bi-temporal satellite imagery using a Siamese
Attention U-Net (Siamese AUNet). The model identifies changed and
unchanged regions between satellite image pairs and generates accurate
binary change maps for urban expansion monitoring.

# Features

- Siamese encoder architecture with shared weights

- Attention-based feature extraction

- Atrous Spatial Pyramid Pooling (ASPP)

- U-Net decoder for pixel-level prediction

- Binary change map generation

- Ground Truth comparison (TP, FP, FN, TN)

- Performance metrics visualization

- Interactive Streamlit web application

- Downloadable change maps and overlays

# Dataset

**LEVIR-CD Dataset**

The LEVIR-CD dataset is a large-scale benchmark dataset for building and
urban change detection using high-resolution remote sensing imagery.

## Dataset Structure {#dataset-structure .unnumbered}

    data/
    └── LEVIR/
        ├── train/
        ├── val/
        └── test/

# Model Architecture

The proposed Siamese AUNet consists of:

- Siamese Encoder with shared weights

- Position Attention Module (PAM)

- Channel Attention Module (CAM)

- Atrous Spatial Pyramid Pooling (ASPP)

- Feature Aggregation Module (FAM)

- U-Net Decoder

- Sigmoid Output Layer

<!-- -->

    Image A ── Encoder ──┐
                         ├── Feature Fusion
    Image B ── Encoder ──┘
               ↓
          Attention Blocks
               ↓
                ASPP
               ↓
              Decoder
               ↓
          Change Map

# Project Structure

    urban-land-cover-change-detection/
    │
    ├── train.py
    ├── test.py
    ├── evaluate.py
    ├── interface_app.py
    ├── siamese_aunet.py
    ├── siamese_aunet.ipynb
    │
    ├── models/
    │   └── checkpoints/
    │       └── optimal_threshold.txt
    │
    ├── outputs/
    │   ├── training_curves.png
    │   └── evaluation/
    │
    ├── utils/
    │
    └── README.md

# Installation

Clone the repository:

    git clone https://github.com/Karthik-2315/urban-land-cover-change-detection.git
    cd urban-land-cover-change-detection

Install dependencies:

    pip install torch torchvision numpy matplotlib
    pip install opencv-python streamlit

# Training

Run:

    python train.py

# Testing

Run:

    python test.py

# Evaluation

Run:

    python evaluate.py

# Streamlit Application

Launch the web application:

    streamlit run interface_app.py --theme.base="light"

# Performance Metrics

::: center
  **Metric**        **Score**
  ---------------- -----------
  Pixel Accuracy     98.20%
  Precision          0.8308
  Recall             0.8134
  F1 Score           0.8220
  Dice Score         0.8220
  IoU Score          0.6978
:::

# Model Checkpoints

Due to GitHub file size limitations, pretrained model weights are not
included in this repository.

## Download Checkpoint {#download-checkpoint .unnumbered}

- [best_model_v4.pth](https://drive.google.com/file/d/19cOUxWEXJpWjEs1mzv6LHSaGgY9jgx4C/view?usp=sharing)

Place the downloaded file in:

    models/checkpoints/

Required files:

    models/checkpoints/
    ├── best_model_v4.pth
    └── optimal_threshold.txt

# Outputs

The system generates:

- Binary Change Maps

- Overlay Visualizations

- Evaluation Results

- Probability Heatmaps

- Training Curves

- Ground Truth Comparison Maps

# Future Work

- Transformer-based change detection

- Multi-class land cover classification

- Sentinel-2 and Landsat deployment

- Real-time change monitoring

# Authors

- Simhadri Venkata Karthik

- Vaishnavi Reddy Vaka
git status