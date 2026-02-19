# ROI-Focused Medical CNN for Chest X-Ray & OCT

This project implements a Region of Interest (ROI) based approach using Superpixels (SLIC) for medical image classification, specifically targeting Chest X-Rays and Optical Coherence Tomography (OCT) images. By focusing the CNN on relevant anatomical regions, we aim to improve both diagnostic accuracy and interpretability.

## ✨ Features
- **ROI Selection**: Uses SLIC superpixels and saliency/entropy-based scoring to highlight critical regions.
- **Deep Learning Models**: Support for ResNet18 and MobileNetV2.
- **Modular Pipeline**: Clean separation of dataset handling, model definitions, and training logic.

## 📁 Project Structure
- `src/`: Core logic
  - `dataset.py`: ROI-integrated Dataset loader.
  - `model.py`: CNN model definitions.
  - `utils.py`: Superpixel and ROI scoring logic.
  - `train.py`: Training script.
- `data/`: Placeholder for datasets (e.g., OCT2017).
- `results/`: Output models and training metrics.

## 🚀 Getting Started
1. Clone the repository.
2. Place your dataset in `data/OCT2017/`.
3. Run the training script:
   ```bash
   python src/train.py
   ```

## 🛠️ Requirements
- `torch`, `torchvision`
- `numpy`, `opencv-python`
- `scikit-image`, `tqdm`
- `matplotlib`, `scikit-learn`
