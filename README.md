# Skin Cancer Detection System using Deep Learning and CNN

A production-ready skin cancer classification system using EfficientNetB0 transfer learning to distinguish between benign and malignant skin lesions.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🎯 Features

- **Deep Learning Model**: EfficientNetB0 with custom classification head
- **Transfer Learning**: Leverages ImageNet pre-trained weights
- **Focal Loss**: Handles class imbalance effectively
- **GUI Application**: Easy-to-use graphical interface for predictions
- **CLI Support**: Command-line interface for batch processing
- **Comprehensive Evaluation**: Confusion matrix, ROC curves, and detailed metrics

## 📊 Model Architecture

```
Input (224×224×3)
    ↓
EfficientNetB0 (pretrained, frozen)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization
    ↓
Dense(256, relu) + Dropout(0.5)
    ↓
Dense(128, relu) + Dropout(0.3)
    ↓
Dense(1, sigmoid) → P(malignant)
```

**Model Stats:**
- Total Parameters: 4,415,652
- Trainable Parameters: 363,521
- Non-trainable Parameters: 4,052,131

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/anuj16920/skin-cancer-detection-system-using-deep-learin-and-cnn-custom-architechture.git
cd skin-cancer-detection-system-using-deep-learin-and-cnn-custom-architechture
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare Your Dataset

Organize your images into the following structure:

```
data/
├── benign/      # Benign skin lesion images
└── malignant/   # Malignant skin lesion images
```

### 4. Train the Model

```bash
python src/train.py --data_dir data --epochs 30 --batch_size 32 --lr 1e-4 --use_focal --seed 42
```

### 5. Run Predictions

**GUI Application (Recommended):**
```bash
python predict_gui.py
```

**Command Line:**
```bash
python predict_single.py --image path/to/image.jpg --use_focal
```

## 📁 Project Structure

```
skin_cancer_project/
│
├── data/                          # Training data
│   ├── benign/                    # Benign images
│   └── malignant/                 # Malignant images
│
├── models/                        # Saved model checkpoints
│   └── best_model.h5             # Trained model weights
│
├── outputs/                       # Evaluation results
│   ├── confusion_matrix.png      # Performance visualization
│   ├── roc_curve.png             # ROC curve
│   ├── training_history.png      # Training progress
│   └── classification_report.txt # Detailed metrics
│
├── src/                           # Source code
│   ├── __init__.py
│   ├── data_loader.py            # Dataset pipeline & augmentation
│   ├── model.py                  # Model architecture & custom loss
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation & visualization
│   └── utils.py                  # Utilities & callbacks
│
├── predict_gui.py                # GUI application
├── predict_single.py             # CLI prediction script
├── organize_data.py              # Data organization helper
├── requirements.txt              # Python dependencies
├── START_HERE.md                 # Quick start guide
└── README.md                     # This file
```

## 🎨 GUI Application

The GUI provides an intuitive interface for predictions:

1. Click "Select Image" to browse for an image
2. View the selected image in the preview
3. Click "Predict" to classify the lesion
4. Results show:
   - Classification (Benign/Malignant)
   - Confidence percentage
   - Color-coded output (Green=Benign, Red=Malignant)

## 🔧 Training Options

### Basic Training
```bash
python src/train.py --data_dir data --epochs 30 --batch_size 32
```

### With Focal Loss (Recommended for Imbalanced Data)
```bash
python src/train.py --data_dir data --epochs 30 --batch_size 32 --use_focal
```

### With Fine-tuning
```bash
python src/train.py --data_dir data --epochs 40 --batch_size 32 --use_focal --fine_tune --fine_tune_epochs 20
```

### All Available Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | `data` | Root data directory |
| `--output_dir` | `outputs` | Output directory for plots |
| `--model_dir` | `models` | Model checkpoint directory |
| `--epochs` | `50` | Number of training epochs |
| `--batch_size` | `32` | Mini-batch size |
| `--lr` | `1e-4` | Learning rate |
| `--use_focal` | `False` | Use Focal Loss |
| `--fine_tune` | `False` | Enable fine-tuning |
| `--fine_tune_epochs` | `20` | Fine-tuning epochs |
| `--seed` | `42` | Random seed |
| `--dropout1` | `0.5` | First dropout rate |
| `--dropout2` | `0.3` | Second dropout rate |

## 📈 Expected Results

With a properly labeled dataset (~1000+ images):

| Metric | Expected Value |
|--------|---------------|
| Accuracy | ≥ 85% |
| F1 Score | ≥ 0.82 |
| AUC | ≥ 0.90 |
| Precision | ≥ 0.80 |
| Recall | ≥ 0.80 |

## 🔬 Key Features

### Data Augmentation
- Random horizontal/vertical flips
- Random rotation (±20°)
- Random zoom (±15%)
- Random contrast adjustment (±20%)

### Class Imbalance Handling
- Class weights (automatic calculation)
- Focal Loss (optional, γ=2.0, α=0.25)

### Callbacks
- ModelCheckpoint (saves best model)
- ReduceLROnPlateau (adaptive learning rate)

### Evaluation Metrics
- Confusion Matrix
- ROC Curve with AUC
- Precision, Recall, F1-Score
- Training history plots

## 📊 Dataset

This project is designed to work with dermoscopic images. Recommended datasets:

- **ISIC 2019**: [ISIC Archive](https://challenge.isic-archive.com/)
- **HAM10000**: [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)

### Dataset Preparation

1. Download your chosen dataset
2. Organize images into `data/benign/` and `data/malignant/`
3. Ensure images are in `.jpg`, `.jpeg`, or `.png` format

## 🛠️ Requirements

- Python 3.8+
- TensorFlow 2.12+
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- OpenCV

See `requirements.txt` for complete list.

## 📝 Usage Examples

### Training
```bash
# Train with default settings
python src/train.py --data_dir data --epochs 30

# Train with Focal Loss and custom batch size
python src/train.py --data_dir data --epochs 30 --batch_size 16 --use_focal

# Train with fine-tuning
python src/train.py --data_dir data --epochs 40 --use_focal --fine_tune
```

### Prediction
```bash
# GUI
python predict_gui.py

# CLI - single image
python predict_single.py --image test_image.jpg --use_focal

# CLI - with custom model
python predict_single.py --image test_image.jpg --model models/best_model.h5 --use_focal
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## ⚠️ Disclaimer

This project is for educational and research purposes only. It should not be used as a substitute for professional medical diagnosis. Always consult qualified healthcare professionals for medical advice.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Anuj Sharma**
- GitHub: [@anuj16920](https://github.com/anuj16920)

## 🙏 Acknowledgments

- EfficientNet architecture by Google Research
- ISIC Archive for dermoscopic image datasets
- TensorFlow and Keras teams

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

⭐ If you find this project helpful, please consider giving it a star!
