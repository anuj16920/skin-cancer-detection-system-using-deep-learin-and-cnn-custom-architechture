# 🚀 Quick Start Guide - Skin Cancer Classifier

## Your Model is Ready! ✅

The model has been trained and saved in `models/best_model.h5`

---

## 🎯 How to Use the Project

### Option 1: GUI Application (Easiest!)

**Run the graphical interface:**
```bash
python predict_gui.py
```

**What it does:**
- Opens a window with a clean interface
- Click "Select Image" to browse and pick an image
- Click "Predict" to get the result
- Shows: Benign (Green) or Malignant (Red) with confidence %

---

### Option 2: Command Line

**Test a single image:**
```bash
python predict_single.py --image ISBI2016_ISIC_Part3_Training_Data/ISIC_0000000.jpg --use_focal
```

**Replace the image path with any image you want to test**

---

## 📁 Project Structure

```
skin_cancer_project/
├── data/                          # Training data (organized)
│   ├── benign/                    # Benign images
│   └── malignant/                 # Malignant images
│
├── models/                        # Trained models
│   └── best_model.h5             # ✅ Your trained model
│
├── outputs/                       # Training results
│   ├── confusion_matrix.png      # Performance visualization
│   ├── roc_curve.png             # ROC curve
│   ├── training_history.png      # Training progress
│   └── classification_report.txt # Detailed metrics
│
├── ISBI2016_ISIC_Part3_Training_Data/  # Original dataset
│
├── src/                           # Source code
│   ├── model.py                  # Model architecture
│   ├── train.py                  # Training script
│   ├── data_loader.py            # Data processing
│   └── evaluate.py               # Evaluation
│
├── predict_gui.py                # 🎨 GUI application
├── predict_single.py             # 💻 CLI prediction
└── START_HERE.md                 # 📖 This file
```

---

## 🔄 Re-train the Model (Optional)

If you want to train again with different settings:

```bash
# Train for 30 epochs with Focal Loss
python src/train.py --data_dir data --epochs 30 --batch_size 32 --lr 1e-4 --use_focal --seed 42

# Train with different batch size
python src/train.py --data_dir data --epochs 30 --batch_size 16 --lr 1e-4 --use_focal

# Train without Focal Loss (use standard Binary Cross-Entropy)
python src/train.py --data_dir data --epochs 30 --batch_size 32 --lr 1e-4
```

---

## 📊 View Training Results

Check the `outputs/` folder for:
- **confusion_matrix.png** - See how well the model performs
- **roc_curve.png** - ROC curve with AUC score
- **training_history.png** - Loss and accuracy over epochs
- **classification_report.txt** - Precision, recall, F1 scores

---

## 🎯 Quick Test Examples

### Test with GUI:
```bash
python predict_gui.py
```
Then click "Select Image" and choose any image from:
- `ISBI2016_ISIC_Part3_Training_Data/` folder
- Or any other skin lesion image you have

### Test with Command Line:
```bash
# Test image 1
python predict_single.py --image ISBI2016_ISIC_Part3_Training_Data/ISIC_0000000.jpg --use_focal

# Test image 2
python predict_single.py --image ISBI2016_ISIC_Part3_Training_Data/ISIC_0000001.jpg --use_focal

# Test your own image
python predict_single.py --image path/to/your/image.jpg --use_focal
```

---

## ⚙️ Model Details

- **Architecture:** EfficientNetB0 (Transfer Learning)
- **Total Parameters:** 4.4M (only 363K trainable)
- **Input Size:** 224x224 RGB images
- **Output:** Binary classification (Benign vs Malignant)
- **Loss Function:** Focal Loss (handles class imbalance)
- **Training Data:** 900 images (540 benign, 360 malignant)

---

## 🐛 Troubleshooting

### "Model not found" error
- Make sure `models/best_model.h5` exists
- If not, run training again

### "Module not found" error
```bash
pip install -r requirements.txt
```

### GUI doesn't open
- Make sure you have tkinter installed (comes with Python by default)
- On Linux: `sudo apt-get install python3-tk`

---

## 📝 Notes

⚠️ **Important:** This model was trained with randomly labeled data for demonstration purposes. For real medical use, you need:
1. Properly labeled medical data
2. Validation by medical professionals
3. Regulatory approval

---

## 🎉 You're All Set!

Just run:
```bash
python predict_gui.py
```

And start testing images! 🚀
