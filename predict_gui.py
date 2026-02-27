"""
predict_gui.py
--------------
GUI application to select and predict skin cancer from images.

Usage:
    python predict_gui.py
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.model import build_model


class SkinCancerPredictor:
    def __init__(self, root):
        self.root = root
        self.root.title("Skin Cancer Classifier")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        self.model = None
        self.model_path = "models/best_model.h5"
        self.current_image_path = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Title
        title = tk.Label(
            self.root,
            text="Skin Cancer Classification",
            font=("Arial", 24, "bold"),
            bg='#f0f0f0',
            fg='#333'
        )
        title.pack(pady=20)
        
        # Image display area
        self.image_frame = tk.Frame(self.root, bg='white', width=400, height=400)
        self.image_frame.pack(pady=10)
        self.image_frame.pack_propagate(False)
        
        self.image_label = tk.Label(
            self.image_frame,
            text="No image selected",
            bg='white',
            fg='#999',
            font=("Arial", 14)
        )
        self.image_label.pack(expand=True)
        
        # Buttons frame
        button_frame = tk.Frame(self.root, bg='#f0f0f0')
        button_frame.pack(pady=20)
        
        # Select Image button
        self.select_btn = tk.Button(
            button_frame,
            text="Select Image",
            command=self.select_image,
            font=("Arial", 14),
            bg='#4CAF50',
            fg='white',
            padx=20,
            pady=10,
            cursor='hand2'
        )
        self.select_btn.pack(side=tk.LEFT, padx=10)
        
        # Predict button
        self.predict_btn = tk.Button(
            button_frame,
            text="Predict",
            command=self.predict,
            font=("Arial", 14),
            bg='#2196F3',
            fg='white',
            padx=20,
            pady=10,
            cursor='hand2',
            state=tk.DISABLED
        )
        self.predict_btn.pack(side=tk.LEFT, padx=10)
        
        # Result display
        self.result_frame = tk.Frame(self.root, bg='#f0f0f0')
        self.result_frame.pack(pady=10)
        
        self.result_label = tk.Label(
            self.result_frame,
            text="",
            font=("Arial", 16, "bold"),
            bg='#f0f0f0'
        )
        self.result_label.pack()
        
        self.confidence_label = tk.Label(
            self.result_frame,
            text="",
            font=("Arial", 12),
            bg='#f0f0f0',
            fg='#666'
        )
        self.confidence_label.pack()
        
        # Status bar
        self.status_label = tk.Label(
            self.root,
            text="Ready. Please select an image.",
            font=("Arial", 10),
            bg='#e0e0e0',
            fg='#666',
            anchor='w',
            padx=10
        )
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
        
    def select_image(self):
        """Open file dialog to select an image."""
        file_path = filedialog.askopenfilename(
            title="Select Skin Lesion Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)
            self.predict_btn.config(state=tk.NORMAL)
            self.result_label.config(text="")
            self.confidence_label.config(text="")
            self.status_label.config(text=f"Image loaded: {os.path.basename(file_path)}")
    
    def display_image(self, image_path):
        """Display the selected image."""
        try:
            # Load and resize image for display
            img = Image.open(image_path)
            img = img.convert('RGB')
            
            # Resize to fit display area while maintaining aspect ratio
            img.thumbnail((380, 380), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(img)
            
            # Update label
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image:\n{str(e)}")
    
    def load_model(self):
        """Load the trained model."""
        if self.model is not None:
            return True
            
        if not os.path.exists(self.model_path):
            messagebox.showerror(
                "Model Not Found",
                f"Model file not found: {self.model_path}\n\n"
                "Please ensure training is complete and the model is saved."
            )
            return False
        
        try:
            self.status_label.config(text="Loading model...")
            self.root.update()
            
            # Build model architecture
            self.model = build_model(
                img_size=224,
                dropout_1=0.5,
                dropout_2=0.3,
                use_focal=True,
                learning_rate=1e-4,
                freeze_base=False,
            )
            
            # Load weights
            self.model.load_weights(self.model_path)
            
            self.status_label.config(text="Model loaded successfully!")
            return True
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{str(e)}")
            self.status_label.config(text="Error loading model")
            return False
    
    def preprocess_image(self, image_path):
        """Preprocess image for prediction."""
        img = Image.open(image_path)
        img = img.convert('RGB')
        img = img.resize((224, 224))
        
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self):
        """Make prediction on the selected image."""
        if not self.current_image_path:
            messagebox.showwarning("No Image", "Please select an image first.")
            return
        
        # Load model if not already loaded
        if not self.load_model():
            return
        
        try:
            self.status_label.config(text="Making prediction...")
            self.root.update()
            
            # Preprocess image
            img = self.preprocess_image(self.current_image_path)
            
            # Make prediction
            prediction = self.model.predict(img, verbose=0)
            probability = prediction[0][0]
            
            # Interpret result
            if probability > 0.5:
                class_name = "MALIGNANT"
                confidence = probability * 100
                color = '#f44336'  # Red
            else:
                class_name = "BENIGN"
                confidence = (1 - probability) * 100
                color = '#4CAF50'  # Green
            
            # Display result
            self.result_label.config(
                text=f"Prediction: {class_name}",
                fg=color
            )
            self.confidence_label.config(
                text=f"Confidence: {confidence:.2f}%"
            )
            
            self.status_label.config(
                text=f"Prediction complete: {class_name} ({confidence:.2f}%)"
            )
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{str(e)}")
            self.status_label.config(text="Prediction failed")


def main():
    root = tk.Tk()
    app = SkinCancerPredictor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
