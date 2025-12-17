"""
consolidated_data.py - Prepares face images for model training
Steps:
1. Loads face images from a flat directory
2. Preprocesses (grayscale, resize, equalize hist)
3. Assigns labels based on filenames
4. Saves processed data as serialized files
"""

import os
import cv2
import numpy as np
import pickle
import random
from sklearn.preprocessing import LabelEncoder

def validate_dir_structure(data_dir):
    """Ensure dataset directory exists and contains images"""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory {data_dir} not found")
    if not os.listdir(data_dir):
        raise ValueError(f"Dataset directory {data_dir} is empty")
    return True

def load_and_preprocess_images(data_dir, target_size=(100, 100)):
    """
    Returns:
    - images: List of preprocessed face images (numpy arrays)
    - labels: List of corresponding labels (str)
    """
    images = []
    labels = []
    
    for img_file in os.listdir(data_dir):
        img_path = os.path.join(data_dir, img_file)
        try:
            # Load and preprocess
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Could not read {img_path}")
                continue
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            equalized = cv2.equalizeHist(gray)
            resized = cv2.resize(equalized, target_size)
            
            images.append(resized)
            # Use the filename (without extension) as the label
            label = os.path.splitext(img_file)[0]  # Get filename without extension
            labels.append(label)
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
    
    return np.array(images), np.array(labels)

def encode_labels(labels):
    """Convert string labels to numeric encodings"""
    le = LabelEncoder()
    encoded = le.fit_transform(labels)
    return encoded, le

def save_data(images, labels, label_encoder, output_dir="data"):
    """Serialize processed data"""
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        with open(os.path.join(output_dir, "images.p"), "wb") as f:
            pickle.dump(images, f)
        with open(os.path.join(output_dir, "labels.p"), "wb") as f:
            pickle.dump(labels, f)
        with open(os.path.join(output_dir, "label_encoder.pickle"), "wb") as f:
            pickle.dump(label_encoder, f)
    except Exception as e:
        print(f"Error saving data: {str(e)}")
        raise

def display_sample(images, labels, label_encoder, n=5):
    """Show random samples with their labels"""
    indices = random.sample(range(len(images)), min(n, len(images)))
    for idx in indices:
        label = label_encoder.inverse_transform([labels[idx]])[0]
        cv2.imshow(f"Sample: {label}", images[idx])
        cv2.waitKey(1000)
        cv2.destroyAllWindows()

def main():
    # Configuration
    DATASET_DIR = "C:/Users/biswo/OneDrive/Desktop/SPYDER/SPYDER/Images"  # Update this path
    OUTPUT_DIR = "data"
    TARGET_SIZE = (100, 100)  # Match your model's expected input shape
    
    try:
        # Validate input
        validate_dir_structure(DATASET_DIR)
        
        # Process images
        print("[INFO] Loading and preprocessing images...")
        images, str_labels = load_and_preprocess_images(DATASET_DIR, TARGET_SIZE)
        
        # Encode labels
        labels, label_encoder = encode_labels(str_labels)
        
        # Save processed data
        print("[INFO] Saving processed data...")
        save_data(images, labels, label_encoder, OUTPUT_DIR)
        
        # Display verification
        print("[INFO] Displaying sample images...")
        display_sample(images, labels, label_encoder)
        
        print(f"[SUCCESS] Processed {len(images)} images and saved to {OUTPUT_DIR}")
    
    except Exception as e:
        print(f"[ERROR] Processing failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
