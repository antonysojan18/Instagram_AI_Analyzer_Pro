import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# --- SETTINGS ---
FRAME_PATH = r'D:\Instagram_Deepfake_Detection\processed_frames'
MODEL_PATH = 'instagram_deepfake_detector_v2.h5'
IMG_SIZE = (224, 224)
SEQ_LENGTH = 20

# 1. Load the Model
model = load_model(MODEL_PATH)

# 2. Load Data for Evaluation
def load_eval_data():
    X, y_true = [], []
    categories = {'AI': 0, 'Real': 1}
    
    for label_name, label_val in categories.items():
        folder = os.path.join(FRAME_PATH, label_name)
        images = sorted(os.listdir(folder))
        
        for i in range(0, len(images), SEQ_LENGTH):
            seq = images[i:i+SEQ_LENGTH]
            if len(seq) < SEQ_LENGTH: continue
            
            frames = [img_to_array(load_img(os.path.join(folder, f), target_size=IMG_SIZE)) / 255.0 for f in seq]
            X.append(frames)
            y_true.append(label_val)
            
    return np.array(X), np.array(y_true)

print("Loading data for evaluation...")
X_test, y_true = load_eval_data()

# 3. Get Predictions
print("Generating predictions...")
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs > 0.62).astype(int).flatten() # Mathematical threshold: AI confidence < 38% -> Real

# 4. Create Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
categories = ['AI Generated', 'Real Video']

# 5. Plotting
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix: Instagram Deepfake Detector')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')

# Save the chart for your project report
plt.savefig('confusion_matrix.png')
print("✅ Confusion Matrix saved as 'confusion_matrix.png'")

# 6. Print detailed stats
print("\n--- Detailed Classification Report ---")
print(classification_report(y_true, y_pred, target_names=categories))
plt.show()