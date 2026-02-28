import numpy as np
from tensorflow.keras.models import load_model
import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# --- SETTINGS ---
FRAME_PATH = r'D:\Instagram_Deepfake_Detection\processed_frames'
MODEL_PATH = 'instagram_deepfake_detector_v2.h5'
IMG_SIZE = (224, 224)
SEQ_LENGTH = 20

model = load_model(MODEL_PATH)

def get_data_accuracy(label_name, label_val):
    folder = os.path.join(FRAME_PATH, label_name)
    images = sorted(os.listdir(folder))
    X, y_true = [], []
    
    for i in range(0, len(images), SEQ_LENGTH):
        seq = images[i:i+SEQ_LENGTH]
        if len(seq) < SEQ_LENGTH: continue
        frames = [img_to_array(load_img(os.path.join(folder, f), target_size=IMG_SIZE)) / 255.0 for f in seq]
        X.append(frames)
        y_true.append(label_val)
    
    X = np.array(X)
    y_true = np.array(y_true)
    
    # Evaluate using the updated strict mathematical threshold
    predictions = model.predict(X, verbose=0)
    # ai_prob = 1.0 - predictions. If ai_prob < 0.38 -> Real (1), else -> AI (0)
    # Which means predictions > 0.62 -> Real (1)
    y_pred = (predictions > 0.62).astype(int).flatten()
    acc = np.mean(y_pred == y_true)
    return acc

print("📊 Calculating Model Accuracy...")

ai_acc = get_data_accuracy('AI', 0)
real_acc = get_data_accuracy('Real', 1)
total_acc = (ai_acc + real_acc) / 2

print("-" * 30)
print(f"✅ AI Detection Accuracy:   {ai_acc*100:.2f}%")
print(f"✅ Real Video Accuracy:    {real_acc*100:.2f}%")
print("-" * 30)
print(f"⭐ TOTAL OVERALL ACCURACY: {total_acc*100:.2f}%")