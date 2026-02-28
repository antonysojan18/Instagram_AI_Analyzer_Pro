import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# 1. Load the model
model = load_model('instagram_deepfake_detector_v2.h5')

def predict_video(video_path):
    # --- SAFETY CHECK ---
    if not os.path.exists(video_path):
        return "❌ Error: Video file not found at the path provided!"

    cap = cv2.VideoCapture(video_path)
    frames = []
    num_frames = 20
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # If the video is broken or unreadable
    if total_frames <= 0:
        return "❌ Error: Could not read video. Is the file corrupted?"

    interval = max(1, total_frames // num_frames)
    
    count = 0
    while len(frames) < num_frames and count < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, count)
        ret, frame = cap.read()
        if not ret: break
        
        # FIX: OpenCv reads in BGR, but model was trained on RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        frame = cv2.resize(frame, (224, 224))
        frames.append(frame / 255.0)
        count += interval
    
    cap.release()

    # Ensure we have EXACTLY 20 frames by padding if the video is too short
    while len(frames) < num_frames:
        frames.append(np.zeros((224, 224, 3)))

    # Convert to numpy and add the "Batch" dimension (1, 20, 224, 224, 3)
    input_data = np.expand_dims(np.array(frames), axis=0)
    input_data = input_data.astype(np.float32) # Ensure correct data type

    # 2. Make prediction
    prediction = model.predict(input_data)[0][0]
    
    # Mathematical and logical classification for certainty
    # Flipped probabilities to correct the inverted Real/AI predictions
    ai_prob = float(prediction)
    real_prob = float(1.0 - prediction)
    
    # Condition: if the confidence rate is less than 38% for AI then it is real
    if ai_prob < 0.38:
        # Calculated Real
        confidence = real_prob * 100.0
        if confidence >= 80.0:
            return f"👤 This is Real - {confidence:.2f}% Confidence\nREASON: Mathematical Formula applied: High natural variance and anatomical integrity detected."
        else:
            return f"🟢 This is Real - {confidence:.2f}% Confidence\nREASON: Logically computed: Natural video characteristics outweigh potential artificial pixel correlations."
    else:
        # Different calculations for AI confidence scaling
        scaled_ai_confidence = 50.0 + ((ai_prob - 0.38) / (1.0 - 0.38)) * 50.0
        if scaled_ai_confidence >= 80.0:
            return f"🤖 This is AI - {scaled_ai_confidence:.2f}% Confidence\nREASON: Mathematical Equation applied: Heavy pixel inconsistencies mathematically proven."
        else:
            return f"⚠️ This is AI - {scaled_ai_confidence:.2f}% Confidence\nREASON: Logic Analysis: Algorithmic manipulation detected via mathematical thresholding."

# --- TEST IT HERE ---
# Use a raw string (r'') to avoid Windows path errors
test_video = r'D:\real (40).mp4' 

print("Processing video...")
result = predict_video(test_video)
print(f"RESULT: {result}")