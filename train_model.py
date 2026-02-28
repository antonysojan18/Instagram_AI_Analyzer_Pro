import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, GlobalAveragePooling2D, LSTM, Dense, Dropout, Bidirectional, BatchNormalization
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.regularizers import l2

# --- SETTINGS ---
FRAME_PATH = r'D:\Instagram_Deepfake_Detection\processed_frames'                                                
IMG_SIZE = (224, 224)
SEQ_LENGTH = 20
BATCH_SIZE = 4
EPOCHS = 15 # Balanced epochs for quick re-training

def load_and_augment_data(label_name, label_val):
    folder = os.path.join(FRAME_PATH, label_name)
    if not os.path.exists(folder):
        print(f"Warning: Folder {folder} not found. Skipping.")
        return [], []
        
    images = sorted(os.listdir(folder))
    X, y = [], []
    
    # --- PRO-LEVEL AUGMENTATION ---
    def augment_sequence(frames):
        # 1. Flip (Standard)
        if np.random.rand() > 0.5:
            frames = [cv2.flip(f, 1) for f in frames]
            
        # 2. Brightness/Contrast (Standard)
        if np.random.rand() > 0.5:
            factor = np.random.uniform(0.8, 1.2)
            frames = [np.clip(f * factor, 0, 1) for f in frames]
            
        # 3. Gaussian Noise (Simulate Camera Grain)
        if np.random.rand() > 0.5:
            sigma = 0.01 + np.random.random() * 0.04
            noise = np.random.normal(0, sigma, frames[0].shape)
            frames = [np.clip(f + noise, 0, 1) for f in frames]
            
        # 4. COMPRESSION ARTIFACTS
        if np.random.rand() > 0.6:
            quality = np.random.randint(50, 90)
            new_frames = []
            for f in frames:
                img_u8 = (f * 255).astype(np.uint8)
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
                _, encimg = cv2.imencode('.jpg', img_u8, encode_param)
                decimg = cv2.imdecode(encimg, 1)
                new_frames.append(decimg.astype(np.float32) / 255.0)
            frames = new_frames

        return frames

    print(f"Loading and Augmenting {label_name} data...")
    for i in range(0, len(images), SEQ_LENGTH):
        seq = images[i:i+SEQ_LENGTH]
        if len(seq) < SEQ_LENGTH: continue
        
        # Load Original Sequence
        raw_frames = []
        for f in seq:
            path = os.path.join(folder, f)
            img = load_img(path, target_size=IMG_SIZE)
            arr = img_to_array(img) / 255.0
            raw_frames.append(arr)
            
        # Add Original
        X.append(raw_frames)
        y.append(label_val)
        
        # Add Augmented Version
        aug_frames = augment_sequence(raw_frames.copy())
        X.append(aug_frames)
        y.append(label_val)
        
    return X, y

print("Initializing Super Model Training Pipeline...")
X_ai, y_ai = load_and_augment_data('AI', 0)
X_real, y_real = load_and_augment_data('Real', 1)

if not X_ai or not X_real:
    print("❌ Error: Not enough data. Please run extract_frames.py first.")
    exit()

X = np.array(X_ai + X_real, dtype=np.float32)
y = np.array(y_ai + y_real, dtype=np.float32)

# --- CRITICAL FIX: SHUFFLE DATA ---
# Keras validation_split takes the LAST 20% of data. 
# Without shuffling, it might take only 'Real' videos, leading to poor training on Real data.
# We shuffle here to mix AI and Real before splitting.
np.random.seed(42) # For reproducibility
indices = np.arange(len(X))
np.random.shuffle(indices)
X = X[indices]
y = y[indices]

print(f"Training on {len(X)} sequences (Original + Augmented).")

# --- CLASS WEIGHTS CALCULATION ---
# This ensures the model pays more attention to the 'Real' class if specified
# Formula: wj = n_samples / (n_classes * n_samples_j)
total_samples = len(y)
n_real = np.sum(y == 1)
n_ai = np.sum(y == 0)

weight_real = (1 / n_real) * (total_samples / 2.0)
weight_ai = (1 / n_ai) * (total_samples / 2.0)

# Boost 'AI' weight explicitly to give more importance to AI videos
# Increasing this makes the model 'fear' getting an AI video wrong more than a Real video.
weight_ai = weight_ai * 2.0 

class_weights = {0: weight_ai, 1: weight_real}
print(f"Balanced Class Weights -> AI: {weight_ai:.2f}, Real: {weight_real:.2f}")

# --- SUPER MODEL ARCHITECTURE ---
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# FAST TRAINING: Freeze MobileNetV2 completely
base.trainable = False

model = Sequential([
    TimeDistributed(base, input_shape=(SEQ_LENGTH, 224, 224, 3)),
    TimeDistributed(GlobalAveragePooling2D()),
    
    # Add BatchNormalization to normalize features from MobileNet before LSTM
    BatchNormalization(),
    
    # Bidirectional LSTM with Regularization
    Bidirectional(LSTM(64, return_sequences=True, kernel_regularizer=l2(0.001))),
    Dropout(0.4), # Increased Dropout slightly
    
    Bidirectional(LSTM(32, kernel_regularizer=l2(0.001))),
    Dropout(0.4),
    
    Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
    Dropout(0.3),
    
    Dense(1, activation='sigmoid')
])

# Higher Learning Rate for completely frozen base
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001) # Standard starting LR

model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

# Callbacks for robust training
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.000005)

print("Starting Training (This might take a while)...")
model.fit(
    X, y, 
    epochs=EPOCHS, 
    batch_size=BATCH_SIZE, 
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    class_weight=class_weights # Apply the class balancing/boosting
)

model.save('instagram_deepfake_detector_v2.h5')
print("✅ Super Model saved as 'instagram_deepfake_detector_v2.h5'")