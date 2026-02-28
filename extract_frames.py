import cv2
import os
import numpy as np

# Update these to your actual D drive paths
BASE_DIR = r'D:\Instagram_Deepfake_Detection'
DATASET_PATH = os.path.join(BASE_DIR, 'dataset')
OUTPUT_PATH = os.path.join(BASE_DIR, 'processed_frames')

# Load Face Detector (Haar Cascade is fast and lightweight)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def crop_center_square(frame):
    h, w = frame.shape[:2]
    min_dim = min(h, w)
    top = (h - min_dim) // 2
    left = (w - min_dim) // 2
    return frame[top:top+min_dim, left:left+min_dim]

def extract_frames(video_folder, label_name, num_frames=20):
    output_dir = os.path.join(OUTPUT_PATH, label_name)
    os.makedirs(output_dir, exist_ok=True)
    
    videos = [f for f in os.listdir(video_folder) if f.endswith(('.mp4', '.mov'))]
    
    for vid_name in videos:
        # Check if already processed
        vid_output_dir = os.path.join(output_dir, vid_name.split('.')[0]) # Create nested folder per video?
        # Actually logic is flat list in output_dir. Check if ANY frame exists for this video.
        potential_frame = os.path.join(output_dir, f"{vid_name.split('.')[0]}_f0.jpg")
        if os.path.exists(potential_frame):
            print(f"Skipping {vid_name} (Already Processed)")
            continue

        cap = cv2.VideoCapture(os.path.join(video_folder, vid_name))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1: continue
        
        # Smart Interval: effectively skip frames to get good spread
        interval = max(1, total // num_frames)
        
        saved_count = 0
        for i in range(num_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * interval)
            ret, frame = cap.read()
            if not ret: break
            
            # --- LOGIC UPDATE: FOCUS ON FACES ---
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                # Get the largest face
                faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
                x, y, w, h = faces[0]
                
                # Add 20% padding around face for context
                pad = int(w * 0.2)
                h_img, w_img, _ = frame.shape
                y1 = max(0, y - pad)
                x1 = max(0, x - pad)
                y2 = min(h_img, y + h + pad)
                x2 = min(w_img, x + w + pad)
                
                face_crop = frame[y1:y2, x1:x2]
                processed_frame = cv2.resize(face_crop, (224, 224))
            else:
                # Fallback: Center Crop then Resize (Better than squashing)
                square = crop_center_square(frame)
                processed_frame = cv2.resize(square, (224, 224))

            img_name = f"{vid_name.split('.')[0]}_f{i}.jpg"
            cv2.imwrite(os.path.join(output_dir, img_name), processed_frame)
            saved_count += 1
            
        cap.release()
        print(f"Processed: {vid_name} ({saved_count} frames)")

# Run for both
extract_frames(os.path.join(DATASET_PATH, 'AI'), 'AI')
extract_frames(os.path.join(DATASET_PATH, 'Real'), 'Real')
print("--- ALL FRAMES EXTRACTED WITH FACE DETECTION LOGIC ---")