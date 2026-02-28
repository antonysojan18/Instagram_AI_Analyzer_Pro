import tensorflow as tf

print("--- GPU CHECK ---")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ Success! GPU found: {gpus}")
else:
    print("❌ No GPU found. The model will run on your CPU (slower).")