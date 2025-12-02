import pyaudio
import numpy as np
import openwakeword
from openwakeword.model import Model
import time

# --- CONFIGURATION ---
# Currently using 'hey_jarvis' as a placeholder test model.
# To detect "Hey Juku", you must train a custom model (see instructions at bottom).
MODEL_NAME = "hey_jarvis" 
THRESHOLD = 0.5  # Sensitivity (0.0 to 1.0)

# --- SETUP OPENWAKEWORD ---
print("⏳ Loading Wake Word Model...")
# This automatically downloads the model if not present
owwModel = Model(wakeword_models=[MODEL_NAME], inference_framework="tflite")
print(f"✅ Model '{MODEL_NAME}' Loaded! Listening...")

# --- SETUP MICROPHONE ---
# PyAudio parameters
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 1280  # OpenWakeWord expects 1280 samples per chunk

audio = pyaudio.PyAudio()
mic_stream = audio.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        frames_per_buffer=CHUNK)

# --- MAIN LOOP ---
print("\n🎤 SYSTEM READY. Say 'Hey Jarvis' to test!")
print("------------------------------------------------")

try:
    while True:
        # 1. Get Audio Data
        audio_data = np.frombuffer(mic_stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16)

        # 2. Feed to Model
        prediction = owwModel.predict(audio_data)

        # 3. Check for Wake Word
        # The prediction is a dictionary: {'hey_jarvis': 0.002, ...}
        for md in owwModel.prediction_buffer.keys():
            score = owwModel.prediction_buffer[md][-1]
            
            if score > THRESHOLD:
                print(f"🚀 DETECTED! ({md} - Score: {score:.3f})")
                
                # Optional: Add a small delay so it doesn't trigger 10 times for one word
                owwModel.reset() 
                time.sleep(1)

except KeyboardInterrupt:
    print("\n🛑 Stopping...")
    mic_stream.stop_stream()
    mic_stream.close()
    audio.terminate()

# --- HOW TO TRAIN "HEY JUKU" ---
# 1. Go to this Google Colab link (Official OpenWakeWord Trainer):
#    https://colab.research.google.com/drive/1q1oe2zOyZp7UsB3jJiQ1IFn8z5YfjwEb
# 2. Follow the steps to train a model for "Hey Juku".
# 3. Download the resulting ".tflite" file.
# 4. Place it in the same folder as this script.
# 5. Change line 10 above to: MODEL_NAME = "hey_juku.tflite"
