import whisper
import sounddevice as sd
import soundfile as sf
import tempfile
import os
import subprocess
import time
import numpy as np
from gpt4all import GPT4All

# ==============================
# 🎤 SETTINGS
# ==============================
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.2  # 200ms chunks for better responsiveness
SILENCE_THRESHOLD = 2000  # Better threshold for int16 audio
SILENCE_DURATION = 1.5  # Seconds of silence to end recording
MAX_RECORD_DURATION = 15  # Max recording time

# ==============================
# 🔊 PIPER SETTINGS
# ==============================
PIPER_PATH = r"C:\piper\piper.exe"
MODEL_PATH = r"C:\piper\models\en_US-amy-medium.onnx"

# ==============================
# 🧠 LOAD MODELS
# ==============================
print("Loading Whisper...")
whisper_model = whisper.load_model("tiny")

print("Loading Mistral...")
model = GPT4All(
    "mistral-7b-instruct-v0.1.Q4_0.gguf",
    model_path=r"C:\Users\Asus\AppData\Local\nomic.ai\GPT4All",
    allow_download=False
)

print("✅ Assistant Ready 🔥")

# ==============================
# 🔊 SPEAK (PIPER)
# ==============================
def speak(text):
    print("🤖:", text)

    try:
        clean_text = (
            text.replace("\n", ". ")
                .replace("  ", " ")
                .replace("..", ".")
                .strip()
        )

        if not clean_text:
            return

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            output = f.name

        try:
            process = subprocess.Popen(
                [
                    PIPER_PATH,
                    "--model", MODEL_PATH,
                    "--output_file", output,
                    "--length_scale", "0.75"
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            process.communicate(input=clean_text.encode(), timeout=10)

            if os.path.exists(output):
                data, fs = sf.read(output)
                sd.play(data, fs)
                sd.wait()
                os.remove(output)
        
        except subprocess.TimeoutExpired:
            process.kill()
            print("TTS timeout")
            if os.path.exists(output):
                os.remove(output)

    except Exception as e:
        print(f"TTS Error: {e}")

# ==============================
# 🎤 SMART RECORD (VOICE ACTIVITY DETECTION)
# ==============================
def record_audio():
    print("\n🎤 Listening for voice...")

    chunk_size = int(SAMPLE_RATE * CHUNK_DURATION)
    silent_chunks = 0
    max_chunks = int(MAX_RECORD_DURATION / CHUNK_DURATION)
    recording = []
    voice_started = False

    try:
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=chunk_size,
            dtype='float32'  # Use float32 for better processing
        )
        
        with stream:
            while len(recording) < max_chunks:
                chunk, _ = stream.read(chunk_size)
                
                # Calculate RMS energy (better than mean for voice detection)
                rms_energy = np.sqrt(np.mean(chunk ** 2))
                normalized_energy = rms_energy * 32768  # Scale back to int16 range
                
                if normalized_energy > SILENCE_THRESHOLD:
                    voice_started = True
                    silent_chunks = 0
                    recording.append(chunk)
                    print(".", end="", flush=True)
                
                elif voice_started:  # Only count silence after voice detected
                    silent_chunks += 1
                    recording.append(chunk)
                    print(".", end="", flush=True)
                    
                    # Stop after enough silence
                    if silent_chunks > (SILENCE_DURATION / CHUNK_DURATION):
                        print("\n✓ Recording complete")
                        break
        
        if not recording:
            print("No voice detected")
            return None
            
        # Convert list of chunks to single array
        audio = np.concatenate(recording, axis=0)
        return audio.astype('float32')
        
    except Exception as e:
        print(f"Recording error: {e}")
        return None

# ==============================
# ⚡ COMMANDS
# ==============================
def handle_commands(text):
    text = text.lower()

    if "open notepad" in text:
        speak("Opening Notepad")
        os.system("notepad")
        return True

    if "open chrome" in text:
        speak("Opening Chrome")
        os.system("start chrome")
        return True

    if "open calculator" in text:
        speak("Opening Calculator")
        os.system("calc")
        return True

    return False

# ==============================
# 🚀 MAIN LOOP
# ==============================
try:
    print("✨ Initializing Jarvis chat session...")
    with model.chat_session(
        system_prompt="""You are Jarvis, a smart AI assistant.
- Speak like a real human
- Keep responses short (1-2 sentences max)
- Be casual and natural
- Avoid robotic or formal tone
- Be helpful and friendly"""
    ):
        print("🚀 Ready! Speak now...\n")
        while True:
            try:
                audio = record_audio()
                
                if audio is None or len(audio) == 0:
                    continue

                # Save audio to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                    filename = f.name
                    sf.write(filename, audio, SAMPLE_RATE)

                # Transcribe with Whisper
                try:
                    result = whisper_model.transcribe(
                        filename,
                        language="en",
                        fp16=False
                    )
                    text = result["text"].strip()
                finally:
                    if os.path.exists(filename):
                        os.remove(filename)

                if not text:
                    print("⚠️  No speech detected, try again")
                    continue

                print(f"🧑: {text}")

                # Check for commands
                if handle_commands(text):
                    continue

                # Get AI response
                try:
                    response = model.generate(
                        text,
                        max_tokens=100,
                        temp=0.7
                    )

                    if response and response.strip():
                        speak(response)
                    
                except Exception as e:
                    print(f"AI Error: {e}")

                time.sleep(0.3)

            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"⚠️  Error: {e}")
                time.sleep(0.5)

except KeyboardInterrupt:
    print("\n👋 Shutting down...")
except Exception as e:
    print(f"Fatal error: {e}")