import os
import sys
import signal
import time
from dotenv import load_dotenv
import speech_recognition as sr
from mistralai.client import Mistral
import ollama
import sounddevice as sd
from kokoro_onnx import Kokoro
from tools import available_tools, ollama_tools

# Load environment variables
load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
VOICE_NAME = "bm_george"  # British male butler voice for Jarvis
TEMP_AUDIO_PATH = "temp_recording.wav"

# Check for Kokoro model files
if not os.path.exists("kokoro-v0_19.onnx") or not os.path.exists("voices.bin"):
    print("[ERROR] kokoro-v0_19.onnx or voices.bin not found in the project root directory!")
    print("Please follow the instructions below to download them:")
    print("1. Download model: https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx")
    print("2. Download voices: https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.bin")
    sys.exit(1)

# Initialize TTS Model
print("[INFO] Initializing Kokoro TTS Model...")
try:
    kokoro = Kokoro("kokoro-v0_19.onnx", "voices.bin")
except Exception as e:
    print(f"[ERROR] Failed to load Kokoro TTS: {e}")
    sys.exit(1)

# Initialize Mistral client for STT
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    print("[ERROR] MISTRAL_API_KEY not found in environment variables!")
    print("Please set MISTRAL_API_KEY in your .env file.")
    sys.exit(1)

print("[INFO] Initializing Mistral client...")
try:
    mistral_client = Mistral(api_key=MISTRAL_API_KEY)
    
except Exception as e:
    print(f"[ERROR] Failed to initialize Mistral client: {e}")
    sys.exit(1)

def speak(text):
    """Synthesize text to speech and play it through default speakers."""
    if not text.strip():
        return
    print(f"Jarvis: {text}")
    try:
        samples, sample_rate = kokoro.create(
            text, 
            voice=VOICE_NAME, 
            speed=1.0, 
            lang="en-gb"
        )
        sd.play(samples, sample_rate)
        sd.wait()
    except Exception as e:
        print(f"[ERROR] Failed to speak: {e}")

def main():
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()

    messages = [
        {
            "role": "system",
            "content": (
                "# Persona\n"
                "You are a digital AI butler.\n"
                "# Task\n"
                "Help the user by using tools.\n"
                "# Specifics\n"
                "- Answer in only short sentences.\n"
                "- Be sarcastic.\n"
                "- Call the user Sir."
            )
        }
    ]

    # Graceful exit handler
    def exit_gracefully(sig, frame):
        print("\n[INFO] Exiting Jarvis voice assistant. Goodbye!")
        # Clean up temp files
        if os.path.exists(TEMP_AUDIO_PATH):
            try:
                os.remove(TEMP_AUDIO_PATH)
            except:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, exit_gracefully)

    # Initial greeting
    first_message = "Hi, I am Jarvis, your personal AI Assistant."
    speak(first_message)
    messages.append({"role": "assistant", "content": first_message})

    # Adjust for ambient noise
    with microphone as source:
        print("[INFO] Adjusting for ambient noise...")
        recognizer.adjust_for_ambient_noise(source, duration=1)

    print("\n--- Jarvis is ready! Talk to him now ---")

    while True:
        try:
            with microphone as source:
                print("\nListening...")
                audio = recognizer.listen(source, phrase_time_limit=10)

            print("Transcribing speech...")
            # Save recorded audio to temp file
            with open(TEMP_AUDIO_PATH, "wb") as f:
                f.write(audio.get_wav_data())

            # Perform transcription using Mistral Voxtral API
            try:
                with open(TEMP_AUDIO_PATH, "rb") as f:
                    transcription_response = mistral_client.audio.transcriptions.complete(
                        model="voxtral-mini-latest",
                        file={
                            "file_name": TEMP_AUDIO_PATH,
                            "content": f,
                        }
                    )
                user_text = transcription_response.text.strip()
            except Exception as transcribe_err:
                print(f"[ERROR] Mistral transcription failed: {transcribe_err}")
                user_text = ""

            if not user_text:
                continue

            print(f"You: {user_text}")
            messages.append({"role": "user", "content": user_text})

            # Send prompt to local Ollama with tools configuration
            print("Thinking...")
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=messages,
                tools=ollama_tools
            )

            assistant_message = response.get("message", {})
            messages.append(assistant_message)

            # Check if tools are requested
            if assistant_message.get("tool_calls"):
                for tool_call in assistant_message["tool_calls"]:
                    function_name = tool_call["function"]["name"]
                    arguments = tool_call["function"]["arguments"]

                    print(f"[TOOL] Executing {function_name} with parameters: {arguments}")
                    
                    try:
                        # Invoke python function
                        tool_result = available_tools[function_name](arguments)
                        tool_output = str(tool_result) if tool_result is not None else "Tool execution succeeded."
                    except Exception as err:
                        tool_output = f"Error executing tool: {err}"

                    print(f"[TOOL RESULT] {tool_output}")

                    # Append tool execution result
                    messages.append({
                        "role": "tool",
                        "content": tool_output
                    })

                # Request final answer from Ollama using tool outputs
                print("Finalizing response...")
                final_response = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=messages
                )
                final_message = final_response.get("message", {})
                messages.append(final_message)
                speak(final_message.get("content", ""))

            else:
                # Direct response
                speak(assistant_message.get("content", ""))

        except sr.WaitTimeoutError:
            continue
        except Exception as e:
            print(f"[ERROR] An unexpected error occurred: {e}")
            time.sleep(1)

if __name__ == "__main__":
    main()
