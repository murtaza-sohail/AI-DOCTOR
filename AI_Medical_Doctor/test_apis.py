import os
from dotenv import load_dotenv

load_dotenv()

from brain import generate_medical_response, analyze_image_with_openai
from voice import generate_audio_response

print("Testing Groq LLM...")
response = generate_medical_response("I have a severe headache and sensitivity to light.", None)
print("Groq Response:", response[:100] + "...")

print("\nTesting ElevenLabs TTS...")
audio_file = generate_audio_response(response[:50], "test_output.mp3")
print("ElevenLabs audio saved to:", audio_file)

print("\nTesting OpenAI Image (just checking if it recognizes key)...")
if os.environ.get("OPENAI_API_KEY"):
    print("OpenAI key found.")

print("\nTesting Gemini Image (checking key)...")
if os.environ.get("GEMINI_API_KEY"):
    print("Gemini key found.")
