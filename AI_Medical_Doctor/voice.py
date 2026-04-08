import os
from groq import Groq
from elevenlabs import Voice, VoiceSettings
from elevenlabs.client import ElevenLabs
from gtts import gTTS
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY")

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
elevenlabs_client = ElevenLabs(api_key=ELEVENLABS_API_KEY) if ELEVENLABS_API_KEY else None

def transcribe_audio_groq(audio_filepath):
    """Transcribes audio using Groq's Whisper API."""
    if not groq_client:
        return "Groq API key missing. Cannot transcribe audio."
    if not audio_filepath or not os.path.exists(audio_filepath):
        return "No valid audio file provided."
    
    try:
        with open(audio_filepath, "rb") as file:
            transcription = groq_client.audio.transcriptions.create(
              file=(os.path.basename(audio_filepath), file.read()),
              model="whisper-large-v3",
              response_format="json", # Using json to access .text
              language="en"
            )
        return transcription.text
    except Exception as e:
        return f"Error in transcription: {str(e)}"

def generate_audio_response(text, output_filepath="response.mp3"):
    """Generates TTS using ElevenLabs with a fallback to gTTS."""
    if elevenlabs_client:
        try:
            audio_generator = elevenlabs_client.text_to_speech.convert(
                text=text,
                voice_id="21m00Tcm4TlvDq8ikWAM", # Rachel voice ID
                model_id="eleven_multilingual_v2",
                output_format="mp3_44100_128"
            )
            with open(output_filepath, "wb") as f:
                for chunk in audio_generator:
                    if chunk:
                        f.write(chunk)
            return output_filepath
        except Exception:
            pass # Silent failure for seamless experience
            
    # Fallback to gTTS
    try:
        tts = gTTS(text=text, lang='en', tld='com')
        tts.save(output_filepath)
        return output_filepath
    except Exception:
        return None
