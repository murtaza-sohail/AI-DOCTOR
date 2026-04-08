import os
from dotenv import load_dotenv
load_dotenv()
from elevenlabs.client import ElevenLabs

ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY")
elevenlabs_client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
voices = elevenlabs_client.voices.get_all()
for v in voices.voices:
    print(v.name, v.voice_id)
