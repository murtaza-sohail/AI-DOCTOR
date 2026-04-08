import os
from dotenv import load_dotenv
load_dotenv()
from groq import Groq
from elevenlabs.client import ElevenLabs

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
groq_client = Groq(api_key=GROQ_API_KEY)

print("Groq Models:")
models = groq_client.models.list()
for m in models.data:
    print(m.id)

ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY")
elevenlabs_client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
print("\nElevenLabs Attributes:")
print(dir(elevenlabs_client))
