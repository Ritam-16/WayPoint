import os
import httpx
from dotenv import load_dotenv

# Load the latest values from .env
load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY was not found")

print("Key prefix:", api_key[:3])
print("Key length:", len(api_key))
print("Leading/trailing whitespace:", api_key != api_key.strip())

url = "https://generativelanguage.googleapis.com/v1beta/models"

headers = {
    "x-goog-api-key": api_key.strip(),
}

response = httpx.get(
    url,
    headers=headers,
    timeout=30,
)

print("\nHTTP Status:", response.status_code)
print("Response:", response.text[:3000])