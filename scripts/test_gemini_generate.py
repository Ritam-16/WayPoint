import os
import httpx
from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not found")

model = "gemini-flash-lite-latest"

url = (
    f"https://generativelanguage.googleapis.com/v1beta/"
    f"models/{model}:generateContent"
)

headers = {
    "x-goog-api-key": api_key.strip(),
    "Content-Type": "application/json",
}

payload = {
    "contents": [
        {
            "parts": [
                {"text": "Reply with exactly: Gemini is working."}
            ]
        }
    ],
    "generationConfig": {
        "temperature": 0,
    },
}

response = httpx.post(
    url,
    headers=headers,
    json=payload,
    timeout=60,
)

print("HTTP Status:", response.status_code)
print("Response:", response.text[:3000])