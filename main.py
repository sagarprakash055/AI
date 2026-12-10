import os
from fastapi import FastAPI, HTTPException
from google import genai

app = FastAPI()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
]

@app.get("/ask")
def ask_ai(prompt: str = "Explain two pointers in C++ in two sentences"):
    last_error = None
    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return {
                "model_used": model_name,
                "prompt": prompt,
                "reply": response.text,
            }
        except Exception as e:
            last_error = str(e)
            continue

    raise HTTPException(status_code=503, detail=f"All models busy: {last_error}")