import os
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

app = FastAPI(title="Applied AI DSA Analyzer", version="0.2.0")

# Initialize Gemini client (reads GEMINI_API_KEY from environment)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Fallback chain from capable Flash to fast Flash-Lite
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


# 1. Input Schema: validates incoming JSON from the client
class AnalyzeRequest(BaseModel):
    topic: str = Field(..., min_length=2, description="DSA topic or problem name")
    difficulty: str = Field(default="easy", description="easy, medium, or hard")


# 2. Output Schema: forces Gemini to reply in this exact JSON structure
class DSAAnalysis(BaseModel):
    topic: str
    core_intuition: str
    time_complexity: str
    space_complexity: str
    common_edge_cases: list[str]
    cpp_stl_tip: str


@app.post("/analyze", response_model=DSAAnalysis)
def analyze_dsa_topic(payload: AnalyzeRequest):
    prompt = (
        f"Analyze the Data Structures & Algorithms topic '{payload.topic}' "
        f"at a '{payload.difficulty}' interview level for a C++ developer."
    )

    last_error = None
    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=DSAAnalysis,
                ),
            )
            return DSAAnalysis.model_validate_json(response.text)
        except Exception as e:
            last_error = str(e)
            continue

    raise HTTPException(
        status_code=503,
        detail=f"All models unavailable. Last error: {last_error}",
    )