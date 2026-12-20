import os
import json
import redis
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse

redis_client = redis.Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)
app = FastAPI(title="Applied AI DSA & Code Review API", version="0.3.0")

# Allow browser frontends (e.g., Live Server on :5500 or React on :5173) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace "*" with your exact frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


# --- Schemas ---
class AnalyzeRequest(BaseModel):
    topic: str = Field(..., min_length=2, description="DSA topic or problem name")
    difficulty: str = Field(default="easy", description="easy, medium, or hard")


class DSAAnalysis(BaseModel):
    topic: str
    core_intuition: str
    time_complexity: str
    space_complexity: str
    common_edge_cases: list[str]
    cpp_stl_tip: str


class CodeReviewRequest(BaseModel):
    problem_statement: str = Field(..., min_length=5, description="Brief description of the DSA problem")
    language: str = Field(default="cpp", description="Programming language, e.g., cpp or python")
    code: str = Field(..., min_length=10, description="Raw solution code to review")


class CodeReviewResponse(BaseModel):
    is_optimal: bool
    bugs_or_edge_cases: list[str]
    time_complexity: str
    space_complexity: str
    optimized_code: str
    explanation: str


# --- Helper for Gemini Structured Calls with Fallback ---
def generate_structured_response(prompt: str, schema: type[BaseModel]):
    last_error = None
    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            return schema.model_validate_json(response.text)
        except Exception as e:
            last_error = str(e)
            continue

    raise HTTPException(
        status_code=503,
        detail=f"All models unavailable. Last error: {last_error}",
    )


# --- Endpoints ---
@app.get("/")
def health_check():
    return {"status": "online", "version": "0.3.0"}


@app.post("/analyze", response_model=DSAAnalysis)
def analyze_dsa_topic(payload: AnalyzeRequest):

    cache_key = f"analyze:{payload.topic.strip().lower()}:{payload.difficulty.strip().lower()}"

    cached = redis_client.get(cache_key)
    if cached:
        return json.loads(cached)

    prompt = (
        f"Analyze the Data Structures & Algorithms topic '{payload.topic}' "
        f"at a '{payload.difficulty}' interview level for a C++ developer."
    )
    result = generate_structured_response(prompt, DSAAnalysis)
    
    redis_client.setex(cache_key, 3600, json.dumps(result.model_dump()))
    return result


@app.post("/review-code", response_model=CodeReviewResponse)
def review_code(payload: CodeReviewRequest):
    prompt = (
        f"Review this {payload.language} solution for the problem: '{payload.problem_statement}'.\n\n"
        f"Code:\n{payload.code}\n\n"
        f"Identify any bugs or missed edge cases (like integer overflow or empty inputs), "
        f"evaluate time and space complexity, determine if it is asymptotically optimal, "
        f"and provide a clean, optimal refactored version using idiomatic STL/standard libraries."
    )
    return generate_structured_response(prompt, CodeReviewResponse)

@app.post("/analyze-stream")
def analyze_dsa_stream(req: AnalyzeRequest):
    prompt = (
        f"Explain the DSA topic '{req.topic}' at a {req.difficulty} interview level. "
        "Cover: 1) Core intuition, 2) Time & space complexity, "
        "3) Key edge cases, and 4) One practical C++ STL tip. Keep it concise."
    )

    def event_generator():
        for model_name in MODELS:
            try:
                stream = client.models.generate_content_stream(
                    model=model_name,
                    contents=prompt,
                )
                for chunk in stream:
                    if chunk.text:
                        # Wrapping in JSON preserves newlines safely inside SSE packets
                        yield f"data: {json.dumps({'text': chunk.text})}\n\n"
                yield "data: [DONE]\n\n"
                return
            except Exception:
                continue
        yield f"data: {json.dumps({'error': 'All Gemini models failed.'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )