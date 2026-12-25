# Applied AI DSA & Code Review API

A FastAPI backend service that analyzes DSA topics and reviews code using the Google GenAI SDK, with Redis caching and PostgreSQL persistence.

## Tech Stack
- **API:** FastAPI, Pydantic, Uvicorn
- **AI:** Google GenAI SDK
- **Database:** PostgreSQL 16 (SQLAlchemy + `psycopg2`)
- **Cache:** Redis 7
- **Tooling:** `uv`, Docker & Docker Compose

## Quick Start (Docker)

### 1. Clone the repository
```bash
