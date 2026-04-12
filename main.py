"""
Groq Proxy API — Hackathon Edition
Routes requests to qwen/qwen3-32b via the official Groq Python SDK.
"""

import os
import asyncio
from collections import defaultdict
from datetime import datetime
from typing import Optional

from groq import AsyncGroq, APIStatusError, APIConnectionError
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ─── Configuration ────────────────────────────────────────────────────────────

GROQ_API_KEY       = os.getenv("GROQ_API_KEY", "your_groq_api_key_here")
TARGET_MODEL       = "qwen/qwen3-32b"
MAX_CALLS_PER_USER = int(os.getenv("MAX_CALLS_PER_USER", "60"))  # Configurable

VALID_TOKENS = ['iWin0_D9tl',
'zkr5bxNbcI',
'GepIStyn3d',
'aKQTfB1C3N',
'r-Ka-mlhVs',
'KsXUMR4EIl',
'gIPYFtRr0A',
'Nt55XABXXN',
'6-mfsqHbkR',
'4sP3vDFK6h',
'TQPavNsh0D',
'MGF99djD4N',
'bL4IO2INHd',
'nyyq1-xVa6',
'jrN39RsqSs',
'0lirCaDhb2',
'PJs5Nmqq9M',
'JXKQ-62GpB',
'ZgeJ1-X9ny',
'UKuJNAuX1y',
'OU1jSGtzP0',
'QC88qE0Pah',
'zmZlCBIA_2',
'pHALoDxD2c',
'5hxr5wP8hY',
'pD8-4GK1cp',
'ia3tbH6Sfp',
'y6SvfzutZE',
'oVmC0zsaCV',
'BSg0-bKo1E',
'mSyC0m4RaN',
'sVyZE2vQfE',
'5SQMv62J3b',
'c0QmVTRdbq',
'9Ky-YypXbH',
'nrstZ6OBJv',
'B_jwucTyiU',
'9ZUHVYTdX3',
'imqkvQ7jG9',
'vPoGjp9Psf',
'GPcMhJwPrL',
'2REGME_gtg',
'fvu8INug9V',
'SY-7cC6L7c',
'G448j4rcub',
'Xr-udC_asw',
'L26qgQoJ7K',
'Jb_vvqwukc',
'AH8B9EoxsA',
'mHXGECX8mK',
'6qvihc64zS',
'4kGhTKPxah',
'5tnv0s1uky',
'gxMJCYAvML',
'IUjJlwdSkw',
'WnTkcGLO66',
'STRrZYQhEd'
]

# ─── Groq async client (one shared instance — AsyncGroq is concurrency-safe) ──

groq_client = AsyncGroq(api_key=GROQ_API_KEY)

# ─── In-memory store (swap for Redis for multi-process / persistence) ──────────

user_call_counts: dict[str, int]  = defaultdict(int)
user_call_log:    dict[str, list] = defaultdict(list)
store_lock = asyncio.Lock()

# ─── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Groq Proxy – Hackathon",
    description=(
        f"Proxies requests to `{TARGET_MODEL}` via the **Groq Python SDK**. "
        f"Each user token gets **{MAX_CALLS_PER_USER} calls**."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Schemas ──────────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str        # "system" | "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    messages:    list[Message]
    temperature: Optional[float] = 0.7
    max_tokens:  Optional[int]   = 1024

class UserStats(BaseModel):
    user_token:      str
    calls_used:      int
    calls_remaining: int
    max_calls:       int
    call_timestamps: list[str]

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _validate_token(x_user_token: Optional[str]) -> str:
    if not x_user_token or not x_user_token.strip():
        raise HTTPException(
            status_code=401,
            detail=(
                "Missing header: X-User-Token. "
                "Pass your name or token to identify yourself."
            ),
        )
    clean_token = x_user_token.strip()
    if clean_token not in VALID_TOKENS:
        raise HTTPException(
            status_code=401,
            detail=(
                "Missing header: X-User-Token. "
                "Please use your valid assigned token only"
            ),
        )
    return x_user_token.strip().lower()


async def _check_and_increment(token: str) -> int:
    """Atomically verify the rate limit and increment the counter.
    Returns calls_remaining after this request."""
    async with store_lock:
        if user_call_counts[token] >= MAX_CALLS_PER_USER:
            raise HTTPException(
                status_code=429,
                detail={
                    "error":      "Rate limit reached",
                    "user_token": token,
                    "calls_used": user_call_counts[token],
                    "max_calls":  MAX_CALLS_PER_USER,
                },
            )
        user_call_counts[token] += 1
        user_call_log[token].append(datetime.utcnow().isoformat() + "Z")
        return MAX_CALLS_PER_USER - user_call_counts[token]

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", summary="Health check")
async def root():
    return {
        "status":             "ok",
        "model":              TARGET_MODEL,
        "max_calls_per_user": MAX_CALLS_PER_USER,
        "sdk":                "groq-python AsyncGroq",
    }


@app.post("/v1/chat/completions", summary="Chat with the model")
async def chat_completions(
    body:         ChatRequest,
    x_user_token: Optional[str] = Header(None),
):
    """
    OpenAI-compatible chat completions endpoint powered by the **Groq SDK**.

    **Required header:**
    - `X-User-Token` — your name or unique team token (e.g. `alice`, `team-42`)

    **Limit:** Each token gets up to `MAX_CALLS_PER_USER` calls (default **60**).
    """
    token           = _validate_token(x_user_token)
    calls_remaining = await _check_and_increment(token)

    try:
        completion = await groq_client.chat.completions.create(
            model       = TARGET_MODEL,
            messages    = [{"role": m.role, "content": m.content} for m in body.messages],
            temperature = body.temperature,
            max_tokens  = body.max_tokens,
        )
    except APIStatusError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e.message))
    except APIConnectionError as e:
        raise HTTPException(status_code=502, detail=f"Could not reach Groq: {e}")

    # Serialize SDK response object and inject proxy metadata
    response_dict = completion.model_dump()
    response_dict["_proxy"] = {
        "user_token":      token,
        "calls_remaining": calls_remaining,
        "max_calls":       MAX_CALLS_PER_USER,
    }
    return response_dict


@app.get("/stats", summary="All users' call statistics")
async def stats():
    """Returns call counts for every registered user token."""
    return {
        "max_calls_per_user": MAX_CALLS_PER_USER,
        "users": [
            {
                "user_token":      token,
                "calls_used":      count,
                "calls_remaining": max(0, MAX_CALLS_PER_USER - count),
            }
            for token, count in user_call_counts.items()
        ],
    }


@app.get("/stats/{user_token}", response_model=UserStats, summary="Per-user statistics")
async def user_stats(user_token: str):
    """Returns detailed call info + timestamps for a specific user token."""
    token = user_token.strip().lower()
    used  = user_call_counts.get(token, 0)
    return UserStats(
        user_token      = token,
        calls_used      = used,
        calls_remaining = max(0, MAX_CALLS_PER_USER - used),
        max_calls       = MAX_CALLS_PER_USER,
        call_timestamps = user_call_log.get(token, []),
    )


@app.delete("/stats/{user_token}", summary="Reset a user's call count (admin only)")
async def reset_user(
    user_token:  str,
    x_admin_key: Optional[str] = Header(None),
):
    """Reset call count for a user. Requires the `X-Admin-Key` header."""
    admin_key = os.getenv("ADMIN_KEY", "hackathon-admin")
    if x_admin_key != admin_key:
        raise HTTPException(status_code=403, detail="Invalid or missing admin key.")
    token = user_token.strip().lower()
    async with store_lock:
        user_call_counts[token] = 0
        user_call_log[token]    = []
    return {"message": f"Reset call count for '{token}'."}
