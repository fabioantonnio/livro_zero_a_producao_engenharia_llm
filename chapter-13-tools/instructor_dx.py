"""
Instructor: Patch transparente para Structured Output + Retry + Validation
pip install instructor
"""

import instructor
from openai import OpenAI, AsyncOpenAI
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from enum import Enum
import asyncio

client = instructor.from_openai(OpenAI())
async_client = instructor.from_openai(AsyncOpenAI())

# Para modelos locais (vLLM/TGI/OpenAI-compatible)
# local_client = instructor.from_openai(
#     OpenAI(base_url="http://localhost:8000/v1", api_key="dummy"),
#     mode=instructor.Mode.JSON_SCHEMA,
# )


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class Entity(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    type: str = Field(pattern=r"^(PERSON|ORG|LOC|DATE|MONEY|PERCENT)$")
    confidence: float = Field(ge=0, le=1)


class AnalysisResult(BaseModel):
    summary: str = Field(min_length=10, max_length=500)
    sentiment: Sentiment
    entities: List[Entity] = Field(max_length=20)
    key_phrases: List[str] = Field(max_length=15)
    language: str = Field(pattern=r"^[a-z]{2}$")

    @field_validator('entities')
    @classmethod
    def unique_entities(cls, v):
        seen = set()
        unique = []
        for e in v:
            key = (e.name.lower(), e.type)
            if key not in seen:
                seen.add(key)
                unique.append(e)
        return unique


# Uso sincronico com retry automatico:
# result = client.chat.completions.create(
#     model="gpt-4o",
#     messages=[{"role": "user", "content": "Analyze: Apple's Q3 revenue hit $89.5B."}],
#     response_model=AnalysisResult,
#     temperature=0,
# )
# print(result.summary)

# Async para alta throughput:
# async def analyze_batch(texts: List[str]) -> List[AnalysisResult]:
#     tasks = [
#         async_client.chat.completions.create(
#             model="gpt-4o-mini",
#             messages=[{"role": "user", "content": f"Analyze: {t}"}],
#             response_model=AnalysisResult,
#             temperature=0,
#         )
#         for t in texts
#     ]
#     return await asyncio.gather(*tasks)
