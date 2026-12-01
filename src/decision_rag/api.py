"""HTTP API. API keys stay on this server; clients only send the question or scenario."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from decision_rag.config import get_settings
from decision_rag.factory import (
    build_client,
    build_compliance,
    build_generator,
    build_navigator,
)
from decision_rag.jev.client import JevError
from decision_rag.models import DecisionResult
from decision_rag.navigation.generate import GeneratedAnswer, GenerationError
from decision_rag.navigation.navigator import NavigationResult
from decision_rag.questions import NAV_BUDGET


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
        examples=["個人データを第三者に提供するときに本人の同意は必要ですか？"],
    )
    generate: bool = True


class AnswerResponse(BaseModel):
    retrieval: NavigationResult
    answer: GeneratedAnswer | None
    generation_error: str | None = None


class DecisionRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=4000)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    client = build_client(settings)
    generator = build_generator(settings)
    app.state.navigator = build_navigator(settings, client)
    app.state.generator = generator
    app.state.compliance = build_compliance(settings, client)
    try:
        yield
    finally:
        await client.aclose()
        await generator.aclose()


app = FastAPI(title="DecisionRAG (APPI × TypeSafe Jev)", version="0.2.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz(request: Request) -> dict[str, object]:
    navigator = request.app.state.navigator
    return {
        "status": "ok",
        "groups": len(navigator.tree.groups),
        "articles": len(navigator.tree.articles),
        "passages": len(navigator.corpus),
        "generation": request.app.state.generator.enabled,
    }


@app.post("/v1/answers", response_model=AnswerResponse)
async def answer(body: QuestionRequest, request: Request) -> AnswerResponse:
    """DecisionRAG: navigate the statute tree with Jev, then answer with Claude."""
    try:
        retrieval = await request.app.state.navigator.navigate(body.question)
    except JevError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    if not body.generate:
        return AnswerResponse(retrieval=retrieval, answer=None)
    try:
        generated = await request.app.state.generator.generate(
            retrieval, NAV_BUDGET["answer_passages"]
        )
    except GenerationError as error:
        # Retrieval succeeded; say plainly that no answer was generated rather than faking one.
        return AnswerResponse(retrieval=retrieval, answer=None, generation_error=str(error))
    return AnswerResponse(retrieval=retrieval, answer=generated)


@app.post("/v1/decisions", response_model=DecisionResult)
async def create_decision(body: DecisionRequest, request: Request) -> DecisionResult:
    """(Compliance PoC) Truth-table decision for a scenario."""
    try:
        return await request.app.state.compliance.decide(body.scenario)
    except JevError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
