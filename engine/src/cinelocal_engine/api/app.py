"""FastAPI local REST API for CineLocal offline recommendation & semantic search."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from cinelocal_engine.api.demo_ui import DEMO_HTML
from cinelocal_engine.config import EnginePaths
from cinelocal_engine.service import CineLocalRuntime


class RecommendRequest(BaseModel):
    liked_movie_ids: list[int] = Field(..., min_length=1, description="MovieLens movie IDs liked by the user")
    excluded_movie_ids: list[int] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=50)
    diversity: float = Field(default=0.2, ge=0.0, le=0.95)


class GroupRecommendRequest(BaseModel):
    member_histories: list[list[int]] = Field(
        ...,
        min_length=2,
        max_length=8,
        description="List of liked MovieLens ID lists, one per participant",
    )
    top_k: int = Field(default=10, ge=1, le=50)
    diversity: float = Field(default=0.25, ge=0.0, le=0.95)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=256)
    top_k: int = Field(default=10, ge=1, le=50)
    diversity: float = Field(default=0.15, ge=0.0, le=0.95)
    genre: str | None = None
    min_year: int | None = None
    max_year: int | None = None


def create_app(paths: EnginePaths | None = None) -> FastAPI:
    runtime_holder: dict[str, CineLocalRuntime] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime_holder["runtime"] = CineLocalRuntime(paths=paths, use_int8=True)
        try:
            yield
        finally:
            runtime = runtime_holder.pop("runtime", None)
            if runtime is not None:
                runtime.close()

    app = FastAPI(
        title="CineLocal Offline Engine",
        version="0.1.0",
        description="Privacy-first, on-device movie recommendation & semantic search API",
        lifespan=lifespan,
    )

    def _get_runtime() -> CineLocalRuntime:
        rt = runtime_holder.get("runtime")
        if rt is None:
            raise HTTPException(status_code=503, detail="Engine runtime not initialized")
        return rt

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=DEMO_HTML)

    @app.get("/health")
    def health() -> dict[str, Any]:
        rt = _get_runtime()
        return {
            "status": "ok",
            "catalog_movies": len(rt.items),
            "quantization": "int8",
            "cloud_calls": 0,
        }

    @app.post("/recommend")
    def recommend(req: RecommendRequest) -> dict[str, Any]:
        rt = _get_runtime()
        try:
            items = rt.recommend(
                liked_movie_ids=req.liked_movie_ids,
                excluded_movie_ids=req.excluded_movie_ids,
                top_k=req.top_k,
                diversity=req.diversity,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"count": len(items), "recommendations": items}

    @app.post("/group-recommend")
    def group_recommend(req: GroupRecommendRequest) -> dict[str, Any]:
        rt = _get_runtime()
        try:
            items = rt.group_recommend(
                member_histories=req.member_histories,
                top_k=req.top_k,
                diversity=req.diversity,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"count": len(items), "group_recommendations": items}

    @app.post("/search")
    def search_post(req: SearchRequest) -> dict[str, Any]:
        rt = _get_runtime()
        items = rt.search(
            query=req.query,
            top_k=req.top_k,
            diversity=req.diversity,
            genre=req.genre,
            min_year=req.min_year,
            max_year=req.max_year,
        )
        return {"query": req.query, "count": len(items), "results": items}

    @app.get("/search")
    def search_get(
        q: str = Query(..., min_length=1, max_length=256),
        top_k: int = Query(default=10, ge=1, le=50),
        diversity: float = Query(default=0.15, ge=0.0, le=0.95),
        genre: str | None = None,
    ) -> dict[str, Any]:
        rt = _get_runtime()
        items = rt.search(query=q, top_k=top_k, diversity=diversity, genre=genre)
        return {"query": q, "count": len(items), "results": items}

    return app


app = create_app()
