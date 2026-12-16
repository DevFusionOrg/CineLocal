"""Unit and API tests for cinelocal-engine (runs offline with synthetic fixtures)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from cinelocal_engine.api.app import create_app
from cinelocal_engine.config import EnginePaths
from cinelocal_engine.data.movielens import PreparedDataset, build_sqlite_catalog
from cinelocal_engine.models.recommender import (
    dequantize_embeddings_int8,
    export_recommender_onnx,
    quantize_embeddings_int8,
    train_two_tower_model,
)
from cinelocal_engine.search.semantic import (
    bm25_search_sqlite,
    mmr_rerank,
    reciprocal_rank_fusion,
)


def _make_synthetic_dataset() -> PreparedDataset:
    movies = pd.DataFrame(
        [
            {
                "movieId": 1,
                "tmdbId": 862,
                "imdbId": 114709,
                "title": "Toy Story (1995)",
                "clean_title": "Toy Story",
                "year": 1995,
                "genres_list": ["Animation", "Comedy", "Family"],
                "genres_text": "Animation, Comedy, Family",
                "tags_text": "pixar, toys, friendship",
                "avg_rating": 4.2,
                "rating_count": 120,
                "search_document": "Toy Story (1995) | Genres: Animation, Comedy, Family | Themes: pixar, toys, friendship",
                "item_idx": 0,
            },
            {
                "movieId": 2,
                "tmdbId": 603,
                "imdbId": 133093,
                "title": "The Matrix (1999)",
                "clean_title": "The Matrix",
                "year": 1999,
                "genres_list": ["Action", "Sci-Fi"],
                "genres_text": "Action, Sci-Fi",
                "tags_text": "cyberpunk, simulation, philosophy",
                "avg_rating": 4.5,
                "rating_count": 200,
                "search_document": "The Matrix (1999) | Genres: Action, Sci-Fi | Themes: cyberpunk, simulation, philosophy",
                "item_idx": 1,
            },
            {
                "movieId": 3,
                "tmdbId": 27205,
                "imdbId": 1375666,
                "title": "Inception (2010)",
                "clean_title": "Inception",
                "year": 2010,
                "genres_list": ["Action", "Sci-Fi", "Thriller"],
                "genres_text": "Action, Sci-Fi, Thriller",
                "tags_text": "dreams, nonlinear, mind-bending",
                "avg_rating": 4.4,
                "rating_count": 180,
                "search_document": "Inception (2010) | Genres: Action, Sci-Fi, Thriller | Themes: dreams, nonlinear, mind-bending",
                "item_idx": 2,
            },
            {
                "movieId": 4,
                "tmdbId": 157336,
                "imdbId": 816692,
                "title": "Interstellar (2014)",
                "clean_title": "Interstellar",
                "year": 2014,
                "genres_list": ["Adventure", "Drama", "Sci-Fi"],
                "genres_text": "Adventure, Drama, Sci-Fi",
                "tags_text": "space, time dilation, emotional",
                "avg_rating": 4.4,
                "rating_count": 175,
                "search_document": "Interstellar (2014) | Genres: Adventure, Drama, Sci-Fi | Themes: space, time dilation, emotional",
                "item_idx": 3,
            },
            {
                "movieId": 5,
                "tmdbId": 585,
                "imdbId": 198781,
                "title": "Monsters, Inc. (2001)",
                "clean_title": "Monsters, Inc.",
                "year": 2001,
                "genres_list": ["Animation", "Comedy", "Family"],
                "genres_text": "Animation, Comedy, Family",
                "tags_text": "pixar, monsters, heartwarming",
                "avg_rating": 4.1,
                "rating_count": 140,
                "search_document": "Monsters, Inc. (2001) | Genres: Animation, Comedy, Family | Themes: pixar, monsters, heartwarming",
                "item_idx": 4,
            },
        ]
    )

    # 20 synthetic users watching either Sci-Fi cluster (1,2,3) or Family cluster (0,4)
    rows = []
    for u in range(20):
        seq = [1, 2, 3] if u % 2 == 0 else [0, 4, 0]
        for t, item_idx in enumerate(seq):
            rows.append(
                {
                    "userId": u + 1,
                    "user_idx": u,
                    "movieId": int(movies.iloc[item_idx]["movieId"]),
                    "item_idx": item_idx,
                    "rating": 4.5,
                    "timestamp": 1000 + t,
                }
            )
    train_df = pd.DataFrame(rows)
    test_df = train_df.iloc[:2].copy()
    return PreparedDataset(
        movies=movies,
        train_interactions=train_df,
        test_interactions=test_df,
        genre_vocab=["Action", "Adventure", "Animation", "Comedy", "Drama", "Family", "Sci-Fi", "Thriller"],
        movie_id_to_idx={1: 0, 2: 1, 3: 2, 4: 3, 5: 4},
        idx_to_movie_id=[1, 2, 3, 4, 5],
    )


def test_int8_quantization_preserves_cosine_direction() -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(64, 384)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)

    q, scales = quantize_embeddings_int8(raw)
    assert q.dtype == np.int8
    deq = dequantize_embeddings_int8(q, scales)
    deq /= np.linalg.norm(deq, axis=1, keepdims=True)

    cos_sim = np.sum(raw * deq, axis=1)
    assert float(cos_sim.min()) > 0.995


def test_sqlite_fts5_and_mmr_rerank(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset()
    db_path = build_sqlite_catalog(ds.movies, tmp_path / "catalog.sqlite")

    conn = sqlite3.connect(db_path)
    try:
        hits = bm25_search_sqlite(conn, "cyberpunk simulation!", limit=5)
        assert hits
        assert hits[0][0] == 1  # The Matrix
    finally:
        conn.close()

    embs = np.eye(5, dtype=np.float32)
    embs[2] = embs[1]  # Make item 2 identical to item 1 to test diversity penalty
    embs[2] /= np.linalg.norm(embs[2])
    rel = {0: 0.7, 1: 0.95, 2: 0.94, 3: 0.8}
    reranked = mmr_rerank([1, 2, 3, 0], rel, embs, top_k=3, diversity=0.7)
    assert reranked[0] == 1
    assert reranked[1] == 3  # Diverse item beats duplicate item 2

    fused = reciprocal_rank_fusion([1, 2, 3], [2, 1])
    assert fused[1] > fused[3]


def test_two_tower_training_and_onnx_export(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset()
    rng = np.random.default_rng(7)
    sem = rng.normal(size=(len(ds.movies), 32)).astype(np.float32)
    sem /= np.linalg.norm(sem, axis=1, keepdims=True)

    model, cf_embs, _biases, summary = train_two_tower_model(
        ds, sem, embed_dim=16, epochs=3, batch_size=16, num_negatives=4
    )
    assert cf_embs.shape == (5, 16)
    assert summary.epochs == 3

    fp32_path, int8_path = export_recommender_onnx(
        model, tmp_path / "rec_fp32.onnx", tmp_path / "rec_int8.onnx"
    )
    assert fp32_path.exists()
    assert int8_path.exists()


class _DummyTextSession:
    """Minimal ONNX Runtime-compatible stub to test FastAPI & runtime without HF downloads."""

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def run(self, _outputs, _inputs):
        vec = np.zeros((1, self.dim), dtype=np.float32)
        vec[0, 0] = 1.0
        return [vec]


class _DummyEncoding:
    def __init__(self) -> None:
        self.ids = [101, 200, 300, 102]
        self.attention_mask = [1, 1, 1, 1]


class _DummyTokenizer:
    def enable_truncation(self, **_kwargs) -> None:
        pass

    def enable_padding(self, **_kwargs) -> None:
        pass

    def encode(self, _text: str) -> _DummyEncoding:
        return _DummyEncoding()


def test_fastapi_endpoints_with_synthetic_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _make_synthetic_dataset()
    paths = EnginePaths(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
    paths.ensure_dirs()
    build_sqlite_catalog(ds.movies, paths.catalog_db)

    sem = np.zeros((5, 32), dtype=np.float32)
    sem[1, 0] = 1.0
    sem[2, 0] = 0.9
    sem[2, 1] = 0.4
    sem[3, 0] = 0.85
    sem[0, 2] = 1.0
    sem[4, 2] = 0.95
    sem /= np.linalg.norm(sem, axis=1, keepdims=True)

    model, cf_embs, cf_biases, _ = train_two_tower_model(
        ds, sem, embed_dim=16, epochs=2, batch_size=16, num_negatives=4
    )
    export_recommender_onnx(model, paths.recommender_fp32_onnx, paths.recommender_int8_onnx)

    cf_q, cf_s = quantize_embeddings_int8(cf_embs)
    np.savez_compressed(paths.item_embeddings_path, q=cf_q, scales=cf_s, biases=cf_biases)
    sem_q, sem_s = quantize_embeddings_int8(sem)
    np.savez_compressed(paths.semantic_embeddings_path, q=sem_q, scales=sem_s)

    # Create dummy text onnx + tokenizer folder so artifact check passes cleanly
    torch.onnx.export(
        torch.nn.Identity(),
        (torch.zeros((1, 4), dtype=torch.float32),),
        str(paths.text_encoder_int8_onnx),
        opset_version=17,
        dynamo=False,
    )
    tok_dir = paths.artifacts_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    with paths.metadata_json.open("w", encoding="utf-8") as f:
        json.dump({"dataset": "synthetic"}, f)

    monkeypatch.setattr(
        "cinelocal_engine.service.Tokenizer.from_file",
        lambda *_a, **_kw: _DummyTokenizer(),
    )
    real_ort_session = __import__("onnxruntime").InferenceSession

    def _patched_session(model_path: str, *args, **kwargs):
        if Path(model_path).name == paths.text_encoder_int8_onnx.name:
            return _DummyTextSession(32)
        return real_ort_session(model_path, *args, **kwargs)

    monkeypatch.setattr("cinelocal_engine.service.ort.InferenceSession", _patched_session)

    app = create_app(paths=paths)
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "CineLocal" in root.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["catalog_movies"] == 5
        assert health.json()["cloud_calls"] == 0

        rec = client.post("/recommend", json={"liked_movie_ids": [2], "top_k": 3})
        assert rec.status_code == 200
        assert len(rec.json()["recommendations"]) == 3
        assert "explanation" in rec.json()["recommendations"][0]

        grp = client.post(
            "/group-recommend",
            json={"member_histories": [[2], [1]], "top_k": 2},
        )
        assert grp.status_code == 200
        assert len(grp.json()["group_recommendations"]) == 2
        assert len(grp.json()["group_recommendations"][0]["member_affinities"]) == 2

        srch = client.get("/search", params={"q": "cyberpunk simulation", "top_k": 3})
        assert srch.status_code == 200
        assert srch.json()["results"][0]["title"] == "The Matrix"
