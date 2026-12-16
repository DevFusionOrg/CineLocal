"""Offline inference runtime using ONNX Runtime + SQLite FTS5 (no PyTorch dependency at runtime)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from cinelocal_engine.config import EnginePaths
from cinelocal_engine.models.recommender import dequantize_embeddings_int8
from cinelocal_engine.search.semantic import (
    bm25_search_sqlite,
    mmr_rerank,
    reciprocal_rank_fusion,
)


@dataclass
class MovieItem:
    item_idx: int
    movie_id: int
    tmdb_id: int | None
    title: str
    year: int | None
    genres: list[str]
    tags: list[str]
    avg_rating: float
    rating_count: int


class CineLocalRuntime:
    """Self-contained offline inference engine powered by INT8 ONNX models & SQLite FTS5."""

    def __init__(self, paths: EnginePaths | None = None, use_int8: bool = True) -> None:
        self.paths = paths or EnginePaths()
        self._check_artifacts(use_int8)

        self.conn = sqlite3.connect(self.paths.catalog_db, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        # Load quantized INT8 item embeddings and dequantize into fast float32 matrix (<3 MB RAM)
        cf_npz = np.load(self.paths.item_embeddings_path)
        self.cf_embeddings = dequantize_embeddings_int8(cf_npz["q"], cf_npz["scales"])
        self.cf_biases = (
            cf_npz["biases"].astype(np.float32)
            if "biases" in cf_npz
            else np.zeros(len(self.cf_embeddings), dtype=np.float32)
        )

        sem_npz = np.load(self.paths.semantic_embeddings_path)
        self.sem_embeddings = dequantize_embeddings_int8(sem_npz["q"], sem_npz["scales"])

        rec_model_path = (
            self.paths.recommender_int8_onnx if use_int8 else self.paths.recommender_fp32_onnx
        )
        txt_model_path = (
            self.paths.text_encoder_int8_onnx if use_int8 else self.paths.text_encoder_fp32_onnx
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self.rec_session = ort.InferenceSession(
            str(rec_model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.txt_session = ort.InferenceSession(
            str(txt_model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(
            str(self.paths.artifacts_dir / "tokenizer" / "tokenizer.json")
        )
        self.tokenizer.enable_truncation(max_length=64)
        self.tokenizer.enable_padding(length=64)

        with self.paths.metadata_json.open("r", encoding="utf-8") as f:
            self.metadata: dict[str, Any] = json.load(f)

        # Build fast movie_id <-> item_idx lookup from SQLite
        rows = self.conn.execute(
            "SELECT item_idx, movie_id, tmdb_id, clean_title, year, genres, tags, avg_rating, rating_count "
            "FROM movies ORDER BY item_idx ASC;"
        ).fetchall()
        self.items: list[MovieItem] = []
        self.movie_id_to_idx: dict[int, int] = {}
        self.tmdb_id_to_idx: dict[int, int] = {}
        for r in rows:
            item = MovieItem(
                item_idx=int(r["item_idx"]),
                movie_id=int(r["movie_id"]),
                tmdb_id=int(r["tmdb_id"]) if r["tmdb_id"] is not None else None,
                title=str(r["clean_title"]),
                year=int(r["year"]) if r["year"] is not None else None,
                genres=[g.strip() for g in str(r["genres"]).split(",") if g.strip()],
                tags=[t.strip() for t in str(r["tags"]).split(",") if t.strip()],
                avg_rating=float(r["avg_rating"]),
                rating_count=int(r["rating_count"]),
            )
            self.items.append(item)
            self.movie_id_to_idx[item.movie_id] = item.item_idx
            if item.tmdb_id is not None:
                self.tmdb_id_to_idx[item.tmdb_id] = item.item_idx

    def _check_artifacts(self, use_int8: bool) -> None:
        required: list[Path] = [
            self.paths.catalog_db,
            self.paths.item_embeddings_path,
            self.paths.semantic_embeddings_path,
            self.paths.metadata_json,
            self.paths.recommender_int8_onnx if use_int8 else self.paths.recommender_fp32_onnx,
            self.paths.text_encoder_int8_onnx if use_int8 else self.paths.text_encoder_fp32_onnx,
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing engine artifacts. Run `python -m cinelocal_engine.cli build` first. "
                f"Missing: {missing}"
            )

    def close(self) -> None:
        self.conn.close()

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a natural-language query into a 384-d L2-normalized vector via ONNX Runtime."""
        encoding = self.tokenizer.encode(query)
        input_ids = np.asarray([encoding.ids], dtype=np.int64)
        attention_mask = np.asarray([encoding.attention_mask], dtype=np.int64)
        outputs = self.txt_session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
        )
        return outputs[0][0].astype(np.float32)

    def compute_user_vector(self, liked_movie_ids: list[int]) -> tuple[np.ndarray, list[int]]:
        """Compute an on-device user taste vector using UserHistoryOnnxWrapper."""
        indices = [
            self.movie_id_to_idx[mid] for mid in liked_movie_ids if mid in self.movie_id_to_idx
        ]
        if not indices:
            raise ValueError("None of the provided liked_movie_ids exist in the catalog.")
        ages = np.arange(len(indices) - 1, -1, -1, dtype=np.float32)
        weights = np.exp(-0.12 * ages)
        weights /= weights.sum()
        pooled = (self.cf_embeddings[indices] * weights[:, None]).sum(axis=0, keepdims=True)
        out = self.rec_session.run(None, {"pooled_history": pooled.astype(np.float32)})[0][0]
        return out.astype(np.float32), indices

    def _explain_recommendation(
        self,
        candidate_idx: int,
        seed_indices: list[int],
    ) -> dict[str, Any]:
        cand = self.items[candidate_idx]
        cand_vec = self.cf_embeddings[candidate_idx]
        sims = self.cf_embeddings[seed_indices] @ cand_vec
        best_seed_pos = int(np.argmax(sims))
        anchor = self.items[seed_indices[best_seed_pos]]

        shared_genres = [g for g in cand.genres if g in set(anchor.genres)]
        shared_tags = [t for t in cand.tags if t in set(anchor.tags)][:4]
        reasons = [f"Similar taste profile to '{anchor.title}'"]
        if shared_genres:
            reasons.append(f"Shared genres: {', '.join(shared_genres)}")
        if shared_tags:
            reasons.append(f"Shared themes: {', '.join(shared_tags)}")

        return {
            "anchor_movie": anchor.title,
            "shared_genres": shared_genres,
            "shared_themes": shared_tags,
            "summary": " • ".join(reasons),
        }

    def recommend(
        self,
        liked_movie_ids: list[int],
        excluded_movie_ids: list[int] | None = None,
        top_k: int = 10,
        diversity: float = 0.2,
    ) -> list[dict[str, Any]]:
        """Generate personalized offline recommendations with explanations and diversity control."""
        user_vec, seed_indices = self.compute_user_vector(liked_movie_ids)
        excluded_set = set(seed_indices)
        if excluded_movie_ids:
            for mid in excluded_movie_ids:
                if mid in self.movie_id_to_idx:
                    excluded_set.add(self.movie_id_to_idx[mid])

        scores = (self.cf_embeddings @ user_vec) + self.cf_biases
        pool_k = min(len(scores), max(top_k * 6, 80) + len(excluded_set))
        top_pool = np.argpartition(scores, -pool_k)[-pool_k:]
        top_pool = top_pool[np.argsort(scores[top_pool])[::-1]]

        candidates = [int(i) for i in top_pool if int(i) not in excluded_set][: max(top_k * 5, 60)]
        rel_map = {idx: float(scores[idx]) for idx in candidates}
        reranked = mmr_rerank(candidates, rel_map, self.cf_embeddings, top_k=top_k, diversity=diversity)

        results: list[dict[str, Any]] = []
        for idx in reranked:
            item = self.items[idx]
            results.append(
                {
                    "movie_id": item.movie_id,
                    "tmdb_id": item.tmdb_id,
                    "title": item.title,
                    "year": item.year,
                    "genres": item.genres,
                    "tags": item.tags[:5],
                    "avg_rating": round(item.avg_rating, 2),
                    "score": round(float(scores[idx]), 4),
                    "explanation": self._explain_recommendation(idx, seed_indices),
                }
            )
        return results

    def group_recommend(
        self,
        member_histories: list[list[int]],
        top_k: int = 10,
        diversity: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Privacy-preserving Group Watch: blends ephemeral member taste vectors with fairness scoring."""
        if len(member_histories) < 2:
            raise ValueError("Group Watch requires at least 2 member histories.")

        member_vecs: list[np.ndarray] = []
        all_seen: set[int] = set()
        for hist in member_histories:
            u_vec, indices = self.compute_user_vector(hist)
            member_vecs.append(u_vec)
            all_seen.update(indices)

        # Fairness-aware scoring: balance mean group score and minimum member satisfaction (Nash-like)
        member_mat = np.stack(member_vecs, axis=0)  # [M, D]
        per_member_scores = (self.cf_embeddings @ member_mat.T) + self.cf_biases[:, None]  # [N, M]
        mean_scores = per_member_scores.mean(axis=1)
        min_scores = per_member_scores.min(axis=1)
        fair_scores = 0.65 * mean_scores + 0.35 * min_scores

        pool_k = min(len(fair_scores), max(top_k * 6, 80) + len(all_seen))
        top_pool = np.argpartition(fair_scores, -pool_k)[-pool_k:]
        top_pool = top_pool[np.argsort(fair_scores[top_pool])[::-1]]

        candidates = [int(i) for i in top_pool if int(i) not in all_seen][: max(top_k * 5, 60)]
        rel_map = {idx: float(fair_scores[idx]) for idx in candidates}
        reranked = mmr_rerank(candidates, rel_map, self.cf_embeddings, top_k=top_k, diversity=diversity)

        results: list[dict[str, Any]] = []
        for idx in reranked:
            item = self.items[idx]
            results.append(
                {
                    "movie_id": item.movie_id,
                    "tmdb_id": item.tmdb_id,
                    "title": item.title,
                    "year": item.year,
                    "genres": item.genres,
                    "group_score": round(float(fair_scores[idx]), 4),
                    "member_affinities": [round(float(s), 4) for s in per_member_scores[idx]],
                }
            )
        return results

    def search(
        self,
        query: str,
        top_k: int = 10,
        diversity: float = 0.15,
        genre: str | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
    ) -> list[dict[str, Any]]:
        """Offline hybrid semantic (INT8 MiniLM ONNX) + lexical (SQLite FTS5 BM25) search."""
        query_vec = self.encode_query(query)
        dense_scores = self.sem_embeddings @ query_vec

        dense_pool_k = min(len(dense_scores), 150)
        dense_top = np.argpartition(dense_scores, -dense_pool_k)[-dense_pool_k:]
        dense_ranked = [int(i) for i in dense_top[np.argsort(dense_scores[dense_top])[::-1]]]

        bm25_hits = bm25_search_sqlite(self.conn, query, limit=150)
        bm25_ranked = [idx for idx, _ in bm25_hits]

        rrf_scores = reciprocal_rank_fusion(dense_ranked, bm25_ranked)
        # Blend small dense tie-breaker so pure semantic quality ranks cleanly
        for idx in list(rrf_scores.keys()):
            rrf_scores[idx] += 0.015 * float(dense_scores[idx])

        # Apply optional structured filters
        filtered: list[int] = []
        genre_lower = genre.strip().lower() if genre else None
        for idx in sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True):
            item = self.items[idx]
            if genre_lower and genre_lower not in {g.lower() for g in item.genres}:
                continue
            if min_year is not None and (item.year is None or item.year < min_year):
                continue
            if max_year is not None and (item.year is None or item.year > max_year):
                continue
            filtered.append(idx)
            if len(filtered) >= max(top_k * 5, 60):
                break

        reranked = mmr_rerank(
            filtered,
            rrf_scores,
            self.sem_embeddings,
            top_k=top_k,
            diversity=diversity,
        )

        return [
            {
                "movie_id": self.items[idx].movie_id,
                "tmdb_id": self.items[idx].tmdb_id,
                "title": self.items[idx].title,
                "year": self.items[idx].year,
                "genres": self.items[idx].genres,
                "tags": self.items[idx].tags[:5],
                "avg_rating": round(self.items[idx].avg_rating, 2),
                "semantic_similarity": round(float(dense_scores[idx]), 4),
                "hybrid_score": round(float(rrf_scores[idx]), 4),
            }
            for idx in reranked
        ]
