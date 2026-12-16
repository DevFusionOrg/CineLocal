"""Reproducible offline evaluation & latency/footprint benchmarks."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from cinelocal_engine.config import EnginePaths
from cinelocal_engine.data.movielens import PreparedDataset, load_and_prepare_dataset
from cinelocal_engine.models.recommender import dequantize_embeddings_int8
from cinelocal_engine.service import CineLocalRuntime


def _ndcg_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(ranked[:k], start=1):
        if int(item) in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg


def _recall_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in ranked[:k] if int(item) in relevant)
    return hits / float(len(relevant))


def _hit_rate_at_k(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    return 1.0 if any(int(item) in relevant for item in ranked[:k]) else 0.0


def _evaluate_rankings(
    user_eval_rows: list[tuple[np.ndarray, set[int]]],
    score_fn,
    k_values: tuple[int, ...] = (10, 20),
) -> dict[str, float]:
    metrics: dict[str, list[float]] = {
        f"{m}@{k}": [] for k in k_values for m in ("HR", "Recall", "NDCG")
    }
    latencies_ms: list[float] = []

    for train_items, test_set in user_eval_rows:
        t0 = time.perf_counter()
        scores = score_fn(train_items).copy()
        scores[train_items] = -1e9
        max_k = max(k_values)
        top_pool = np.argpartition(scores, -max_k)[-max_k:]
        ranked = top_pool[np.argsort(scores[top_pool])[::-1]]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for k in k_values:
            metrics[f"HR@{k}"].append(_hit_rate_at_k(ranked, test_set, k))
            metrics[f"Recall@{k}"].append(_recall_at_k(ranked, test_set, k))
            metrics[f"NDCG@{k}"].append(_ndcg_at_k(ranked, test_set, k))

    out = {name: round(float(np.mean(vals)), 4) for name, vals in metrics.items()}
    out["p50_latency_ms"] = round(float(np.percentile(latencies_ms, 50)), 2)
    out["p95_latency_ms"] = round(float(np.percentile(latencies_ms, 95)), 2)
    return out


def _file_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 3) if path.exists() else 0.0


def run_benchmarks(paths: EnginePaths | None = None, max_eval_users: int = 300) -> dict[str, Any]:
    """Benchmark Popularity, Genre-Heuristic (v0.1 baseline), FP32 Two-Tower, and INT8 Two-Tower."""
    paths = paths or EnginePaths()
    dataset: PreparedDataset = load_and_prepare_dataset(paths)

    train_by_user: dict[int, np.ndarray] = {}
    for uid, grp in dataset.train_interactions.groupby("user_idx", sort=False):
        train_by_user[int(uid)] = grp["item_idx"].to_numpy(dtype=np.int64)

    test_by_user: dict[int, set[int]] = {}
    for uid, grp in dataset.test_interactions.groupby("user_idx", sort=False):
        test_by_user[int(uid)] = set(grp["item_idx"].astype(int).tolist())

    eval_users = [
        (train_by_user[uid], test_by_user[uid])
        for uid in sorted(test_by_user.keys())[:max_eval_users]
        if uid in train_by_user and len(test_by_user[uid]) > 0
    ]

    num_items = len(dataset.movies)
    # 1. Popularity baseline (from training counts only)
    pop_counts = np.zeros(num_items, dtype=np.float32)
    for idx in dataset.train_interactions["item_idx"].to_numpy(dtype=np.int64):
        pop_counts[idx] += 1.0
    pop_norm = pop_counts / max(float(pop_counts.max()), 1.0)

    # 2. Genre-Frequency Heuristic (mirrors original MovieLens Android RecommendationViewModel)
    item_genres = dataset.movies["genres_list"].tolist()
    genre_to_items: dict[str, list[int]] = {}
    for idx, gs in enumerate(item_genres):
        for g in gs:
            genre_to_items.setdefault(g, []).append(idx)

    def genre_heuristic_score(train_items: np.ndarray) -> np.ndarray:
        counts: Counter[str] = Counter()
        for idx in train_items:
            for g in item_genres[int(idx)]:
                counts[g] += 1
        top_genres = [g for g, _ in counts.most_common(3)]
        scores = pop_norm * 0.25
        for rank, g in enumerate(top_genres):
            weight = 1.0 / (rank + 1)
            for item_idx in genre_to_items.get(g, []):
                scores[item_idx] += weight
        return scores

    # 3 & 4. FP32 vs INT8 Two-Tower ONNX Runtime evaluation
    cf_npz = np.load(paths.item_embeddings_path)
    cf_int8_deq = dequantize_embeddings_int8(cf_npz["q"], cf_npz["scales"])
    cf_biases = (
        cf_npz["biases"].astype(np.float32)
        if "biases" in cf_npz
        else np.zeros(len(cf_int8_deq), dtype=np.float32)
    )
    cf_fp32 = np.load(paths.artifacts_dir / "item_cf_embeddings_fp32.npy")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    fp32_sess = ort.InferenceSession(
        str(paths.recommender_fp32_onnx), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    int8_sess = ort.InferenceSession(
        str(paths.recommender_int8_onnx), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    def make_onnx_scorer(session: ort.InferenceSession, item_mat: np.ndarray):
        def _score(train_items: np.ndarray) -> np.ndarray:
            recent = train_items[-32:]
            ages = np.arange(len(recent) - 1, -1, -1, dtype=np.float32)
            weights = np.exp(-0.12 * ages)
            weights /= weights.sum()
            pooled = (item_mat[recent] * weights[:, None]).sum(axis=0, keepdims=True)
            u_vec = session.run(None, {"pooled_history": pooled.astype(np.float32)})[0][0]
            return (item_mat @ u_vec) + cf_biases

        return _score

    results = {
        "dataset": "ml-latest-small",
        "num_movies": num_items,
        "num_eval_users": len(eval_users),
        "models": {
            "Popularity": _evaluate_rankings(eval_users, lambda _: pop_norm),
            "GenreHeuristic_v0_1": _evaluate_rankings(eval_users, genre_heuristic_score),
            "TwoTower_FP32_ONNX": _evaluate_rankings(
                eval_users, make_onnx_scorer(fp32_sess, cf_fp32)
            ),
            "TwoTower_INT8_ONNX": _evaluate_rankings(
                eval_users, make_onnx_scorer(int8_sess, cf_int8_deq)
            ),
        },
        "artifact_sizes_mb": {
            "recommender_fp32_onnx": _file_mb(paths.recommender_fp32_onnx),
            "recommender_int8_onnx": _file_mb(paths.recommender_int8_onnx),
            "text_encoder_fp32_onnx": _file_mb(paths.text_encoder_fp32_onnx),
            "text_encoder_int8_onnx": _file_mb(paths.text_encoder_int8_onnx),
            "item_cf_embeddings_fp32_npy": _file_mb(
                paths.artifacts_dir / "item_cf_embeddings_fp32.npy"
            ),
            "item_cf_embeddings_int8_npz": _file_mb(paths.item_embeddings_path),
            "item_semantic_embeddings_int8_npz": _file_mb(paths.semantic_embeddings_path),
            "catalog_sqlite": _file_mb(paths.catalog_db),
        },
    }

    # Measure end-to-end offline hybrid semantic search latency on realistic queries
    runtime = CineLocalRuntime(paths=paths, use_int8=True)
    try:
        sample_queries = [
            "slow burn sci fi mystery mind bending",
            "animated family adventure heart warming",
            "gritty crime thriller twist ending",
            "time travel paradox romance",
            "classic cyberpunk dystopian future",
        ]
        search_latencies: list[float] = []
        for q in sample_queries:
            t0 = time.perf_counter()
            runtime.search(q, top_k=10)
            search_latencies.append((time.perf_counter() - t0) * 1000.0)
        results["hybrid_search_latency_ms"] = {
            "p50": round(float(np.percentile(search_latencies, 50)), 2),
            "p95": round(float(np.percentile(search_latencies, 95)), 2),
        }
    finally:
        runtime.close()

    with paths.benchmark_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
