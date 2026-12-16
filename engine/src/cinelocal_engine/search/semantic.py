"""MiniLM semantic encoder, ONNX INT8 export, SQLite FTS5 BM25, RRF, and MMR."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np

from cinelocal_engine.config import EMBEDDING_MODEL_NAME

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def encode_catalog_and_export_onnx(
    documents: list[str],
    fp32_path: Path,
    int8_path: Path,
    tokenizer_dir: Path,
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 128,
) -> np.ndarray:
    """Encode all catalog movie documents and export MiniLM text encoder to FP32 & INT8 ONNX."""
    import torch
    import torch.nn.functional as F
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sentence_transformers import SentenceTransformer
    from torch import nn

    class _OnnxTextEncoderWrapper(nn.Module):
        """Wraps HuggingFace transformer backbone + mean pooling + L2 norm for ONNX export."""

        def __init__(self, transformer_module: nn.Module) -> None:
            super().__init__()
            self.backbone = transformer_module

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            token_embeddings = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask_expanded, dim=1)
            counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = summed / counts
            return F.normalize(pooled, p=2, dim=-1)

    st_model = SentenceTransformer(model_name, device="cpu")
    embeddings = st_model.encode(
        documents,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    first_module = st_model[0]
    auto_model = first_module.auto_model.eval().cpu()
    tokenizer = first_module.tokenizer
    tokenizer.save_pretrained(str(tokenizer_dir))

    wrapper = _OnnxTextEncoderWrapper(auto_model).eval()
    sample = tokenizer(
        ["slow burn sci fi mystery"],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    torch.onnx.export(
        wrapper,
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["sentence_embedding"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "sentence_embedding": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return embeddings


def bm25_search_sqlite(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 100,
) -> list[tuple[int, float]]:
    """Run sanitized SQLite FTS5 BM25 keyword search returning (item_idx, bm25_rank_score)."""
    tokens = _FTS_TOKEN_RE.findall(query.lower())
    if not tokens:
        return []
    # Use OR across sanitized alphanumeric tokens so natural-language queries match partially
    fts_expr = " OR ".join(f'"{t}"' for t in tokens[:12])
    sql = """
        SELECT rowid, -bm25(movies_fts) AS score
        FROM movies_fts
        WHERE movies_fts MATCH ?
        ORDER BY score DESC
        LIMIT ?;
    """
    rows = conn.execute(sql, (fts_expr, limit)).fetchall()
    return [(int(r[0]), float(r[1])) for r in rows]


def mmr_rerank(
    candidate_indices: list[int],
    relevance_scores: dict[int, float],
    item_embeddings: np.ndarray,
    top_k: int,
    diversity: float = 0.25,
) -> list[int]:
    """Maximal Marginal Relevance (MMR) re-ranking to balance accuracy vs filter-bubble diversity.

    diversity=0.0 returns pure relevance order; higher values penalize redundant neighbors.
    """
    if not candidate_indices:
        return []
    diversity = float(np.clip(diversity, 0.0, 0.95))
    lambda_rel = 1.0 - diversity

    # Normalize relevance scores to [0, 1]
    raw = np.array([relevance_scores[i] for i in candidate_indices], dtype=np.float32)
    r_min, r_max = float(raw.min()), float(raw.max())
    denom = max(r_max - r_min, 1e-8)
    norm_rel = {idx: (relevance_scores[idx] - r_min) / denom for idx in candidate_indices}

    selected: list[int] = []
    remaining = list(candidate_indices)

    while remaining and len(selected) < top_k:
        if not selected or diversity <= 1e-6:
            best = max(remaining, key=lambda idx: norm_rel[idx])
        else:
            sel_vecs = item_embeddings[selected]  # [S, D]
            cand_vecs = item_embeddings[remaining]  # [R, D]
            max_sims = (cand_vecs @ sel_vecs.T).max(axis=1)
            best_pos = -1
            best_mmr = -1e9
            for pos, idx in enumerate(remaining):
                mmr_score = lambda_rel * norm_rel[idx] - diversity * float(max_sims[pos])
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_pos = pos
            best = remaining[best_pos]

        selected.append(best)
        remaining.remove(best)

    return selected


def reciprocal_rank_fusion(
    dense_ranked: list[int],
    bm25_ranked: list[int],
    k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 0.65,
) -> dict[int, float]:
    """Combine dense semantic ranking and BM25 lexical ranking via RRF."""
    scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_ranked, start=1):
        scores[idx] = scores.get(idx, 0.0) + dense_weight / (k + rank)
    for rank, idx in enumerate(bm25_ranked, start=1):
        scores[idx] = scores.get(idx, 0.0) + bm25_weight / (k + rank)
    return scores
