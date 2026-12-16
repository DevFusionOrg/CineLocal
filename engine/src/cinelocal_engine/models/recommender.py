"""PyTorch History-Pooled Two-Tower Recommender with ONNX FP32/INT8 export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from cinelocal_engine.data.movielens import PreparedDataset


class HistoryTwoTowerModel(nn.Module):
    """Inductive Two-Tower recommender suitable for 100% on-device personalization.

    - ItemTower maps (item_idx, genre_multi_hot, content_embedding) -> 64-d L2-normalized vector.
    - UserProjector refines the weighted mean of a user's watched item vectors -> 64-d taste vector.
    Because user inference only requires watched item vectors, new/private users need zero retraining
    and zero server-side user IDs.
    """

    def __init__(
        self,
        num_items: int,
        num_genres: int,
        content_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.item_id_emb = nn.Embedding(num_items, embed_dim)
        nn.init.normal_(self.item_id_emb.weight, std=0.05)

        in_dim = embed_dim + num_genres + content_dim
        self.item_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, embed_dim),
        )
        # Residual user history projector (exported to ONNX for on-device user taste updates)
        self.user_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.item_bias = nn.Parameter(torch.zeros(num_items, dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(14.0), dtype=torch.float32))

    def encode_items(
        self,
        item_indices: torch.Tensor,
        genre_features: torch.Tensor,
        content_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        id_vec = self.item_id_emb(item_indices)
        fused = torch.cat([id_vec, genre_features, content_embeddings], dim=-1)
        out = self.item_mlp(fused) + 0.35 * id_vec
        return F.normalize(out, p=2, dim=-1)

    def encode_user_from_pooled(self, pooled_item_vecs: torch.Tensor) -> torch.Tensor:
        projected = self.user_proj(pooled_item_vecs) + pooled_item_vecs
        return F.normalize(projected, p=2, dim=-1)


class UserHistoryOnnxWrapper(nn.Module):
    """Standalone ONNX-exportable module: mean-pooled item embeddings -> normalized user vector."""

    def __init__(self, model: HistoryTwoTowerModel) -> None:
        super().__init__()
        self.user_proj = model.user_proj

    def forward(self, pooled_history: torch.Tensor) -> torch.Tensor:
        projected = self.user_proj(pooled_history) + pooled_history
        return F.normalize(projected, p=2, dim=-1)


@dataclass
class TrainingSummary:
    epochs: int
    final_loss: float
    embed_dim: int
    num_items: int
    num_train_examples: int


def build_genre_matrix(dataset: PreparedDataset) -> np.ndarray:
    """Create [num_items, num_genres] float32 multi-hot genre matrix."""
    genre_to_idx = {g: i for i, g in enumerate(dataset.genre_vocab)}
    mat = np.zeros((len(dataset.movies), len(dataset.genre_vocab)), dtype=np.float32)
    for row_idx, gs in enumerate(dataset.movies["genres_list"]):
        for g in gs:
            mat[row_idx, genre_to_idx[g]] = 1.0
    return mat


def _build_training_samples(
    dataset: PreparedDataset,
    max_history: int = 32,
    max_samples_per_user: int = 80,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Generate (history_item_indices, target_item_idx) pairs from chronological training interactions."""
    histories: list[np.ndarray] = []
    targets: list[int] = []
    for _, grp in dataset.train_interactions.groupby("user_idx", sort=False):
        items = grp["item_idx"].to_numpy(dtype=np.int64)
        if len(items) < 2:
            continue
        positions = np.arange(1, len(items))
        if len(positions) > max_samples_per_user:
            idx = np.linspace(0, len(positions) - 1, max_samples_per_user, dtype=int)
            positions = positions[idx]
        for pos in positions:
            hist = items[max(0, int(pos) - max_history) : int(pos)]
            histories.append(hist)
            targets.append(int(items[int(pos)]))
    return histories, np.asarray(targets, dtype=np.int64)


def train_two_tower_model(
    dataset: PreparedDataset,
    content_embeddings: np.ndarray,
    embed_dim: int = 64,
    epochs: int = 18,
    batch_size: int = 512,
    lr: float = 3e-3,
    num_negatives: int = 256,
    seed: int = 42,
) -> tuple[HistoryTwoTowerModel, np.ndarray, np.ndarray, TrainingSummary]:
    """Train the HistoryTwoTowerModel using sampled-softmax InfoNCE with uniform negatives."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    genre_matrix = build_genre_matrix(dataset)
    num_items = len(dataset.movies)
    content_dim = int(content_embeddings.shape[1])

    model = HistoryTwoTowerModel(
        num_items=num_items,
        num_genres=len(dataset.genre_vocab),
        content_dim=content_dim,
        embed_dim=embed_dim,
    )

    # Initialize item bias smoothly from log training popularity
    train_counts = np.zeros(num_items, dtype=np.float32)
    for idx in dataset.train_interactions["item_idx"].to_numpy(dtype=np.int64):
        train_counts[idx] += 1.0
    with torch.no_grad():
        init_bias = 0.12 * np.log1p(train_counts)
        init_bias -= float(init_bias.mean())
        model.item_bias.copy_(torch.from_numpy(init_bias))

    all_item_idx = torch.arange(num_items, dtype=torch.long)
    all_genres_t = torch.from_numpy(genre_matrix)
    all_content_t = torch.from_numpy(content_embeddings.astype(np.float32))

    histories, targets = _build_training_samples(dataset)
    if len(targets) == 0:
        raise ValueError("Dataset produced zero training samples.")

    # Pad histories with exponential recency weights (most recent watch gets highest weight)
    max_len = max(len(h) for h in histories)
    hist_padded = np.zeros((len(histories), max_len), dtype=np.int64)
    hist_mask = np.zeros((len(histories), max_len), dtype=np.float32)
    for i, h in enumerate(histories):
        hist_padded[i, : len(h)] = h
        ages = np.arange(len(h) - 1, -1, -1, dtype=np.float32)
        weights = np.exp(-0.12 * ages)
        weights /= weights.sum()
        hist_mask[i, : len(h)] = weights

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    num_samples = len(targets)
    final_loss = 0.0

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(num_samples)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, num_samples, batch_size):
            batch_ids = perm[start : start + batch_size]
            if len(batch_ids) < 8:
                continue

            b_hist = torch.from_numpy(hist_padded[batch_ids])
            b_mask = torch.from_numpy(hist_mask[batch_ids]).unsqueeze(-1)
            b_target = torch.from_numpy(targets[batch_ids])

            # Encode all catalog items once per step
            item_vecs = model.encode_items(all_item_idx, all_genres_t, all_content_t)

            # Pool user history vectors and project through UserProjector
            hist_vecs = item_vecs[b_hist]  # [B, L, D]
            pooled = (hist_vecs * b_mask).sum(dim=1)  # [B, D]
            user_vecs = model.encode_user_from_pooled(pooled)

            # Sampled softmax over positive target + uniform catalog negatives
            neg_idx = torch.randint(0, num_items, (min(num_negatives, num_items),), dtype=torch.long)
            cand_idx = torch.cat([b_target, neg_idx], dim=0)  # [B + N_neg]
            cand_vecs = item_vecs[cand_idx]
            cand_bias = model.item_bias[cand_idx]

            scale = model.logit_scale.exp().clamp(max=40.0)
            logits = scale * (user_vecs @ cand_vecs.T) + cand_bias.unsqueeze(0)
            labels = torch.arange(len(batch_ids), dtype=torch.long)

            bias_reg = 0.05 * (model.item_bias ** 2).mean()
            loss = F.cross_entropy(logits, labels) + bias_reg
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        final_loss = epoch_loss / max(1, n_batches)

    model.eval()
    with torch.no_grad():
        final_item_vecs = (
            model.encode_items(all_item_idx, all_genres_t, all_content_t).cpu().numpy()
        )
        final_biases = (
            0.5 * model.item_bias.cpu().numpy() / float(model.logit_scale.exp().clamp(max=40.0).item())
        ).astype(np.float32)

    summary = TrainingSummary(
        epochs=epochs,
        final_loss=round(final_loss, 4),
        embed_dim=embed_dim,
        num_items=num_items,
        num_train_examples=num_samples,
    )
    return model, final_item_vecs.astype(np.float32), final_biases, summary


def quantize_embeddings_int8(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization for ultra-compact on-device storage."""
    abs_max = np.max(np.abs(embeddings), axis=1, keepdims=True)
    scales = np.maximum(abs_max / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(embeddings / scales), -127, 127).astype(np.int8)
    return q, scales.squeeze(1)


def dequantize_embeddings_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Reconstruct float32 embeddings from symmetric per-row int8 quantized storage."""
    return q.astype(np.float32) * scales[:, None]


def export_recommender_onnx(
    model: HistoryTwoTowerModel,
    fp32_path: Path,
    int8_path: Path,
) -> tuple[Path, Path]:
    """Export the UserHistoryOnnxWrapper to FP32 ONNX and dynamic INT8 ONNX."""
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = UserHistoryOnnxWrapper(model).eval()
    dummy_input = torch.randn(1, model.embed_dim, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_input,),
        str(fp32_path),
        input_names=["pooled_history"],
        output_names=["user_embedding"],
        dynamic_axes={
            "pooled_history": {0: "batch_size"},
            "user_embedding": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return fp32_path, int8_path
