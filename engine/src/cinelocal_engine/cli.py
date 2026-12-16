"""CLI entrypoint to build artifacts, run benchmarks, or start the local FastAPI server."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import uvicorn

from cinelocal_engine.benchmarks import run_benchmarks
from cinelocal_engine.config import EMBEDDING_MODEL_NAME, EnginePaths
from cinelocal_engine.data.movielens import build_sqlite_catalog, load_and_prepare_dataset
from cinelocal_engine.models.recommender import (
    dequantize_embeddings_int8,
    export_recommender_onnx,
    quantize_embeddings_int8,
    train_two_tower_model,
)
from cinelocal_engine.search.semantic import encode_catalog_and_export_onnx
from cinelocal_engine.service import CineLocalRuntime


def cmd_build(epochs: int, reuse_text_embeddings: bool = False) -> None:
    paths = EnginePaths()
    paths.ensure_dirs()

    print("[1/5] Downloading & preparing MovieLens dataset...")
    dataset = load_and_prepare_dataset(paths)
    print(
        f"      Loaded {len(dataset.movies)} movies, "
        f"{len(dataset.train_interactions)} train / {len(dataset.test_interactions)} test interactions"
    )

    if reuse_text_embeddings and paths.catalog_db.exists():
        print("[2/5] Reusing existing SQLite + FTS5 catalog...")
    else:
        print("[2/5] Building offline SQLite + FTS5 catalog...")
        build_sqlite_catalog(dataset.movies, paths.catalog_db)

    if reuse_text_embeddings and paths.semantic_embeddings_path.exists():
        print("[3/5] Reusing cached quantized semantic embeddings...")
        sem_npz = np.load(paths.semantic_embeddings_path)
        sem_fp32 = dequantize_embeddings_int8(sem_npz["q"], sem_npz["scales"])
    else:
        print(f"[3/5] Encoding catalog documents with {EMBEDDING_MODEL_NAME} & exporting INT8 ONNX...")
        local_minilm = paths.data_dir / "minilm"
        model_source = (
            str(local_minilm)
            if (local_minilm / "model.safetensors").exists()
            else EMBEDDING_MODEL_NAME
        )
        sem_fp32 = encode_catalog_and_export_onnx(
            documents=dataset.movies["search_document"].tolist(),
            fp32_path=paths.text_encoder_fp32_onnx,
            int8_path=paths.text_encoder_int8_onnx,
            tokenizer_dir=paths.artifacts_dir / "tokenizer",
            model_name=model_source,
        )
        sem_q, sem_scales = quantize_embeddings_int8(sem_fp32)
        np.savez_compressed(paths.semantic_embeddings_path, q=sem_q, scales=sem_scales)

    print(f"[4/5] Training PyTorch HistoryTwoTowerModel ({epochs} epochs)...")
    model, cf_fp32, cf_biases, summary = train_two_tower_model(
        dataset=dataset,
        content_embeddings=sem_fp32,
        epochs=epochs,
    )
    np.save(paths.artifacts_dir / "item_cf_embeddings_fp32.npy", cf_fp32)
    cf_q, cf_scales = quantize_embeddings_int8(cf_fp32)
    np.savez_compressed(paths.item_embeddings_path, q=cf_q, scales=cf_scales, biases=cf_biases)

    print("[5/5] Exporting recommender UserHistoryOnnxWrapper (FP32 + INT8)...")
    export_recommender_onnx(
        model,
        fp32_path=paths.recommender_fp32_onnx,
        int8_path=paths.recommender_int8_onnx,
    )

    metadata = {
        "built_at_utc": datetime.now(UTC).isoformat(),
        "dataset": "ml-latest-small",
        "text_model": EMBEDDING_MODEL_NAME,
        "training_summary": {
            "epochs": summary.epochs,
            "final_loss": summary.final_loss,
            "embed_dim": summary.embed_dim,
            "num_items": summary.num_items,
            "num_train_examples": summary.num_train_examples,
        },
    }
    with paths.metadata_json.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print("Build complete! Artifacts written to:", paths.artifacts_dir)


def cmd_benchmark() -> None:
    results = run_benchmarks()
    print(json.dumps(results, indent=2))


def cmd_demo() -> None:
    rt = CineLocalRuntime()
    try:
        # Toy Story (1), Matrix (2571), Inception (79132)
        print("\n=== Personalized Recommendations (seed: Matrix + Inception) ===")
        for rec in rt.recommend([2571, 79132], top_k=5):
            print(
                f"- {rec['title']} ({rec['year']}) | score={rec['score']} | "
                f"{rec['explanation']['summary']}"
            )

        print("\n=== Privacy-Preserving Group Watch (User A: Sci-Fi, User B: Animation) ===")
        for rec in rt.group_recommend([[2571, 79132], [1, 4886]], top_k=5):
            print(
                f"- {rec['title']} ({rec['year']}) | group_score={rec['group_score']} | "
                f"affinities={rec['member_affinities']}"
            )

        print("\n=== Offline Hybrid Semantic Search: 'mind bending time travel sci fi' ===")
        for hit in rt.search("mind bending time travel sci fi", top_k=5):
            print(
                f"- {hit['title']} ({hit['year']}) | sem={hit['semantic_similarity']} | "
                f"genres={hit['genres']}"
            )
    finally:
        rt.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="cinelocal-engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Download data, train model, export ONNX & SQLite")
    p_build.add_argument("--epochs", type=int, default=18)
    p_build.add_argument(
        "--reuse-text-embeddings",
        action="store_true",
        help="Reuse cached MiniLM semantic embeddings for fast recommender retraining",
    )

    sub.add_parser("benchmark", help="Run offline ranking, latency, and footprint benchmarks")
    sub.add_parser("demo", help="Run sample offline recommend, group-watch, and search demos")

    p_serve = sub.add_parser("serve", help="Start local FastAPI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "build":
        cmd_build(epochs=args.epochs, reuse_text_embeddings=args.reuse_text_embeddings)
    elif args.command == "benchmark":
        cmd_benchmark()
    elif args.command == "demo":
        cmd_demo()
    elif args.command == "serve":
        uvicorn.run("cinelocal_engine.api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
