# CineLocal — Privacy-First On-Device Media Recommendation & Semantic Discovery Engine

**CineLocal** is an open-source, offline-first media recommendation and natural-language discovery system built around **zero cloud profiling**. All personalization, semantic search, diversity re-ranking, and multi-user group matching execute locally using quantized **`INT8` ONNX** models and an embedded **SQLite FTS5** catalog.

CineLocal is organized in two parts:
1. **`engine/` (`cinelocal-engine`):** Offline PyTorch Two-Tower training pipeline, `all-MiniLM-L6-v2` semantic catalog indexer, `INT8` ONNX Runtime inference core, reproducible evaluation benchmarks, and a local `FastAPI` bridge.
2. **`app/` (Android Showcase Client):** Jetpack Compose Kotlin client (evolved from our initial v0.1 prototype) that serves as the mobile reference UI.

---

## Architecture

```text
+-----------------------------------------------------------------------+
|  engine/  (Training, Quantization & Offline Packaging - Python)       |
|  - MovieLens + TMDB/IMDb Links -> SQLite + FTS5 (BM25)                |
|  - all-MiniLM-L6-v2 -> INT8 ONNX Text Encoder + INT8 Item Embeddings  |
|  - PyTorch HistoryTwoTowerModel -> INT8 ONNX UserHistoryProjector     |
+-----------------------------------+-----------------------------------+
                                    |  ~28.19 MB total offline bundle
          +-------------------------+-------------------------+
          v                                                   v
+-----------------------------------+       +---------------------------+
|  Local Runtime & FastAPI Bridge   |       |  app/ (Android Showcase)  |
|  - Zero PyTorch/Transformers at   |       |  - Kotlin + Compose UI    |
|    inference (ONNX Runtime +      |       |  - Target: on-device ORT  |
|    tokenizers + SQLite FTS5)      |       |    + SQLCipher + LAN P2P  |
|  - /recommend, /group-recommend,  |       +---------------------------+
|    /search (RRF + MMR diversity)  |
+-----------------------------------+
```

### Key Technical Capabilities
* **Inductive On-Device Personalization:** `HistoryTwoTowerModel` computes user taste vectors directly from local watch history (`UserHistoryOnnxWrapper`, **22 KB** INT8 ONNX)—requiring **zero server-side user IDs** and **zero retraining** when a user logs a new movie.
* **Offline Natural-Language Hybrid Search:** Combines `INT8` quantized `all-MiniLM-L6-v2` semantic embeddings with **SQLite FTS5 BM25** via **Reciprocal Rank Fusion (RRF)** and **Maximal Marginal Relevance (MMR)** diversity re-ranking.
* **Privacy-Preserving Group Watch:** Blends ephemeral local member taste vectors using fairness-aware scoring (`0.65 * mean + 0.35 * min` affinity) to pick a movie for 2–8 friends without uploading anyone's watch history.
* **Explainable Recommendations:** Surfaces anchor titles, shared genres, and shared community themes for each pick.

---

## Verified Offline Benchmarks (`ml-latest-small`, 9,742 movies, 300 eval users)

Evaluated on strict chronological per-user train/test splits (`rating >= 3.5`, last 20% held out per user):

| Model | HR@10 | Recall@10 | NDCG@10 | HR@20 | Recall@20 | NDCG@20 | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Popularity` | 0.3033 | 0.0408 | 0.0681 | 0.4333 | 0.0741 | 0.0739 | 0.06 ms |
| `GenreHeuristic_v0_1` *(original app logic)* | 0.1667 | 0.0149 | 0.0270 | 0.2400 | 0.0256 | 0.0283 | 4.69 ms |
| `TwoTower_FP32_ONNX` | 0.3000 | 0.0532 | 0.0554 | 0.4900 | 0.1015 | 0.0723 | 0.51 ms |
| **`TwoTower_INT8_ONNX` (CineLocal)** | **0.2967** | **0.0545** | **0.0556** | **0.4900** | **0.1000** | **0.0720** | **0.52 ms** |

* **3.9x Recall Improvement:** `TwoTower_INT8_ONNX` achieves **3.91x higher `Recall@20`** (`0.1000` vs `0.0256`) and **2.54x higher `NDCG@20`** (`0.0720` vs `0.0283`) than the v0.1 genre-frequency heuristic while beating the Popularity baseline on `Recall@10` (`+33.6%`), `HR@20` (`+13.1%`), and `Recall@20` (`+35.0%`).
* **Offline Hybrid Search Latency:** **15.81 ms (p50) / 17.55 ms (p95)** end-to-end across 9,742 movies (ONNX MiniLM query encoding + SQLite FTS5 BM25 + RRF + MMR).
* **Zero PyTorch Runtime Overhead:** Serving (`CineLocalRuntime` & `FastAPI`) depends only on `onnxruntime`, `tokenizers`, `numpy`, and `sqlite3`.

### On-Device Artifact Footprint

| Artifact | FP32 Size | INT8 / Quantized Size |
| :--- | :---: | :---: |
| User History Recommender (`recommender_*.onnx`) | 0.065 MB | **0.022 MB** |
| MiniLM Query Encoder (`text_encoder_*.onnx`) | 86.225 MB | **21.856 MB** |
| Collaborative Item Embeddings (`item_cf_embeddings_*`) | 2.379 MB | **0.636 MB** |
| Semantic Item Embeddings (`item_semantic_embeddings_int8.npz`) | — | **3.347 MB** |
| Offline Catalog + FTS5 Index (`catalog.sqlite`) | — | **2.324 MB** |
| **Total Offline Bundle** | — | **28.185 MB** |

*(Full JSON output saved at `engine/artifacts/benchmark_results.json`.)*

---

## Quickstart (`engine/`)

Requires Python `3.11+` and [`uv`](https://docs.astral.sh/uv/):

```bash
cd engine
uv sync

# 1. Run linter & unit/API tests (synthetic fixtures, no network required)
uv run ruff check src tests
uv run pytest -v

# 2. Download MovieLens, build SQLite FTS5 catalog, train Two-Tower & export INT8 ONNX
uv run cinelocal-engine build --epochs 18

# 3. Reproduce benchmarks & run offline demo
uv run cinelocal-engine benchmark
uv run cinelocal-engine demo

# 4. Start local FastAPI engine
uv run cinelocal-engine serve --host 127.0.0.1 --port 8000
```

Or run via Docker:

```bash
cd engine
docker build -t cinelocal-engine .
docker run -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts cinelocal-engine
```

---

## Roadmap (22-Week Open-Source Plan)
1. **On-Device Android ONNX Runtime & Encrypted Vault:** Replace Firebase/Firestore in `app/` with `onnxruntime-android` + `SQLCipher` local storage + **Letterboxd / Trakt / IMDb** one-click importers.
2. **Open Cultural & Public-Domain Catalogs:** Scale beyond `ml-latest-small` to Wikidata + Internet Archive public-domain cinema with an anti-filter-bubble exploration dial.
3. **Privacy-Preserving LAN/QR Group Watch:** Ephemeral local taste-vector exchange over NSD/WebSockets/QR between 2–8 Android devices.
4. **Cross-Platform SDK:** Package `cinelocal-core` as a standalone Python/Kotlin module usable by self-hosted media apps (e.g., Jellyfin/Kodi clients).

---

## License
MIT License — see [LICENSE](LICENSE) for details.
