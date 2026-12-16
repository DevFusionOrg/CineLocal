"""Central configuration and artifact paths for cinelocal_engine."""

from dataclasses import dataclass
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ENGINE_ROOT / "data"
DEFAULT_ARTIFACTS_DIR = ENGINE_ROOT / "artifacts"

MOVIELENS_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class EnginePaths:
    data_dir: Path = DEFAULT_DATA_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR

    @property
    def raw_dataset_dir(self) -> Path:
        return self.data_dir / "ml-latest-small"

    @property
    def catalog_db(self) -> Path:
        return self.artifacts_dir / "catalog.sqlite"

    @property
    def recommender_fp32_onnx(self) -> Path:
        return self.artifacts_dir / "item_recommender_fp32.onnx"

    @property
    def recommender_int8_onnx(self) -> Path:
        return self.artifacts_dir / "item_recommender_int8.onnx"

    @property
    def item_embeddings_path(self) -> Path:
        return self.artifacts_dir / "item_cf_embeddings.npz"

    @property
    def semantic_embeddings_path(self) -> Path:
        return self.artifacts_dir / "item_semantic_embeddings.npz"

    @property
    def text_encoder_fp32_onnx(self) -> Path:
        return self.artifacts_dir / "text_encoder_fp32.onnx"

    @property
    def text_encoder_int8_onnx(self) -> Path:
        return self.artifacts_dir / "text_encoder_int8.onnx"

    @property
    def metadata_json(self) -> Path:
        return self.artifacts_dir / "engine_metadata.json"

    @property
    def benchmark_json(self) -> Path:
        return self.artifacts_dir / "benchmark_results.json"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
