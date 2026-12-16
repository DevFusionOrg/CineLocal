"""Download, parse, split, and index MovieLens into an offline SQLite FTS5 catalog."""

from __future__ import annotations

import re
import sqlite3
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from cinelocal_engine.config import MOVIELENS_SMALL_URL, EnginePaths

_YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


@dataclass
class PreparedDataset:
    movies: pd.DataFrame
    train_interactions: pd.DataFrame
    test_interactions: pd.DataFrame
    genre_vocab: list[str]
    movie_id_to_idx: dict[int, int]
    idx_to_movie_id: list[int]


def download_movielens_small(data_dir: Path, url: str = MOVIELENS_SMALL_URL) -> Path:
    """Download and extract ml-latest-small if not already cached locally."""
    data_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = data_dir / "ml-latest-small"
    expected_files = ("movies.csv", "ratings.csv", "tags.csv", "links.csv")
    if extracted_dir.exists() and all((extracted_dir / f).exists() for f in expected_files):
        return extracted_dir

    zip_path = data_dir / "ml-latest-small.zip"
    if not zip_path.exists():
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
            response.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in response.iter_bytes():
                    f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    return extracted_dir


def _extract_year_and_clean_title(raw_title: str) -> tuple[str, int | None]:
    match = _YEAR_PATTERN.search(raw_title)
    if not match:
        return raw_title.strip(), None
    year = int(match.group(1))
    clean = _YEAR_PATTERN.sub("", raw_title).strip()
    return clean, year


def load_and_prepare_dataset(
    paths: EnginePaths,
    min_positive_rating: float = 3.5,
    test_ratio: float = 0.2,
    min_user_positives: int = 5,
) -> PreparedDataset:
    """Load MovieLens CSVs, enrich metadata, and build chronological per-user train/test splits."""
    raw_dir = download_movielens_small(paths.data_dir)

    movies_df = pd.read_csv(raw_dir / "movies.csv")
    ratings_df = pd.read_csv(raw_dir / "ratings.csv")
    tags_df = pd.read_csv(raw_dir / "tags.csv")
    links_df = pd.read_csv(raw_dir / "links.csv")

    # Clean titles & extract release year
    parsed = movies_df["title"].astype(str).map(_extract_year_and_clean_title)
    movies_df["clean_title"] = [p[0] for p in parsed]
    movies_df["year"] = [p[1] for p in parsed]
    movies_df["genres_list"] = (
        movies_df["genres"]
        .fillna("")
        .astype(str)
        .apply(lambda g: [] if g == "(no genres listed)" else [x for x in g.split("|") if x])
    )
    movies_df["genres_text"] = movies_df["genres_list"].apply(lambda gs: ", ".join(gs))

    # Aggregate unique community tags per movie (top 12 by frequency)
    tags_df["tag_norm"] = tags_df["tag"].fillna("").astype(str).str.strip().str.lower()
    tags_df = tags_df[tags_df["tag_norm"] != ""]
    tag_counts = (
        tags_df.groupby(["movieId", "tag_norm"], as_index=False)
        .size()
        .sort_values(["movieId", "size"], ascending=[True, False])
    )
    top_tags = (
        tag_counts.groupby("movieId")["tag_norm"]
        .apply(lambda s: ", ".join(s.head(12)))
        .reset_index()
        .rename(columns={"tag_norm": "tags_text"})
    )

    # Rating aggregates (for popularity baseline & Bayesian display score)
    rating_stats = (
        ratings_df.groupby("movieId", as_index=False)
        .agg(rating_count=("rating", "count"), avg_rating=("rating", "mean"))
    )

    # Merge TMDB/IMDb links for compatibility with existing Android app
    links_df["tmdbId"] = pd.to_numeric(links_df["tmdbId"], errors="coerce").astype("Int64")
    links_df["imdbId"] = pd.to_numeric(links_df["imdbId"], errors="coerce").astype("Int64")

    movies_df = (
        movies_df.merge(top_tags, on="movieId", how="left")
        .merge(rating_stats, on="movieId", how="left")
        .merge(links_df[["movieId", "imdbId", "tmdbId"]], on="movieId", how="left")
    )
    movies_df["tags_text"] = movies_df["tags_text"].fillna("")
    movies_df["rating_count"] = movies_df["rating_count"].fillna(0).astype(int)
    movies_df["avg_rating"] = movies_df["avg_rating"].fillna(0.0).astype(float)

    # Rich text representation for semantic & FTS5 search
    movies_df["search_document"] = movies_df.apply(
        lambda row: (
            f"{row['clean_title']}"
            + (f" ({int(row['year'])})" if pd.notna(row["year"]) else "")
            + (f" | Genres: {row['genres_text']}" if row["genres_text"] else "")
            + (f" | Themes: {row['tags_text']}" if row["tags_text"] else "")
        ),
        axis=1,
    )

    movies_df = movies_df.sort_values("movieId").reset_index(drop=True)
    idx_to_movie_id = movies_df["movieId"].astype(int).tolist()
    movie_id_to_idx = {mid: i for i, mid in enumerate(idx_to_movie_id)}
    movies_df["item_idx"] = np.arange(len(movies_df), dtype=np.int64)

    genre_vocab = sorted({g for gs in movies_df["genres_list"] for g in gs})

    # Implicit positive interactions sorted chronologically per user (no leakage)
    positives = ratings_df[ratings_df["rating"] >= min_positive_rating].copy()
    positives = positives[positives["movieId"].isin(movie_id_to_idx)]
    positives["item_idx"] = positives["movieId"].map(movie_id_to_idx)
    positives = positives.sort_values(["userId", "timestamp"]).reset_index(drop=True)

    user_counts = positives.groupby("userId")["item_idx"].transform("count")
    positives = positives[user_counts >= min_user_positives].copy()

    # Chronological per-user split: last `test_ratio` fraction held out per user
    train_parts = []
    test_parts = []
    for _, grp in positives.groupby("userId", sort=False):
        n_test = max(1, round(len(grp) * test_ratio))
        n_train = len(grp) - n_test
        if n_train < 2:
            continue
        train_parts.append(grp.iloc[:n_train])
        test_parts.append(grp.iloc[n_train:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    # Re-index user IDs contiguously over training users
    unique_users = sorted(train_df["userId"].unique().tolist())
    user_map = {uid: i for i, uid in enumerate(unique_users)}
    train_df["user_idx"] = train_df["userId"].map(user_map)
    test_df = test_df[test_df["userId"].isin(user_map)].copy()
    test_df["user_idx"] = test_df["userId"].map(user_map)

    return PreparedDataset(
        movies=movies_df,
        train_interactions=train_df,
        test_interactions=test_df,
        genre_vocab=genre_vocab,
        movie_id_to_idx=movie_id_to_idx,
        idx_to_movie_id=idx_to_movie_id,
    )


def build_sqlite_catalog(movies_df: pd.DataFrame, db_path: Path) -> Path:
    """Create an offline SQLite + FTS5 movie catalog database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE movies (
                item_idx INTEGER PRIMARY KEY,
                movie_id INTEGER UNIQUE NOT NULL,
                tmdb_id INTEGER,
                imdb_id INTEGER,
                title TEXT NOT NULL,
                clean_title TEXT NOT NULL,
                year INTEGER,
                genres TEXT NOT NULL,
                tags TEXT NOT NULL,
                avg_rating REAL NOT NULL,
                rating_count INTEGER NOT NULL,
                search_document TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE movies_fts USING fts5(
                clean_title,
                genres,
                tags,
                content='movies',
                content_rowid='item_idx',
                tokenize='porter unicode61'
            );
            """
        )

        rows = [
            (
                int(r.item_idx),
                int(r.movieId),
                int(r.tmdbId) if pd.notna(r.tmdbId) else None,
                int(r.imdbId) if pd.notna(r.imdbId) else None,
                str(r.title),
                str(r.clean_title),
                int(r.year) if pd.notna(r.year) else None,
                str(r.genres_text),
                str(r.tags_text),
                float(r.avg_rating),
                int(r.rating_count),
                str(r.search_document),
            )
            for r in movies_df.itertuples(index=False)
        ]

        conn.executemany(
            """
            INSERT INTO movies (
                item_idx, movie_id, tmdb_id, imdb_id, title, clean_title,
                year, genres, tags, avg_rating, rating_count, search_document
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        conn.execute("INSERT INTO movies_fts(movies_fts) VALUES('rebuild');")
        conn.execute("CREATE INDEX idx_movies_tmdb ON movies(tmdb_id);")
        conn.execute("CREATE INDEX idx_movies_pop ON movies(rating_count DESC, avg_rating DESC);")
        conn.commit()
    finally:
        conn.close()

    return db_path
