"""True Hybrid Candidate Retrieval: FAISS Cosine + TF-IDF Lexical Search + Hard Dietary Filtering."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import compile_terms_regex, normalize_text
from src.user_profile import load_user_profile


class LexicalIndex:
    """Fast in-memory TF-IDF index over recipe title, keywords, and ingredients."""

    def __init__(self, df: pd.DataFrame):
        titles = df["title"].fillna("").astype(str).map(normalize_text)
        keywords = df["keywords"].fillna("").astype(str).map(normalize_text)
        ingredients = df["ingredients"].fillna("").astype(str).map(normalize_text)

        # Upweight title so exact dish-name matches rank strongly in lexical retrieval
        corpus = (titles + " " + titles + " " + keywords + " " + ingredients).tolist()

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=60000,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query_text: str, top_k: int = 200) -> tuple[np.ndarray, np.ndarray]:
        norm_q = normalize_text(query_text)
        if not norm_q:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

        q_vec = self.vectorizer.transform([norm_q])
        scores = (self.matrix @ q_vec.T).toarray().ravel()
        nonzero = np.where(scores > 0)[0]
        if len(nonzero) == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

        k = min(top_k, len(nonzero))
        top_local = np.argpartition(-scores[nonzero], k - 1)[:k]
        top_idx = nonzero[top_local]
        order = np.argsort(-scores[top_idx])
        top_idx = top_idx[order]
        return top_idx.astype(np.int64), scores[top_idx].astype(np.float32)


_LEXICAL_INDEX_CACHE: dict[int, LexicalIndex] = {}


def get_lexical_index(df: pd.DataFrame) -> LexicalIndex:
    key = id(df)
    if key not in _LEXICAL_INDEX_CACHE:
        _LEXICAL_INDEX_CACHE[key] = LexicalIndex(df)
    return _LEXICAL_INDEX_CACHE[key]


def build_semantic_query(profile: dict, intent: dict, raw_query: str = "") -> str:
    """Build clean semantic query WITHOUT dietary restrictions or negated terms."""
    parts = []
    if raw_query:
        clean_raw = normalize_text(raw_query)
        # Strip negated phrases so semantic embedding doesn't pull excluded foods
        for excl in intent.get("excluded_ingredients", []) + intent.get("excluded_flavors", []):
            clean_raw = clean_raw.replace(f"không {excl}", " ").replace(f"kiêng {excl}", " ")
        parts.append(clean_raw.strip())

    # Add structured signals to enrich short queries without polluting long queries
    goal_vi = {
        "weight_loss": "giảm cân ít calo thanh nhẹ",
        "weight_gain": "tăng cân giàu đạm nhiều năng lượng",
        "healthy": "lành mạnh cân bằng dinh dưỡng",
    }
    effective_goal = intent.get("intent") or profile.get("goal", "healthy")
    if effective_goal in goal_vi and len(parts[0].split()) <= 4 if parts else True:
        parts.append(goal_vi[effective_goal])

    meal_vi = {
        "breakfast": "bữa sáng",
        "lunch": "bữa trưa",
        "dinner": "bữa tối",
        "snack": "ăn vặt",
    }
    if intent.get("meal_type") in meal_vi:
        parts.append(meal_vi[intent["meal_type"]])

    for key in ("ingredients", "cooking_methods", "flavors"):
        parts.extend(intent.get(key, []))

    return " ".join(p for p in parts if p).strip()


def encode_query(query: str, model) -> np.ndarray:
    """Encode and L2-normalize query vector for FAISS IndexFlatIP (cosine similarity)."""
    vec = model.encode(
        [normalize_text(query)],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].astype("float32")
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def search_faiss(query_vector: np.ndarray, index, top_k: int = 200) -> tuple[np.ndarray, np.ndarray]:
    q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
    similarities, indices = index.search(q, top_k)
    return indices[0].astype(np.int64), similarities[0].astype(np.float32)


def filter_excluded_recipes(df: pd.DataFrame, excluded_terms: list[str]) -> pd.DataFrame:
    """Hard-filter any recipe containing dietary restrictions or negated ingredients."""
    cleaned_terms = [normalize_text(t) for t in excluded_terms if normalize_text(t)]
    if not cleaned_terms or df.empty:
        return df

    excl_re = compile_terms_regex(cleaned_terms)
    titles = df["title"].fillna("").astype(str).tolist()
    ings = df["ingredients"].fillna("").astype(str).tolist()
    kws = df["keywords"].fillna("").astype(str).tolist()
    keep_mask = [
        excl_re.search(normalize_text(f"{t} {i} {k}")) is None
        for t, i, k in zip(titles, ings, kws)
    ]

    return df[keep_mask].reset_index(drop=True)


def candidate_search(
    user_id: str,
    intent: dict,
    model,
    index,
    df: pd.DataFrame,
    raw_query: str = "",
    embeddings: np.ndarray | None = None,
    lexical_index: LexicalIndex | None = None,
    profile: dict | None = None,
    top_k_dense: int = 200,
    top_k_lexical: int = 200,
    max_candidates: int = 300,
) -> pd.DataFrame:
    """Hybrid Dense (FAISS Cosine) + Lexical (TF-IDF) retrieval with RRF fusion and hard dietary filter."""
    if profile is None:
        profile = load_user_profile(user_id)

    # 1. Dense semantic search via FAISS IndexFlatIP (L2-normalized cosine similarity)
    sem_query = build_semantic_query(profile, intent, raw_query)
    query_vec = encode_query(sem_query, model)
    dense_indices, dense_sims = search_faiss(query_vec, index, top_k=top_k_dense)

    # 2. Lexical search via TF-IDF on raw query + extracted keywords
    lex_idx_obj = lexical_index if lexical_index is not None else get_lexical_index(df)
    lex_query_parts = [normalize_text(raw_query)] + intent.get("raw_keywords", [])
    lex_query = " ".join(p for p in lex_query_parts if p).strip()
    lex_indices, lex_sims = lex_idx_obj.search(lex_query, top_k=top_k_lexical)

    # 3. Reciprocal Rank Fusion (RRF) combining dense + lexical rankings
    rrf_k = 60.0
    candidate_map: dict[int, dict] = {}

    for rank, (idx, sim) in enumerate(zip(dense_indices, dense_sims), start=1):
        idx = int(idx)
        if idx < 0 or idx >= len(df):
            continue
        candidate_map[idx] = {
            "semantic_sim": float(np.clip(sim, 0.0, 1.0)),
            "lexical_sim": 0.0,
            "rrf_score": 1.0 / (rrf_k + rank),
            "source": "dense",
        }

    max_lex = float(lex_sims[0]) if len(lex_sims) > 0 and lex_sims[0] > 0 else 1.0
    for rank, (idx, lsim) in enumerate(zip(lex_indices, lex_sims), start=1):
        idx = int(idx)
        if idx < 0 or idx >= len(df):
            continue
        norm_lex = float(np.clip(lsim / max_lex, 0.0, 1.0))
        if idx in candidate_map:
            candidate_map[idx]["lexical_sim"] = norm_lex
            candidate_map[idx]["rrf_score"] += 1.0 / (rrf_k + rank)
            candidate_map[idx]["source"] = "hybrid"
        else:
            # Compute true semantic similarity if embeddings matrix is available
            true_sem = 0.0
            if embeddings is not None and 0 <= idx < len(embeddings):
                true_sem = float(np.clip(float(embeddings[idx] @ query_vec), 0.0, 1.0))
            candidate_map[idx] = {
                "semantic_sim": true_sem,
                "lexical_sim": norm_lex,
                "rrf_score": 1.0 / (rrf_k + rank),
                "source": "lexical",
            }

    # Sort merged pool by RRF score and take top max_candidates
    ordered = sorted(candidate_map.items(), key=lambda kv: kv[1]["rrf_score"], reverse=True)[:max_candidates]
    if not ordered:
        return pd.DataFrame()

    sel_indices = [idx for idx, _ in ordered]
    candidates = df.iloc[sel_indices].copy().reset_index(drop=True)
    candidates["recipe_idx"] = sel_indices
    candidates["semantic_sim"] = [meta["semantic_sim"] for _, meta in ordered]
    candidates["lexical_sim"] = [meta["lexical_sim"] for _, meta in ordered]
    candidates["rrf_score"] = [meta["rrf_score"] for _, meta in ordered]
    candidates["retrieval_source"] = [meta["source"] for _, meta in ordered]

    # 4. Hard-filter dietary restrictions + negated ingredients/flavors
    excluded_terms = (
        list(profile.get("dietary_restrictions", []))
        + list(intent.get("excluded_ingredients", []))
        + list(intent.get("excluded_flavors", []))
    )
    candidates = filter_excluded_recipes(candidates, excluded_terms)

    # 5. Deduplicate exact same normalized titles (keep highest RRF / likes)
    if not candidates.empty:
        candidates["_norm_title"] = candidates["title"].astype(str).map(normalize_text)
        candidates = (
            candidates.sort_values(["rrf_score", "likes"], ascending=[False, False])
            .drop_duplicates(subset=["_norm_title"], keep="first")
            .drop(columns=["_norm_title"])
            .reset_index(drop=True)
        )

    return candidates
