"""Multi-Signal Personalized Ranking Engine with Fixed Cosine Scoring & Integrated Feedback/LTR."""

import numpy as np
import pandas as pd

from src.config import (
    compile_terms_regex,
    contains_term,
    detect_recipe_cuisines,
    normalize_cuisine,
    normalize_goal,
    normalize_text,
)
from src.sustainability_ltr import (
    compute_user_preference_boost,
    estimate_recipe_sustainability,
    extract_ltr_features,
    ltr_model,
)
from src.user_profile import load_user_profile


GOAL_POSITIVE_CUES = {
    "weight_loss": [
        "salad", "luộc", "hấp", "gỏi", "nộm", "ức gà", "healthy", "eat clean",
        "giảm cân", "ít calo", "rau", "đậu phụ", "đậu hũ", "yến mạch", "gạo lứt",
        "áp chảo", "canh", "súp", "nấm", "cá hấp", "tôm hấp", "bông cải", "bí đao",
    ],
    "weight_gain": [
        "cơm", "thịt bò", "bò", "thịt heo", "ba chỉ", "sườn", "gà", "chiên", "rán",
        "xào", "nướng", "kho", "phô mai", "bơ", "sữa", "trứng", "mì", "bánh mì",
        "cá hồi", "tôm", "hải sản", "mật ong", "béo", "đậm đà",
    ],
    "healthy": [
        "salad", "rau", "luộc", "hấp", "gỏi", "healthy", "yến mạch", "đậu phụ",
        "đậu hũ", "nấm", "canh", "súp", "gạo lứt", "cá", "ức gà", "tôm", "trái cây",
        "nước ép", "sinh tố", "hạt", "thanh mát", "chay",
    ],
}

GOAL_NEGATIVE_CUES = {
    "weight_loss": [
        "chiên giòn", "chiên xù", "chiên ngập dầu", "gà rán", "trà sữa", "bánh kem",
        "béo ngậy", "phô mai kéo sợi", "ba chỉ chiên", "bơ đường", "mỡ heo", "tóp mỡ",
        "cơm chiên", "xôi chiên", "khoai tây chiên",
    ],
    "weight_gain": [
        "nước ép", "detox", "trà giảm cân", "giảm cân", "ít calo", "ăn kiêng",
    ],
    "healthy": [
        "chiên ngập dầu", "tóp mỡ", "trà sữa trân châu", "si rô", "bánh kem",
    ],
}

MEAL_SLOT_CUES = {
    "breakfast": [
        "cháo", "phở", "bún", "hủ tiếu", "miến", "bánh mì", "bánh cuốn", "xôi",
        "yến mạch", "trứng ốp", "trứng cuộn", "trứng chiên", "sữa hạt", "sữa đậu",
        "sinh tố", "pancake", "sandwich", "bánh bao", "nui", "súp", "khoai lang",
    ],
    "lunch": [
        "cơm", "kho", "xào", "chiên", "nướng", "canh", "luộc", "hấp", "salad",
        "bún", "phở", "mì", "gỏi", "thịt", "cá", "tôm", "gà", "bò",
    ],
    "dinner": [
        "canh", "luộc", "hấp", "salad", "gỏi", "súp", "đậu phụ", "nấm", "cá",
        "rau", "cháo", "miến", "lẩu", "cơm", "xào", "kho",
    ],
    "snack": [
        "chè", "bánh", "trà sữa", "sinh tố", "nước ép", "sữa chua", "kem",
        "bánh tráng", "khoai", "trái cây", "rau câu", "pudding", "snack", "gỏi cuốn",
    ],
}


_GOAL_POS_RE = {g: compile_terms_regex(kws) for g, kws in GOAL_POSITIVE_CUES.items()}
_GOAL_NEG_RE = {g: compile_terms_regex(kws) for g, kws in GOAL_NEGATIVE_CUES.items()}
_MEAL_SLOT_RE = {m: compile_terms_regex(kws) for m, kws in MEAL_SLOT_CUES.items()}


def similarity_score(semantic_sim: float) -> float:
    """Monotonic cosine similarity score in [0, 1] for FAISS IndexFlatIP."""
    return float(np.clip(float(semantic_sim), 0.0, 1.0))


def goal_score(recipe: dict, effective_goal: str) -> float:
    goal = normalize_goal(effective_goal)
    title = normalize_text(recipe.get("title", ""))
    ingredients = normalize_text(recipe.get("ingredients", ""))
    keywords = normalize_text(recipe.get("keywords", ""))
    full_text = f"{title} {ingredients} {keywords}"

    neg_re = _GOAL_NEG_RE.get(goal)
    pos_re = _GOAL_POS_RE.get(goal)
    neg_hits = len(set(neg_re.findall(full_text))) if neg_re else 0
    pos_title_hits = len(set(pos_re.findall(title))) if pos_re else 0
    pos_full_hits = len(set(pos_re.findall(full_text))) if pos_re else 0

    if neg_hits > 0 and pos_title_hits == 0:
        return 0.15
    if pos_title_hits >= 2:
        score = 1.0
    elif pos_title_hits == 1:
        score = 0.88
    elif pos_full_hits >= 2:
        score = 0.78
    elif pos_full_hits == 1:
        score = 0.65
    else:
        score = 0.45

    if neg_hits > 0:
        score = max(0.20, score - 0.30 * neg_hits)

    return round(float(score), 4)


def ingredient_score(recipe: dict, intent: dict) -> float:
    ingredients = intent.get("ingredients", [])
    if not ingredients:
        return 0.5

    recipe_text = normalize_text(
        f"{recipe.get('title', '')} {recipe.get('ingredients', '')} {recipe.get('keywords', '')}"
    )
    matched = sum(1 for ing in ingredients if contains_term(recipe_text, normalize_text(ing)))
    return round(matched / len(ingredients), 4)


def cuisine_score(recipe: dict, profile: dict) -> float:
    preferred = normalize_cuisine(profile.get("preferred_cuisine", ""))
    if not preferred:
        return 0.5

    recipe_cuisines = detect_recipe_cuisines(recipe)
    if preferred in recipe_cuisines:
        return 1.0
    return 0.35


def meal_type_score(recipe: dict, intent: dict) -> float:
    meal_type = intent.get("meal_type", "any")
    if not meal_type or meal_type == "any":
        return 0.5

    title = normalize_text(recipe.get("title", ""))
    regex = _MEAL_SLOT_RE.get(meal_type)
    if regex and regex.search(title):
        return 1.0
    return 0.35


def popularity_score(recipe: dict) -> float:
    try:
        likes = float(recipe.get("likes", 0) or 0)
        bookmarks = float(recipe.get("bookmarks", 0) or 0)
    except Exception:
        likes, bookmarks = 0.0, 0.0

    # Max likes ~145 (log1p ~5.0), so dividing by 5.5 maps smoothly across [0, 1]
    score = 0.65 * np.log1p(max(0.0, likes)) + 0.35 * np.log1p(max(0.0, bookmarks))
    return round(float(min(score / 5.5, 1.0)), 4)


def keyword_score(recipe: dict, intent: dict) -> float:
    raw_keywords = intent.get("raw_keywords", [])
    if not raw_keywords:
        return 0.5

    recipe_text = normalize_text(
        f"{recipe.get('title', '')} {recipe.get('ingredients', '')} {recipe.get('keywords', '')}"
    )
    matched = sum(1 for kw in raw_keywords if contains_term(recipe_text, normalize_text(kw)))
    return round(matched / len(raw_keywords), 4)


def title_keyword_score(recipe: dict, intent: dict) -> float:
    raw_keywords = intent.get("raw_keywords", [])
    if not raw_keywords:
        return 0.0

    title = normalize_text(recipe.get("title", ""))
    matched = sum(1 for kw in raw_keywords if contains_term(title, normalize_text(kw)))
    return round(matched / len(raw_keywords), 4)


def compute_scores(
    recipe: dict,
    profile: dict,
    intent: dict,
    user_id: str | None = None,
    embeddings: np.ndarray | None = None,
    df: pd.DataFrame | None = None,
    use_feedback: bool = True,
) -> dict:
    sim = similarity_score(recipe.get("semantic_sim", 0.0))
    lex = float(np.clip(float(recipe.get("lexical_sim", 0.0)), 0.0, 1.0))

    # Effective goal: if query explicitly stated a goal (e.g. "giảm cân"), honor it;
    # otherwise fall back to the user profile's goal.
    query_method = intent.get("method", "")
    if query_method in ("hybrid_rule_explicit", "sbert_classifier") and intent.get("intent"):
        effective_goal = intent["intent"]
    else:
        effective_goal = profile.get("goal", intent.get("intent", "healthy"))

    goal = goal_score(recipe, effective_goal)
    ingredient = ingredient_score(recipe, intent)
    cuisine = cuisine_score(recipe, profile)
    meal_fit = meal_type_score(recipe, intent)
    popularity = popularity_score(recipe)
    sustainability = estimate_recipe_sustainability(recipe)
    keyword = keyword_score(recipe, intent)
    title_kw = title_keyword_score(recipe, intent)

    # Relevance score combines dense semantic similarity, lexical TF-IDF, and exact keyword hits
    has_keywords = bool(intent.get("raw_keywords"))
    if has_keywords:
        search_score = 0.35 * sim + 0.20 * lex + 0.25 * keyword + 0.20 * title_kw
    else:
        search_score = 0.70 * sim + 0.30 * lex

    # Personalization score blends goal fit, ingredient match, cuisine, meal slot, and sustainability
    personal_score = (
        0.40 * goal
        + 0.25 * ingredient
        + 0.12 * cuisine
        + 0.13 * meal_fit
        + 0.10 * sustainability
    )

    # LTR quality score + personalized feedback boost (direct + embedding generalization)
    ltr_score = ltr_model.predict(extract_ltr_features(recipe))
    feedback_boost = 0.0
    if use_feedback:
        feedback_boost = compute_user_preference_boost(
            recipe_title=str(recipe.get("title", "")),
            user_id=user_id,
            recipe_idx=recipe.get("recipe_idx"),
            embeddings=embeddings,
            df=df,
        )

    if has_keywords:
        base_final = 0.55 * search_score + 0.30 * personal_score + 0.08 * popularity + 0.07 * ltr_score
    else:
        base_final = 0.42 * search_score + 0.40 * personal_score + 0.09 * popularity + 0.09 * ltr_score

    final_score = float(np.clip(base_final + feedback_boost, 0.0, 1.0))

    return {
        "score": round(final_score, 4),
        "search_score": round(float(search_score), 4),
        "personal_score": round(float(personal_score), 4),
        "relevance_score": round(float(search_score), 4),
        "effective_goal": normalize_goal(effective_goal),
        "breakdown": {
            "similarity": round(sim, 4),
            "lexical": round(lex, 4),
            "keyword": round(keyword, 4),
            "title_keyword": round(title_kw, 4),
            "goal": round(goal, 4),
            "ingredient": round(ingredient, 4),
            "cuisine": round(cuisine, 4),
            "meal_type": round(meal_fit, 4),
            "popularity": round(popularity, 4),
            "sustainability": round(sustainability, 4),
            "ltr_score": round(ltr_score, 4),
            "feedback_boost": round(feedback_boost, 4),
        },
    }


def rank_candidates(
    candidates: pd.DataFrame,
    profile: dict,
    intent: dict,
    user_id: str | None = None,
    embeddings: np.ndarray | None = None,
    df: pd.DataFrame | None = None,
    use_feedback: bool = True,
) -> list[dict]:
    if candidates is None or candidates.empty:
        return []

    scored = []
    for record in candidates.to_dict(orient="records"):
        scores = compute_scores(
            recipe=record,
            profile=profile,
            intent=intent,
            user_id=user_id,
            embeddings=embeddings,
            df=df,
            use_feedback=use_feedback,
        )
        scored.append({
            "recipe": record,
            **scores,
        })

    return sorted(scored, key=lambda item: item["score"], reverse=True)


def get_top_k(scored_list: list[dict], k: int = 10) -> pd.DataFrame:
    return pd.DataFrame([item["recipe"] for item in scored_list[:k]])


def ranking_engine(
    user_id: str,
    candidates: pd.DataFrame,
    intent: dict,
    profile: dict | None = None,
    embeddings: np.ndarray | None = None,
    df: pd.DataFrame | None = None,
    top_k: int = 10,
    use_feedback: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    if profile is None:
        profile = load_user_profile(user_id)

    scored = rank_candidates(
        candidates=candidates,
        profile=profile,
        intent=intent,
        user_id=user_id,
        embeddings=embeddings,
        df=df,
        use_feedback=use_feedback,
    )
    top_df = get_top_k(scored, k=top_k)
    return top_df, scored
