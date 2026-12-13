"""Ingredient-based Sustainability Scoring, Feedback Store, and Regularized Online LTR."""

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEEDBACK_LOG_PATH, compile_terms_regex, normalize_text


# Approximate sustainability scores informed by food-group GHG intensity
# (high GHG -> low sustainability score; low GHG plant foods -> high score)
HIGH_CARBON_INGREDIENTS = [
    "thịt bò", "bò", "bắp bò", "ba chỉ bò", "gầu bò", "sườn bò", "thịt cừu", "thịt dê", "phô mai", "bơ lạt", "kem tươi",
]
MEDIUM_HIGH_CARBON_INGREDIENTS = [
    "thịt heo", "thịt lợn", "ba chỉ", "sườn non", "sườn heo", "thịt băm", "xúc xích", "lạp xưởng", "giò lụa", "chả lụa", "heo", "lợn",
]
MEDIUM_CARBON_INGREDIENTS = [
    "thịt gà", "ức gà", "đùi gà", "cánh gà", "gà", "vịt", "tôm", "cua", "mực", "bạch tuộc",
    "cá hồi", "cá thu", "cá ngừ", "cá", "ốc", "nghêu", "hến", "hải sản", "trứng", "sữa tươi", "sữa đặc",
]
LOW_CARBON_PLANT_INGREDIENTS = [
    "rau", "salad", "xà lách", "cải", "bông cải", "bắp cải", "rau muống", "cà rốt", "cà chua",
    "bí đỏ", "bí đao", "bí xanh", "su hào", "dưa leo", "dưa chuột", "mướp", "bầu", "khổ qua",
    "nấm", "đậu phụ", "đậu hũ", "đậu xanh", "đậu đỏ", "đậu đen", "đậu nành", "đậu que",
    "yến mạch", "gạo lứt", "khoai lang", "khoai tây", "bắp", "ngô", "hạt sen", "hạt chia",
    "hạt điều", "hạnh nhân", "táo", "cam", "chuối", "xoài", "dứa", "bơ", "chay",
]
HIGH_ENERGY_COOKING = ["chiên ngập dầu", "chiên giòn", "chiên xù", "rán", "chiên", "nướng than", "hầm"]
LOW_ENERGY_COOKING = ["salad", "gỏi", "nộm", "trộn", "luộc", "hấp", "nước ép", "sinh tố"]

_HIGH_C_RE = compile_terms_regex(HIGH_CARBON_INGREDIENTS)
_MED_HIGH_C_RE = compile_terms_regex(MEDIUM_HIGH_CARBON_INGREDIENTS)
_MED_C_RE = compile_terms_regex(MEDIUM_CARBON_INGREDIENTS)
_PLANT_C_RE = compile_terms_regex(LOW_CARBON_PLANT_INGREDIENTS)
_HIGH_E_RE = compile_terms_regex(HIGH_ENERGY_COOKING)
_LOW_E_RE = compile_terms_regex(LOW_ENERGY_COOKING)
_VEG_RE = compile_terms_regex(["chay", "vegetarian", "vegan"])

_SUSTAINABILITY_CACHE: dict[str, float] = {}
_TITLE_TO_IDX_CACHE: dict[int, dict[str, int]] = {}


def safe_float(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def estimate_recipe_sustainability(recipe_or_title) -> float:
    """Compute ingredient-grounded sustainability score in [0.15, 0.98].

    Uses precompiled regexes and caches results by (title, ingredients) for fast ranking.
    """
    if isinstance(recipe_or_title, (dict, pd.Series)):
        title = normalize_text(recipe_or_title.get("title", ""))
        ingredients = normalize_text(recipe_or_title.get("ingredients", ""))
        keywords = normalize_text(recipe_or_title.get("keywords", ""))
        text = f"{title} {ingredients} {keywords}".strip()
    else:
        title = normalize_text(recipe_or_title)
        text = title

    if not text:
        return 0.5

    cached = _SUSTAINABILITY_CACHE.get(text)
    if cached is not None:
        return cached

    high_c = len(set(_HIGH_C_RE.findall(text)))
    med_high_c = len(set(_MED_HIGH_C_RE.findall(text)))
    med_c = len(set(_MED_C_RE.findall(text)))
    plant_c = len(set(_PLANT_C_RE.findall(text)))

    weighted_sum = 0.0
    total_weight = 0.0

    if high_c > 0:
        w = min(high_c, 3) * 2.5
        weighted_sum += 0.25 * w
        total_weight += w
    if med_high_c > 0:
        w = min(med_high_c, 3) * 1.8
        weighted_sum += 0.48 * w
        total_weight += w
    if med_c > 0:
        w = min(med_c, 3) * 1.4
        weighted_sum += 0.66 * w
        total_weight += w
    if plant_c > 0:
        w = min(plant_c, 5) * 1.1
        weighted_sum += 0.90 * w
        total_weight += w

    score = (weighted_sum / total_weight) if total_weight > 0 else 0.60

    if _LOW_E_RE.search(title):
        score += 0.05
    elif _HIGH_E_RE.search(title):
        score -= 0.05

    if _VEG_RE.search(title):
        score = max(score, 0.86)

    final_val = round(float(np.clip(score, 0.15, 0.98)), 3)
    if len(_SUSTAINABILITY_CACHE) < 30000:
        _SUSTAINABILITY_CACHE[text] = final_val
    return final_val


def sustainability_tier(score: float) -> str:
    if score >= 0.78:
        return "Thấp (Rất bền vững)"
    if score >= 0.58:
        return "Trung bình"
    return "Cao (Nhiều carbon)"


class FeedbackStore:
    def __init__(self, path: Path = FEEDBACK_LOG_PATH):
        self.path = Path(path)
        self.logs: list[dict] = []
        self.load()

    def load(self) -> None:
        self.logs = []
        if not self.path.exists():
            return

        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    self.logs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    def log(self, user_id: str, recipe_title: str, action: str, recipe_idx: int | None = None) -> dict:
        entry = {
            "user_id": user_id,
            "recipe": recipe_title,
            "action": action,
            "time": datetime.now().isoformat(timespec="seconds"),
        }
        if recipe_idx is not None:
            entry["recipe_idx"] = int(recipe_idx)

        self.logs.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


memory = FeedbackStore()


def action_to_target(action: str) -> float:
    return {
        "like": 1.0,
        "view": 0.45,
        "dislike": 0.0,
    }.get(action, 0.5)


def action_to_signal(action: str) -> float:
    return {
        "like": 1.0,
        "view": 0.2,
        "dislike": -1.0,
    }.get(action, 0.0)


def extract_ltr_features(recipe) -> dict[str, float]:
    likes = safe_float(recipe.get("likes", 0))
    bookmarks = safe_float(recipe.get("bookmarks", 0))
    popularity = safe_float(recipe.get("popularity_score", 0))
    sustainability = estimate_recipe_sustainability(recipe)
    cook_steps = safe_float(recipe.get("cook_steps", 5), 5.0)
    # Simpler recipes (fewer steps) slightly easier to cook
    simplicity = float(np.clip(1.0 - (cook_steps - 2.0) / 15.0, 0.2, 1.0))

    return {
        "popularity": float(min(popularity / 300.0, 1.0)),
        "likes": float(min(np.log1p(likes) / 6.0, 1.0)),
        "bookmarks": float(min(np.log1p(bookmarks) / 6.0, 1.0)),
        "sustainability": float(sustainability),
        "simplicity": simplicity,
    }


class OnlineLTR:
    """L2-regularized online linear LTR model trained without target leakage.

    Predicts recipe preference solely from content/engagement features,
    anchoring weights near a clean prior so online updates stay stable.
    """

    PRIOR_WEIGHTS = {
        "popularity": 0.25,
        "likes": 0.25,
        "bookmarks": 0.15,
        "sustainability": 0.25,
        "simplicity": 0.10,
    }

    def __init__(self, lr: float = 0.05, l2_reg: float = 0.08):
        self.weights = dict(self.PRIOR_WEIGHTS)
        self.lr = lr
        self.l2_reg = l2_reg

    def reset(self) -> None:
        self.weights = dict(self.PRIOR_WEIGHTS)

    def predict(self, features: dict[str, float]) -> float:
        raw = sum(self.weights[k] * features.get(k, 0.0) for k in self.weights)
        return float(np.clip(raw, 0.0, 1.0))

    def train(self, logs: list[dict], df: pd.DataFrame, epochs: int = 8) -> dict[str, float]:
        """Re-fit weights cleanly from prior over all feedback logs."""
        self.reset()
        if not logs or df is None or df.empty:
            return dict(self.weights)

        # Build title -> first row lookup once
        norm_titles = df["title"].astype(str).map(normalize_text)
        title_to_idx = {}
        for idx, t in enumerate(norm_titles):
            if t not in title_to_idx:
                title_to_idx[t] = idx

        samples = []
        for entry in logs:
            idx = entry.get("recipe_idx")
            if idx is None or not (0 <= int(idx) < len(df)):
                idx = title_to_idx.get(normalize_text(entry.get("recipe", "")))
            if idx is None:
                continue
            feats = extract_ltr_features(df.iloc[int(idx)])
            target = action_to_target(entry.get("action", ""))
            samples.append((feats, target))

        if not samples:
            return dict(self.weights)

        for _ in range(epochs):
            for feats, target in samples:
                pred = self.predict(feats)
                error = target - pred
                for k in self.weights:
                    grad = error * feats.get(k, 0.0) - self.l2_reg * (self.weights[k] - self.PRIOR_WEIGHTS[k])
                    self.weights[k] = float(np.clip(self.weights[k] + self.lr * grad, 0.01, 0.80))

        # Renormalize positive weights to sum to 1.0 for clean interpretability
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: round(v / total, 4) for k, v in self.weights.items()}

        return dict(self.weights)


ltr_model = OnlineLTR()


def compute_user_preference_boost(
    recipe_title: str,
    user_id: str | None = None,
    recipe_idx: int | None = None,
    embeddings: np.ndarray | None = None,
    df: pd.DataFrame | None = None,
    feedback_logs: list[dict] | None = None,
) -> float:
    """Compute personalized feedback adjustment in [-0.45, +0.25].

    Combines:
    1. Direct feedback on this exact recipe (capped so repeated clicks don't dominate).
    2. Embedding-based similarity transfer from recipes the user liked/disliked,
       allowing feedback to generalize to unseen similar recipes.
    """
    logs = memory.logs if feedback_logs is None else feedback_logs
    if not logs:
        return 0.0

    target_norm = normalize_text(recipe_title)
    direct_signal = 0.0
    liked_indices = []
    disliked_indices = []

    title_to_idx = None
    if embeddings is not None and df is not None:
        df_key = id(df)
        title_to_idx = _TITLE_TO_IDX_CACHE.get(df_key)
        if title_to_idx is None:
            title_to_idx = {}
            for i, t in enumerate(df["title"].astype(str)):
                nt = normalize_text(t)
                if nt not in title_to_idx:
                    title_to_idx[nt] = i
            _TITLE_TO_IDX_CACHE[df_key] = title_to_idx

    for entry in logs:
        if user_id is not None and entry.get("user_id") != user_id:
            continue
        act = entry.get("action", "")
        sig = action_to_signal(act)
        entry_title_norm = normalize_text(entry.get("recipe", ""))

        if entry_title_norm == target_norm:
            direct_signal += sig

        if embeddings is not None and recipe_idx is not None and title_to_idx is not None:
            e_idx = entry.get("recipe_idx")
            if e_idx is None:
                e_idx = title_to_idx.get(entry_title_norm)
            if e_idx is not None and 0 <= int(e_idx) < len(embeddings) and int(e_idx) != int(recipe_idx):
                if act == "like":
                    liked_indices.append(int(e_idx))
                elif act == "dislike":
                    disliked_indices.append(int(e_idx))

    # Bounded direct feedback
    boost = 0.0
    if direct_signal > 0:
        boost += min(0.18, 0.12 * np.tanh(direct_signal))
    elif direct_signal < 0:
        boost += max(-0.40, 0.35 * np.tanh(direct_signal))

    # Content-based generalization via Rocchio centroid contrast in embedding space
    if embeddings is not None and recipe_idx is not None and 0 <= int(recipe_idx) < len(embeddings):
        vec = embeddings[int(recipe_idx)]
        liked_unique = list(set(liked_indices))
        disliked_unique = list(set(disliked_indices))

        if liked_unique and disliked_unique:
            like_centroid = np.mean(embeddings[liked_unique], axis=0)
            like_centroid = like_centroid / (np.linalg.norm(like_centroid) or 1.0)
            dislike_centroid = np.mean(embeddings[disliked_unique], axis=0)
            dislike_centroid = dislike_centroid / (np.linalg.norm(dislike_centroid) or 1.0)
            margin = float(vec @ like_centroid) - float(vec @ dislike_centroid)
            boost += 0.18 * float(np.tanh(4.0 * margin))
        elif liked_unique:
            like_centroid = np.mean(embeddings[liked_unique], axis=0)
            like_centroid = like_centroid / (np.linalg.norm(like_centroid) or 1.0)
            like_sim = float(vec @ like_centroid)
            boost += 0.16 * max(0.0, like_sim - 0.50)
        elif disliked_unique:
            dislike_centroid = np.mean(embeddings[disliked_unique], axis=0)
            dislike_centroid = dislike_centroid / (np.linalg.norm(dislike_centroid) or 1.0)
            dislike_sim = float(vec @ dislike_centroid)
            boost -= 0.18 * max(0.0, dislike_sim - 0.52)

    return round(float(np.clip(boost, -0.45, 0.25)), 4)


def update_model(df: pd.DataFrame | None = None) -> dict[str, float]:
    if df is None or len(memory.logs) == 0:
        return dict(ltr_model.weights)
    return ltr_model.train(memory.logs, df)


def analyze_meal_plan(meal_plan: list[dict], df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Analyze sustainability & carbon tier of every meal in a weekly plan."""
    title_to_row = {}
    if df is not None and not df.empty:
        for _, row in df.iterrows():
            nt = normalize_text(row.get("title", ""))
            if nt not in title_to_row:
                title_to_row[nt] = row

    results = []
    for day in meal_plan:
        for meal, food in day["meals"].items():
            recipe_obj = title_to_row.get(normalize_text(food), food)
            score = estimate_recipe_sustainability(recipe_obj)
            results.append({
                "day": day["day"],
                "meal": meal,
                "food": food,
                "sustainability_score": round(score, 2),
                "carbon_tier": sustainability_tier(score),
            })

    return pd.DataFrame(results)
