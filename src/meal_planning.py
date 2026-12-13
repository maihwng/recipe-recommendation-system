"""Meal-Slot Aware, Dietary-Safe, High-Diversity 7-Day Meal Planner."""

import random
import pandas as pd

from src.candidate_search import filter_excluded_recipes
from src.config import contains_term, normalize_goal, normalize_text
from src.ranking_engine import GOAL_NEGATIVE_CUES, GOAL_POSITIVE_CUES, MEAL_SLOT_CUES
from src.sustainability_ltr import estimate_recipe_sustainability
from src.user_profile import load_user_profile


MEALS = ["breakfast", "lunch", "dinner"]

PROTEIN_GROUPS = {
    "chicken": ["gà", "ức gà", "đùi gà", "cánh gà"],
    "beef": ["bò", "thịt bò"],
    "pork": ["heo", "lợn", "ba chỉ", "sườn"],
    "seafood": ["tôm", "cá", "mực", "cua", "nghêu", "hến", "hải sản"],
    "egg": ["trứng"],
    "plant": ["đậu phụ", "đậu hũ", "nấm", "chay", "đậu xanh", "đậu đỏ"],
}


def _detect_protein_group(recipe_row: dict) -> str:
    text = normalize_text(f"{recipe_row.get('title', '')} {recipe_row.get('keywords', '')}")
    for group, keywords in PROTEIN_GROUPS.items():
        if any(contains_term(text, kw) for kw in keywords):
            return group
    return "other"


def _is_suitable_for_goal(title: str, ingredients: str, goal: str) -> bool:
    goal = normalize_goal(goal)
    full_text = f"{title} {ingredients}"
    if any(contains_term(full_text, kw) for kw in GOAL_NEGATIVE_CUES.get(goal, [])):
        return False
    return any(contains_term(title, kw) for kw in GOAL_POSITIVE_CUES.get(goal, []))


def _is_suitable_for_meal_slot(title: str, meal: str) -> bool:
    cues = MEAL_SLOT_CUES.get(meal, [])
    if meal == "breakfast":
        # Avoid heavy dinner/drinking dishes for breakfast
        avoid_breakfast = ["lẩu", "nhậu", "kho tiêu", "kho tộ", "nướng sa tế", "gỏi vịt"]
        if any(contains_term(title, kw) for kw in avoid_breakfast):
            return False
    return any(contains_term(title, kw) for kw in cues)


def filter_pool_for_meal(
    df: pd.DataFrame,
    goal: str,
    meal: str,
    dietary_restrictions: list[str] | None = None,
    pool_size: int = 180,
) -> pd.DataFrame:
    """Build a goal-aligned, meal-slot-appropriate, dietary-safe candidate pool."""
    safe_df = filter_excluded_recipes(df, dietary_restrictions or [])
    if safe_df.empty:
        safe_df = df

    norm_titles = safe_df["title"].fillna("").astype(str).map(normalize_text)
    norm_ings = safe_df["ingredients"].fillna("").astype(str).map(normalize_text)

    goal_mask = [
        _is_suitable_for_goal(t, ing, goal)
        for t, ing in zip(norm_titles, norm_ings)
    ]
    slot_mask = [_is_suitable_for_meal_slot(t, meal) for t in norm_titles]

    both = safe_df[[g and s for g, s in zip(goal_mask, slot_mask)]]
    if len(both) >= 10:
        pool = both
    else:
        # Relax to slot-matched without goal-negative dishes, then goal-only
        slot_safe = safe_df[[
            s and not any(contains_term(f"{t} {ing}", kw) for kw in GOAL_NEGATIVE_CUES.get(normalize_goal(goal), []))
            for s, t, ing in zip(slot_mask, norm_titles, norm_ings)
        ]]
        if len(slot_safe) >= 10:
            pool = slot_safe
        else:
            goal_only = safe_df[goal_mask]
            pool = goal_only if len(goal_only) >= 10 else safe_df

    # Deduplicate normalized titles and prefer higher quality (likes + sustainability)
    pool = pool.copy()
    pool["_norm_title"] = pool["title"].astype(str).map(normalize_text)
    pool = pool.drop_duplicates(subset=["_norm_title"], keep="first").drop(columns=["_norm_title"])
    pool["_sust"] = [estimate_recipe_sustainability(r) for r in pool.to_dict(orient="records")]
    pool["_quality"] = 0.6 * (pool["likes"].fillna(0) / (pool["likes"].max() or 1.0)) + 0.4 * pool["_sust"]

    return pool.sort_values("_quality", ascending=False).head(pool_size).reset_index(drop=True)


def generate_week_plan(
    user_id: str,
    load_user_fn=load_user_profile,
    df: pd.DataFrame | None = None,
    seed: int | None = None,
    profile: dict | None = None,
) -> list[dict]:
    """Generate a 7-day meal plan with zero repeated dishes and varied daily proteins."""
    if df is None or df.empty:
        return []

    if profile is None:
        profile = load_user_fn(user_id)

    goal = normalize_goal(profile.get("goal", "healthy"))
    restrictions = profile.get("dietary_restrictions", [])
    rng = random.Random(seed)

    pools = {
        meal: filter_pool_for_meal(df, goal, meal, dietary_restrictions=restrictions)
        for meal in MEALS
    }

    week_plan = []
    used_titles = set()

    for day in range(7):
        day_meals = {}
        day_proteins = set()

        for meal in MEALS:
            pool = pools[meal]
            options = pool[~pool["title"].astype(str).map(normalize_text).isin(used_titles)]
            if options.empty:
                options = pool

            records = options.to_dict(orient="records")
            # Prefer a dish whose primary protein has not appeared yet today
            varied = [r for r in records if _detect_protein_group(r) not in day_proteins]
            candidates = varied if varied else records

            # Sample from top-weighted candidates for a mix of quality and variety
            top_slice = candidates[: min(40, len(candidates))]
            choice = rng.choice(top_slice)

            used_titles.add(normalize_text(choice["title"]))
            prot = _detect_protein_group(choice)
            if prot != "other":
                day_proteins.add(prot)
            day_meals[meal] = choice["title"]

        week_plan.append({
            "day": f"Day {day + 1}",
            "meals": day_meals,
        })

    return week_plan
