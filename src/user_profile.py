"""User profile management with VN BMI classification and BMR/TDEE estimation."""

from datetime import datetime
import json
from pathlib import Path

from src.config import USER_PROFILES_DIR, normalize_cuisine, normalize_goal


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    height_m = height_cm / 100.0
    return round(weight_kg / (height_m ** 2), 2)


def classify_bmi_vn(bmi: float) -> str:
    """Asian/Vietnamese WHO BMI classification."""
    if bmi < 18.5:
        return "Gầy"
    if bmi <= 22.9:
        return "Bình thường"
    if bmi <= 24.9:
        return "Thừa cân"
    if bmi <= 29.9:
        return "Béo phì độ I"
    return "Béo phì độ II"


def ideal_weight(height_cm: float) -> dict:
    return {
        "ideal_weight": round((height_cm - 100) * 0.9, 1),
        "min_weight": round((height_cm - 100) * 0.8, 1),
        "max_weight": round((height_cm - 100) * 1.0, 1),
    }


def estimate_daily_calories(
    weight_kg: float,
    height_cm: float,
    age: int,
    gender: str,
    goal: str,
    activity_factor: float = 1.375,
) -> dict:
    """Estimate BMR (Mifflin-St Jeor), TDEE, and goal-adjusted daily target kcal."""
    g = str(gender or "").strip().lower()
    if g in ("nam", "male", "m"):
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    elif g in ("nữ", "nu", "female", "f"):
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
    else:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 78

    tdee = bmr * activity_factor
    canonical_goal = normalize_goal(goal)
    if canonical_goal == "weight_loss":
        target = max(1200.0, tdee - 400.0)
    elif canonical_goal == "weight_gain":
        target = tdee + 350.0
    else:
        target = tdee

    return {
        "bmr": int(round(bmr)),
        "tdee": int(round(tdee)),
        "target_calories": int(round(target)),
    }


def create_user_profile(
    user_id: str,
    age: int,
    gender: str,
    weight: float,
    height: float,
    goal: str,
    preferred_cuisine: str,
    dietary_restrictions: list[str],
) -> dict:
    bmi = calculate_bmi(weight, height)
    canonical_goal = normalize_goal(goal)
    canonical_cuisine = normalize_cuisine(preferred_cuisine) or "việt nam"
    cleaned_diet = [str(item).strip().lower() for item in dietary_restrictions if str(item).strip()]
    calories = estimate_daily_calories(weight, height, age, gender, canonical_goal)

    return {
        "user_id": user_id,
        "age": int(age),
        "gender": gender,
        "weight": float(weight),
        "height": float(height),
        "goal": canonical_goal,
        "preferred_cuisine": canonical_cuisine,
        "dietary_restrictions": cleaned_diet,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "features": {
            "bmi": bmi,
            "bmi_label": classify_bmi_vn(bmi),
            "ideal_weight": ideal_weight(height),
            **calories,
        },
    }


def save_user_profile(profile: dict, profile_dir: Path = USER_PROFILES_DIR) -> Path:
    profile_dir = Path(profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    path = profile_dir / f"{profile['user_id']}.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=4)
    return path


def load_user_profile(user_id: str, profile_dir: Path = USER_PROFILES_DIR) -> dict:
    path = Path(profile_dir) / f"{user_id}.json"
    with open(path, "r", encoding="utf-8") as f:
        profile = json.load(f)

    # Normalize legacy profiles transparently
    profile["goal"] = normalize_goal(profile.get("goal", "healthy"))
    profile["preferred_cuisine"] = normalize_cuisine(profile.get("preferred_cuisine", "việt nam")) or "việt nam"
    profile["dietary_restrictions"] = [
        str(x).strip().lower()
        for x in profile.get("dietary_restrictions", [])
        if str(x).strip()
    ]
    features = profile.setdefault("features", {})
    if "target_calories" not in features:
        features.update(
            estimate_daily_calories(
                profile.get("weight", 60.0),
                profile.get("height", 165.0),
                profile.get("age", 25),
                profile.get("gender", "Khác"),
                profile["goal"],
            )
        )
    return profile


def list_user_profiles(profile_dir: Path = USER_PROFILES_DIR) -> list[str]:
    profile_dir = Path(profile_dir)
    if not profile_dir.exists():
        return []
    return sorted(p.stem for p in profile_dir.glob("*.json"))
