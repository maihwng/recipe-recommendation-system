"""Centralized configuration, file paths, and Vietnamese text utilities."""

from pathlib import Path
import re
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
USER_PROFILES_DIR = DATA_DIR / "user_profiles"
FEEDBACK_DIR = DATA_DIR / "feedback"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
EVALUATION_RESULTS_DIR = EVALUATION_DIR / "results"

CLEAN_DATASET_PATH = PROCESSED_DATA_DIR / "clean_recipe_dataset.csv"
FAISS_INDEX_PATH = ARTIFACTS_DIR / "recipe.index"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "recipe_embeddings.npy"
FEEDBACK_LOG_PATH = FEEDBACK_DIR / "feedback_logs.jsonl"

SBERT_MODEL_NAME = "keepitreal/vietnamese-sbert"

GOAL_ALIAS_MAP = {
    "weight_loss": "weight_loss",
    "giảm cân": "weight_loss",
    "giam can": "weight_loss",
    "ăn kiêng": "weight_loss",
    "diet": "weight_loss",
    "weight_gain": "weight_gain",
    "tăng cân": "weight_gain",
    "tang can": "weight_gain",
    "tăng cơ": "weight_gain",
    "bulk": "weight_gain",
    "healthy": "healthy",
    "bình thường": "healthy",
    "binh thuong": "healthy",
    "duy trì": "healthy",
    "lành mạnh": "healthy",
    "cân bằng": "healthy",
    "normal": "healthy",
}

GOAL_DISPLAY_LABELS = {
    "healthy": "Healthy / Cân bằng",
    "weight_loss": "Giảm cân (Weight Loss)",
    "weight_gain": "Tăng cân / Tăng cơ (Weight Gain)",
}

CUISINE_ALIAS_MAP = {
    "vietnamese": "việt nam",
    "việt nam": "việt nam",
    "viet nam": "việt nam",
    "việt": "việt nam",
    "viet": "việt nam",
    "japanese": "nhật bản",
    "nhật bản": "nhật bản",
    "nhật": "nhật bản",
    "korean": "hàn quốc",
    "hàn quốc": "hàn quốc",
    "hàn": "hàn quốc",
    "chinese": "trung hoa",
    "trung hoa": "trung hoa",
    "trung quốc": "trung hoa",
    "hoa": "trung hoa",
    "thai": "thái lan",
    "thái lan": "thái lan",
    "thái": "thái lan",
    "western": "âu mỹ",
    "âu mỹ": "âu mỹ",
    "âu": "âu mỹ",
    "chay": "chay",
    "vegetarian": "chay",
    "vegan": "chay",
}

CUISINE_DETECTION_KEYWORDS = {
    "nhật bản": ["nhật", "sushi", "ramen", "udon", "teriyaki", "matcha", "miso", "tempura", "katsu", "onigiri", "takoyaki", "yakitori", "okonomiyaki"],
    "hàn quốc": ["hàn quốc", "kim chi", "kimchi", "tokbokki", "tteokbokki", "kimbap", "bibimbap", "bulgogi", "jajangmyeon", "gà cay phô mai", "miến trộn hàn"],
    "thái lan": ["thái", "tom yum", "tomyum", "pad thai", "som tum", "gỏi đu đủ thái", "cà ri thái", "lẩu thái", "trà sữa thái", "xôi xoài"],
    "trung hoa": ["trung hoa", "tứ xuyên", "quảng đông", "dimsum", "há cảo", "sủi cảo", "hoành thánh", "xá xíu", "vịt quay bắc kinh", "đậu phụ tứ xuyên"],
    "âu mỹ": ["pizza", "pasta", "spaghetti", "mì ý", "steak", "bít tết", "burger", "sandwich", "lasagna", "salad trộn sốt mè", "súp kem", "beefsteak", "carbonara", "bolognese"],
    "chay": ["chay", "vegetarian", "vegan", "thuần chay"],
}


def normalize_text(text: str) -> str:
    """Normalize Vietnamese text to NFC lowercase with collapsed whitespace."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"\|", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_goal(goal: str) -> str:
    """Map UI or user-supplied goal string to a canonical goal key."""
    key = normalize_text(goal)
    return GOAL_ALIAS_MAP.get(key, "healthy")


def normalize_cuisine(cuisine: str) -> str:
    """Map UI or user-supplied cuisine string to a canonical cuisine key."""
    key = normalize_text(cuisine)
    return CUISINE_ALIAS_MAP.get(key, key)


def contains_term(text: str, term: str) -> bool:
    """Unicode-aware word-boundary match so e.g. 'cá' never matches 'cách'."""
    if not text or not term:
        return False
    pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
    return re.search(pattern, text) is not None


def compile_terms_regex(terms: list[str]) -> re.Pattern:
    """Compile a single alternation regex with Unicode word boundaries for fast scanning."""
    ordered = sorted({t for t in terms if t}, key=len, reverse=True)
    if not ordered:
        return re.compile(r"(?!x)x")
    alt = "|".join(re.escape(t) for t in ordered)
    return re.compile(rf"(?<!\w)(?:{alt})(?!\w)")


_COMPILED_CUISINE_REGEXES = {
    tag: compile_terms_regex(kws)
    for tag, kws in CUISINE_DETECTION_KEYWORDS.items()
}


def detect_recipe_cuisines(recipe: dict) -> set[str]:
    """Infer cuisine tags for a recipe using both its dataset label and text cues."""
    tags = set()
    raw_cuisine = normalize_cuisine(recipe.get("cuisine", ""))
    if raw_cuisine:
        tags.add(raw_cuisine)

    combined = normalize_text(
        f"{recipe.get('title', '')} {recipe.get('keywords', '')}"
    )
    for cuisine_tag, regex in _COMPILED_CUISINE_REGEXES.items():
        if regex.search(combined):
            tags.add(cuisine_tag)

    return tags
