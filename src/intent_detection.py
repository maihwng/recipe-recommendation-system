"""Hybrid Vietnamese Food Intent Detection with Negation Handling & SBERT Classifier.

Architecture:
1. Unicode NFC normalization & negation span extraction (e.g. "không béo", "không ớt").
2. Word-boundary entity extraction for ingredients, flavors, cooking methods, and meal types.
3. Rule-based high-precision goal signals (with disambiguated non-overlapping dictionaries).
4. Supervised LogisticRegression classifier trained on Vietnamese-SBERT embeddings of
   curated intent prototypes (cached in memory per model instance).
5. Confidence-calibrated fusion of explicit rule signals + SBERT classifier probabilities.
"""

import re
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.config import contains_term, normalize_text


LABELS = ["weight_loss", "weight_gain", "healthy"]

# High-precision, NON-OVERLAPPING explicit goal signals
EXPLICIT_GOAL_PHRASES = {
    "weight_loss": [
        "giảm cân", "giam can", "giảm mỡ", "giam mo", "ăn kiêng", "an kieng",
        "eat clean", "diet", "low cal", "low carb", "low-carb", "keto",
        "ít calo", "it calo", "ít béo", "it beo", "không béo", "khong beo",
        "không mỡ", "khong mo", "ít dầu mỡ", "ít dầu", "fit body", "lean",
        "giữ dáng", "giu dang", "thon gọn", "đốt mỡ", "xuống ký", "xuống cân",
        "siết cân", "siết mỡ", "giảm béo",
    ],
    "weight_gain": [
        "tăng cân", "tang can", "tăng cơ", "tang co", "lên cân", "len can",
        "lên ký", "len ky", "mập hơn", "map hon", "béo hơn", "beo hon",
        "cho mập", "cho béo", "bulk", "bulking", "mass", "nhiều calo",
        "giàu calo", "giàu đạm", "nhiều đạm", "giàu năng lượng", "bồi bổ",
        "muốn béo", "muốn mập", "người gầy",
    ],
    "healthy": [
        "healthy", "cân bằng", "balance", "lành mạnh", "lanh manh",
        "tốt cho sức khỏe", "cho sức khỏe", "sức khỏe", "dinh dưỡng",
        "dinh duong", "wellness", "thanh đạm", "thanh mát", "giải nhiệt",
        "detox", "tươi ngon", "tươi mát", "nguyên chất", "ít muối",
        "bổ dưỡng", "tốt cho tim mạch",
    ],
}

# Soft culinary cues (used only as weak fallback or tie-breaking signals)
SOFT_GOAL_CUES = {
    "weight_loss": ["salad", "gỏi", "ức gà", "yến mạch giảm"],
    "weight_gain": ["béo ngậy", "phô mai", "chiên giòn", "gà rán", "xốt béo", "sốt béo", "bơ sữa", "kem béo"],
    "healthy": ["yến mạch", "đậu phụ", "đậu hũ", "nấm", "hạt chia", "gạo lứt", "rau xanh", "nước ép"],
}

# Curated training prototypes for the SBERT intent classifier
# (strictly distinct from held-out evaluation queries)
INTENT_TRAINING_SAMPLES = {
    "weight_loss": [
        "món ăn hỗ trợ giảm cân nhanh",
        "thực đơn ăn kiêng ít năng lượng",
        "tôi đang muốn xuống mấy ký nên ăn gì",
        "gợi ý đồ ăn low carb ít tinh bột",
        "bữa ăn eat clean cho người siết mỡ",
        "đồ luộc thanh nhẹ không dầu mỡ",
        "tìm món ít béo để giữ vóc dáng",
        "ăn gì buổi tối không bị tích mỡ bụng",
        "salad ức gà áp chảo ít sốt",
        "món hấp nhẹ nhàng cho người đang diet",
        "cần thực đơn thâm hụt calo mỗi ngày",
        "đồ ăn không đường không chất béo",
        "gỏi cuốn rau củ ít tinh bột",
        "tôi muốn giảm vòng eo nên nấu món gì",
        "thức ăn thanh đạm đốt mỡ thừa",
        "món ăn phù hợp cho quá trình giảm béo",
        "bữa trưa nhẹ bụng ít kcal",
        "nấu gì với rau củ để giảm cân hiệu quả",
        "chế độ keto nên ăn món nào ngon",
        "đồ ăn gọn nhẹ giúp giữ dáng thon thả",
    ],
    "weight_gain": [
        "tôi gầy quá muốn ăn gì để lên cân",
        "thực đơn tăng cân tăng cơ cho người tập gym",
        "món ăn giàu đạm và nhiều tinh bột",
        "gợi ý món nhiều calo giúp nhanh có da có thịt",
        "ăn gì để mập lên nhanh chóng",
        "món chiên xào đậm đà giàu năng lượng",
        "đồ ăn béo ngậy nhiều phô mai bơ sữa",
        "bữa ăn bulk cho người tập thể hình",
        "cơm thịt kho trứng nhiều năng lượng",
        "món bò nướng sốt bơ tỏi giàu protein",
        "thực phẩm giúp cải thiện cân nặng cho người ốm",
        "món ngon nhiều dinh dưỡng để bồi bổ tăng ký",
        "gà rán giòn sốt béo nhiều năng lượng",
        "ăn đêm món gì dễ tăng cân nhất",
        "mì xào bò trứng giàu chất béo và đạm",
        "tôi cần nạp thêm nhiều calo mỗi bữa",
        "đồ ăn giàu protein để phát triển cơ bắp",
        "bữa sáng no lâu giàu tinh bột và thịt",
        "món sườn nướng mật ong ăn cùng cơm trắng",
        "gợi ý đồ ăn ngậy béo giúp tăng trọng lượng",
    ],
    "healthy": [
        "hôm nay ăn gì cho tốt sức khỏe",
        "món ăn cân bằng dinh dưỡng cho cả gia đình",
        "gợi ý bữa cơm gia đình lành mạnh",
        "đồ ăn thanh mát giải nhiệt ngày nắng",
        "món canh rau củ bổ dưỡng dễ tiêu hóa",
        "nấu gì với nấm và đậu hũ cho bữa tối",
        "thức uống từ trái cây tươi nguyên chất",
        "bữa sáng đủ chất với yến mạch và trái cây",
        "món ăn hàng ngày ngon miệng đủ vitamin",
        "ăn gì hôm nay cho đỡ ngán",
        "gợi ý món ngon dễ làm tại nhà",
        "món cá hấp gừng tốt cho tim mạch",
        "súp bí đỏ giàu dưỡng chất tự nhiên",
        "món chay thanh tịnh tốt cho hệ tiêu hóa",
        "cơm gạo lứt kết hợp rau xanh và cá hồi",
        "món nước thanh ngọt nhẹ nhàng cho ngày mưa",
        "gợi ý vài món đơn giản ngon cơm",
        "đồ ăn tươi sạch hạn chế gia vị công nghiệp",
        "tìm món ngon từ nguyên liệu có sẵn trong tủ lạnh",
        "món ăn bổ máu và tăng sức đề kháng",
    ],
}

MEAL_KEYWORDS = {
    "breakfast": ["bữa sáng", "ăn sáng", "buổi sáng", "sáng nay", "sáng", "morning", "breakfast"],
    "lunch": ["bữa trưa", "ăn trưa", "buổi trưa", "trưa nay", "trưa", "lunch"],
    "dinner": ["bữa tối", "ăn tối", "buổi tối", "tối nay", "chiều tối", "tối", "evening", "dinner"],
    "snack": ["ăn vặt", "bữa phụ", "ăn nhẹ", "xế chiều", "tráng miệng", "snack"],
}

# Longer multi-word ingredients listed first to avoid redundant sub-matches
INGREDIENTS = [
    "ức gà", "thịt bò", "thịt heo", "thịt lợn", "thịt vịt", "thịt gà",
    "cá hồi", "cá thu", "cá ngừ", "cá lóc", "cá basa", "cá chép",
    "đậu phụ", "đậu hũ", "đậu xanh", "đậu đỏ", "đậu đen", "đậu nành", "đậu phộng",
    "yến mạch", "gạo lứt", "khoai lang", "khoai tây", "bánh mì", "bánh tráng",
    "cà rốt", "cà chua", "cà tím", "bí đỏ", "bí đao", "bí xanh", "su hào",
    "bông cải", "bắp cải", "rau muống", "rau cải", "rau sống", "rau xanh", "rau củ",
    "nấm rơm", "nấm hương", "nấm kim châm", "nấm đùi gà", "nấm đông cô",
    "nước mắm", "nước dừa", "mật ong", "phô mai", "sữa chua", "sữa tươi",
    "hải sản", "ba chỉ", "sườn non", "chả lụa", "xúc xích", "lạp xưởng",
    "xoài", "bơ", "chuối", "táo", "cam", "dứa", "trái thơm", "quả thơm", "dưa leo", "dưa chuột",
    "gà", "bò", "heo", "lợn", "vịt", "tôm", "cá", "mực", "cua", "ốc", "nghêu", "hến",
    "trứng", "thịt", "sườn", "rau", "nấm", "cơm", "cháo", "bún", "phở", "miến", "mì",
    "khoai", "bắp", "ngô", "sữa", "hành", "tỏi", "ớt", "gừng", "sả", "tiêu",
    "cải", "măng", "salad", "bánh", "mè", "lạc",
]

# When a compound ingredient matches, suppress its generic constituent token
COMPOUND_SUPPRESSIONS = {
    "ức gà": {"gà"},
    "thịt gà": {"thịt", "gà"},
    "thịt bò": {"thịt", "bò"},
    "thịt heo": {"thịt", "heo"},
    "thịt lợn": {"thịt", "lợn"},
    "thịt vịt": {"thịt", "vịt"},
    "cá hồi": {"cá"},
    "cá thu": {"cá"},
    "cá ngừ": {"cá"},
    "cá lóc": {"cá"},
    "cá basa": {"cá"},
    "cá chép": {"cá"},
    "bắp cải": {"bắp", "cải"},
    "bông cải": {"cải"},
    "rau muống": {"rau"},
    "rau cải": {"rau", "cải"},
    "rau sống": {"rau"},
    "rau xanh": {"rau"},
    "rau củ": {"rau"},
    "nấm rơm": {"nấm"},
    "nấm hương": {"nấm"},
    "nấm kim châm": {"nấm"},
    "nấm đùi gà": {"nấm", "gà"},
    "nấm đông cô": {"nấm"},
    "khoai lang": {"khoai"},
    "khoai tây": {"khoai"},
    "sữa chua": {"sữa"},
    "sữa tươi": {"sữa"},
    "bánh mì": {"bánh", "mì"},
    "bánh tráng": {"bánh"},
    "đậu phộng": {"lạc"},
}

FLAVOR_KEYWORDS = [
    "chua ngọt", "cay", "ngọt", "mặn", "chua", "béo", "thanh", "nhạt", "đắng", "thơm", "giòn",
]

COOKING_METHOD_KEYWORDS = [
    "áp chảo", "nướng", "chiên", "rán", "luộc", "hấp", "xào", "kho", "nấu",
    "rang", "trộn", "gỏi", "nộm", "hầm", "om", "lẩu", "rim", "nước ép", "sinh tố",
]

COOKING_METHOD_CANONICAL = {
    "rán": "chiên",
    "nộm": "gỏi",
}

NEGATION_WORDS = r"(?:không|ko|k|đừng|tránh|bỏ|bớt|kiêng)"

# Phrases that are NOT ingredients/cooking/flavors/meals despite sharing a token
FALSE_POSITIVE_PHRASES = {
    "hấp": ["hấp dẫn"],
    "thơm": ["trái thơm", "quả thơm", "nước ép thơm", "dứa thơm"],
    "tiêu": ["mục tiêu", "tiêu hóa", "tiêu chuẩn"],
    "béo": ["béo hơn", "muốn béo", "cho béo", "giảm béo", "béo phì"],
    "chua": ["cà chua", "sữa chua", "dưa chua"],
    "thanh": ["thanh mát", "thanh đạm", "thanh nhẹ", "thanh lọc", "thanh nhiệt"],
    "ăn nhẹ": ["nhẹ bụng"],
}

# Module-level cache: model id -> fitted LogisticRegression + class list
_CLASSIFIER_CACHE: dict[int, LogisticRegression] = {}
user_memory: dict[str, list[dict]] = {}


def clean_text(text: str) -> str:
    return normalize_text(text)


def _get_or_train_classifier(model) -> LogisticRegression:
    model_key = id(model)
    if model_key in _CLASSIFIER_CACHE:
        return _CLASSIFIER_CACHE[model_key]

    texts = []
    y = []
    for label in LABELS:
        for sample in INTENT_TRAINING_SAMPLES[label]:
            texts.append(clean_text(sample))
            y.append(label)

    X = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    clf = LogisticRegression(C=3.0, max_iter=500, random_state=42)
    clf.fit(X, y)
    _CLASSIFIER_CACHE[model_key] = clf
    return clf


def extract_negations(text: str) -> tuple[str, list[str], list[str], list[str]]:
    """Extract negated ingredients, flavors, and diet-negation cues, returning masked text.

    Example:
        "tôm luộc không béo, không ớt"
        -> masked_text: "tôm luộc  ,  "
        -> excluded_ingredients: ["ớt"]
        -> excluded_flavors: ["béo"]
        -> weight_loss_negations: ["không béo"]
    """
    masked = text
    excluded_ingredients = []
    excluded_flavors = []
    weight_loss_negations = []

    # 1. Diet-specific negations (e.g. "không béo", "không mỡ", "không dầu", "ít béo", "ít dầu")
    diet_neg_pattern = re.compile(
        rf"(?<!\w)(?:{NEGATION_WORDS}|ít)\s+(béo|mỡ|dầu mỡ|dầu|đường|calo|tinh bột)(?!\w)"
    )
    for m in diet_neg_pattern.finditer(text):
        phrase = m.group(0).strip()
        target = m.group(1).strip()
        weight_loss_negations.append(phrase)
        if target in FLAVOR_KEYWORDS and target not in excluded_flavors:
            excluded_flavors.append(target)
        masked = masked.replace(phrase, " ")

    # 2. Negated ingredients (e.g. "không ớt", "không hành", "kiêng tôm", "không ăn thịt bò")
    ing_pattern = "|".join(re.escape(i) for i in sorted(INGREDIENTS, key=len, reverse=True))
    ing_neg_regex = re.compile(
        rf"(?<!\w){NEGATION_WORDS}(?:\s+ăn|\s+cho|\s+bỏ|\s+có)?\s+({ing_pattern})(?!\w)"
    )
    for m in ing_neg_regex.finditer(masked):
        ing = m.group(1).strip()
        if ing not in excluded_ingredients:
            excluded_ingredients.append(ing)
        masked = masked.replace(m.group(0), " ")

    # 3. Negated flavors (e.g. "không cay", "không ngọt", "ít mặn")
    flv_pattern = "|".join(re.escape(f) for f in sorted(FLAVOR_KEYWORDS, key=len, reverse=True))
    flv_neg_regex = re.compile(
        rf"(?<!\w){NEGATION_WORDS}\s+({flv_pattern})(?!\w)"
    )
    for m in flv_neg_regex.finditer(masked):
        flv = m.group(1).strip()
        if flv not in excluded_flavors:
            excluded_flavors.append(flv)
        masked = masked.replace(m.group(0), " ")

    masked = re.sub(r"\s+", " ", masked).strip()
    return masked, excluded_ingredients, excluded_flavors, weight_loss_negations


def _contains_excluding_fp(text: str, term: str) -> bool:
    """Match term with word boundaries after stripping known Vietnamese compound false positives."""
    if not contains_term(text, term):
        return False
    fps = FALSE_POSITIVE_PHRASES.get(term)
    if not fps:
        return True
    cleaned = text
    for fp in fps:
        cleaned = cleaned.replace(fp, " ")
    return contains_term(cleaned, term)


def _extract_entities(masked_text: str) -> dict:
    # Meal type
    meal_type = "any"
    for label, keywords in MEAL_KEYWORDS.items():
        if any(_contains_excluding_fp(masked_text, kw) for kw in keywords):
            meal_type = label
            break

    # Ingredients (suppress generic constituent if compound matched)
    matched_ingredients = []
    suppressed = set()
    for item in INGREDIENTS:
        if item in suppressed:
            continue
        if _contains_excluding_fp(masked_text, item):
            matched_ingredients.append(item)
            if item in COMPOUND_SUPPRESSIONS:
                suppressed.update(COMPOUND_SUPPRESSIONS[item])

    # Flavors
    flavors = []
    for item in FLAVOR_KEYWORDS:
        if _contains_excluding_fp(masked_text, item):
            flavors.append(item)
    if "chua ngọt" in flavors:
        flavors = [f for f in flavors if f not in ("chua", "ngọt")]

    # Cooking methods
    cooking_methods = []
    for item in COOKING_METHOD_KEYWORDS:
        if _contains_excluding_fp(masked_text, item):
            canonical = COOKING_METHOD_CANONICAL.get(item, item)
            if canonical not in cooking_methods:
                cooking_methods.append(canonical)

    return {
        "meal_type": meal_type,
        "ingredients": matched_ingredients,
        "flavors": flavors,
        "cooking_methods": cooking_methods,
    }


def rule_based_intent(text: str) -> dict:
    norm_text = clean_text(text)
    masked_text, excluded_ingredients, excluded_flavors, wl_negations = extract_negations(norm_text)
    entities = _extract_entities(masked_text)

    # Score explicit phrases on original normalized text (so "không béo" triggers weight_loss)
    explicit_scores = {label: 0 for label in LABELS}
    for label, phrases in EXPLICIT_GOAL_PHRASES.items():
        for phrase in phrases:
            if contains_term(norm_text, phrase):
                explicit_scores[label] += 2

    if wl_negations:
        explicit_scores["weight_loss"] += 2 * len(wl_negations)

    # Soft culinary cues evaluated on masked_text (so "không béo" doesn't trigger weight_gain)
    soft_scores = {label: 0 for label in LABELS}
    for label, cues in SOFT_GOAL_CUES.items():
        for cue in cues:
            if contains_term(masked_text, cue):
                soft_scores[label] += 1

    max_explicit = max(explicit_scores.values())
    max_soft = max(soft_scores.values())

    # Priority order for ties favors healthy (neutral) rather than weight_loss
    tie_order = ["healthy", "weight_loss", "weight_gain"]

    if max_explicit > 0:
        goal = max(tie_order, key=lambda lbl: (explicit_scores[lbl], soft_scores[lbl]))
        rule_strength = "explicit"
    elif max_soft > 0:
        goal = max(tie_order, key=lambda lbl: soft_scores[lbl])
        rule_strength = "soft"
    else:
        goal = "healthy"
        rule_strength = "none"

    raw_keywords = (
        entities["ingredients"]
        + entities["cooking_methods"]
        + entities["flavors"]
    )
    # Deduplicate preserving order
    raw_keywords = list(dict.fromkeys(raw_keywords))

    return {
        "intent": goal,
        "rule_strength": rule_strength,
        "explicit_scores": explicit_scores,
        "meal_type": entities["meal_type"],
        "ingredients": entities["ingredients"],
        "flavors": entities["flavors"],
        "cooking_methods": entities["cooking_methods"],
        "excluded_ingredients": excluded_ingredients,
        "excluded_flavors": excluded_flavors,
        "raw_keywords": raw_keywords,
    }


def embedding_predict(text: str, model) -> dict:
    """Predict goal intent using LogisticRegression over normalized Vietnamese-SBERT embeddings."""
    clf = _get_or_train_classifier(model)
    emb = model.encode([clean_text(text)], normalize_embeddings=True, convert_to_numpy=True)
    probs = clf.predict_proba(emb)[0]
    classes = list(clf.classes_)
    score_map = {cls: float(p) for cls, p in zip(classes, probs)}
    best_idx = int(np.argmax(probs))
    return {
        "intent": classes[best_idx],
        "confidence": float(probs[best_idx]),
        "probabilities": score_map,
    }


def get_user_history(user_id: str) -> list[dict]:
    return user_memory.get(user_id, [])


def update_user_history(user_id: str, query: str, intent: dict) -> None:
    user_memory.setdefault(user_id, []).append({
        "query": query,
        "intent": intent,
    })


def analyze_query(
    query: str,
    model=None,
    user_id: str | None = None,
    embedding_threshold: float = 0.55,
) -> dict:
    """Analyze a Vietnamese food query into intent, entities, and exclusions."""
    rule_result = rule_based_intent(query)

    emb_result = None
    if model is not None:
        emb_result = embedding_predict(query, model)

    # Decision fusion:
    # 1. Explicit unambiguous rule match has highest precision.
    # 2. If no explicit rule match (soft or none), trust SBERT classifier when confident.
    # 3. For very short 1-2 word ambiguous queries with no goal cues (e.g. "Tôm", "Cơm"),
    #    default to "healthy" unless classifier is very confident (>= 0.72).
    word_count = len(clean_text(query).split())

    if rule_result["rule_strength"] == "explicit":
        final_goal = rule_result["intent"]
        method = "hybrid_rule_explicit"
        confidence = (
            max(0.85, emb_result["probabilities"].get(final_goal, 0.85))
            if emb_result
            else 0.90
        )
    elif emb_result is not None:
        effective_threshold = 0.72 if word_count <= 2 else embedding_threshold
        if emb_result["confidence"] >= effective_threshold:
            final_goal = emb_result["intent"]
            method = "sbert_classifier"
            confidence = emb_result["confidence"]
        elif rule_result["rule_strength"] == "soft":
            final_goal = rule_result["intent"]
            method = "rule_soft"
            confidence = emb_result["probabilities"].get(final_goal, 0.50)
        else:
            final_goal = "healthy"
            method = "default_healthy"
            confidence = emb_result["probabilities"].get("healthy", 0.50)
    else:
        final_goal = rule_result["intent"]
        method = f"rule_{rule_result['rule_strength']}"
        confidence = 0.75 if rule_result["rule_strength"] != "none" else 0.50

    result = {
        "query": query,
        "method": method,
        "confidence": round(float(confidence), 4),
        "intent": final_goal,
        "meal_type": rule_result["meal_type"],
        "ingredients": rule_result["ingredients"],
        "flavors": rule_result["flavors"],
        "cooking_methods": rule_result["cooking_methods"],
        "excluded_ingredients": rule_result["excluded_ingredients"],
        "excluded_flavors": rule_result["excluded_flavors"],
        "raw_keywords": rule_result["raw_keywords"],
    }

    if user_id:
        history = get_user_history(user_id)
        if history and result["intent"] == "healthy" and not result["raw_keywords"] and word_count <= 3:
            prev_intent = history[-1]["intent"]
            if isinstance(prev_intent, dict):
                result["intent"] = prev_intent.get("intent", "healthy")
        update_user_history(user_id, query, result)

    return result
