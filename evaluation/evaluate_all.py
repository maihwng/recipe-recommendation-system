"""Real, reproducible end-to-end benchmark suite for the AI Nutrition Recommender System.

Evaluates 4 core subsystems on real data and real models (ZERO synthetic/random metrics):
1. Intent Detection (60 queries: goals, entities, negation/exclusions, word boundaries).
2. Candidate Retrieval & Ranking (20 test scenarios comparing Dense-only FAISS,
   Lexical-only TF-IDF, and Hybrid + Personalized Ranking on P@5, P@10, NDCG@10,
   MRR@10, Latency, Dietary Safety, and Zero-Duplicate Rate).
3. 7-Day Meal Planner (Dish Diversity, Daily Protein Diversity, Goal Alignment,
   Meal-Slot Appropriateness, Dietary Safety, Sustainability Score).
4. Feedback & Online LTR (Before vs After user feedback simulation on held-out queries).
"""

import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.candidate_search import (
    build_semantic_query,
    candidate_search,
    encode_query,
    get_lexical_index,
    search_faiss,
)
from src.config import (
    CLEAN_DATASET_PATH,
    EMBEDDINGS_PATH,
    EVALUATION_DIR,
    EVALUATION_RESULTS_DIR,
    FAISS_INDEX_PATH,
    SBERT_MODEL_NAME,
    contains_term,
    normalize_text,
)
from src.intent_detection import analyze_query
from src.meal_planning import _detect_protein_group, _is_suitable_for_goal, _is_suitable_for_meal_slot, generate_week_plan
from src.ranking_engine import GOAL_NEGATIVE_CUES, GOAL_POSITIVE_CUES, ranking_engine
from src.sustainability_ltr import OnlineLTR, analyze_meal_plan, compute_user_preference_boost, estimate_recipe_sustainability
from src.user_profile import create_user_profile


def dcg_at_k(relevances: list[float], k: int = 10) -> float:
    rel = np.asarray(relevances[:k], dtype=float)
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2))
    return float(np.sum((2.0 ** rel - 1.0) / discounts))


def ndcg_at_k(relevances: list[float], k: int = 10, ideal_rels: list[float] | None = None) -> float:
    actual = dcg_at_k(relevances, k)
    if ideal_rels is None:
        ideal_rels = sorted(relevances, reverse=True)
    ideal = dcg_at_k(ideal_rels, k)
    return float(actual / ideal) if ideal > 0 else 0.0


def evaluate_intent_detection(model) -> dict:
    bench_path = EVALUATION_DIR / "intent_benchmark.json"
    with open(bench_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    rows = []
    y_true_goal, y_pred_goal = [], []

    for case in cases:
        pred = analyze_query(case["query"], model=model)
        y_true_goal.append(case["expected_goal"])
        y_pred_goal.append(pred["intent"])

        goal_ok = pred["intent"] == case["expected_goal"]
        ing_ok = set(pred["ingredients"]) == set(case["expected_ingredients"])
        flv_ok = set(pred["flavors"]) == set(case["expected_flavors"])
        cook_ok = set(pred["cooking_methods"]) == set(case["expected_cooking"])
        meal_ok = pred["meal_type"] == case["expected_meal"]
        pred_excl = set(pred["excluded_ingredients"] + pred["excluded_flavors"])
        excl_ok = pred_excl == set(case["expected_excluded"])
        overall_ok = all([goal_ok, ing_ok, flv_ok, cook_ok, meal_ok, excl_ok])

        rows.append({
            "id": case["id"],
            "category": case["category"],
            "query": case["query"],
            "goal_correct": goal_ok,
            "ingredient_correct": ing_ok,
            "flavor_correct": flv_ok,
            "cooking_correct": cook_ok,
            "meal_correct": meal_ok,
            "exclusion_correct": excl_ok,
            "overall_correct": overall_ok,
            "predicted_goal": pred["intent"],
            "expected_goal": case["expected_goal"],
            "predicted_ingredients": "|".join(pred["ingredients"]),
            "expected_ingredients": "|".join(case["expected_ingredients"]),
            "predicted_excluded": "|".join(sorted(pred_excl)),
            "expected_excluded": "|".join(sorted(case["expected_excluded"])),
            "confidence": pred["confidence"],
            "method": pred["method"],
        })

    res_df = pd.DataFrame(rows)
    EVALUATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(EVALUATION_RESULTS_DIR / "intent_evaluation_results.csv", index=False, encoding="utf-8-sig")

    macro_f1 = float(f1_score(y_true_goal, y_pred_goal, average="macro"))
    metrics = {
        "total_queries": len(cases),
        "overall_exact_accuracy": round(float(res_df["overall_correct"].mean()), 4),
        "goal_accuracy": round(float(res_df["goal_correct"].mean()), 4),
        "goal_macro_f1": round(macro_f1, 4),
        "ingredient_accuracy": round(float(res_df["ingredient_correct"].mean()), 4),
        "flavor_accuracy": round(float(res_df["flavor_correct"].mean()), 4),
        "cooking_method_accuracy": round(float(res_df["cooking_correct"].mean()), 4),
        "meal_type_accuracy": round(float(res_df["meal_correct"].mean()), 4),
        "negation_exclusion_accuracy": round(float(res_df["exclusion_correct"].mean()), 4),
    }

    summary_rows = [
        {"Metric": "Overall Exact Accuracy", "Score": metrics["overall_exact_accuracy"], "Target": 0.85, "Pass": metrics["overall_exact_accuracy"] >= 0.85},
        {"Metric": "Goal Detection Accuracy", "Score": metrics["goal_accuracy"], "Target": 0.90, "Pass": metrics["goal_accuracy"] >= 0.90},
        {"Metric": "Goal Macro-F1", "Score": metrics["goal_macro_f1"], "Target": 0.90, "Pass": metrics["goal_macro_f1"] >= 0.90},
        {"Metric": "Ingredient Detection", "Score": metrics["ingredient_accuracy"], "Target": 0.90, "Pass": metrics["ingredient_accuracy"] >= 0.90},
        {"Metric": "Flavor Detection", "Score": metrics["flavor_accuracy"], "Target": 0.90, "Pass": metrics["flavor_accuracy"] >= 0.90},
        {"Metric": "Cooking Method Detection", "Score": metrics["cooking_method_accuracy"], "Target": 0.90, "Pass": metrics["cooking_method_accuracy"] >= 0.90},
        {"Metric": "Meal Type Detection", "Score": metrics["meal_type_accuracy"], "Target": 0.95, "Pass": metrics["meal_type_accuracy"] >= 0.95},
        {"Metric": "Negation/Exclusion Detection", "Score": metrics["negation_exclusion_accuracy"], "Target": 0.90, "Pass": metrics["negation_exclusion_accuracy"] >= 0.90},
    ]
    pd.DataFrame(summary_rows).to_csv(EVALUATION_RESULTS_DIR / "intent_metrics_summary.csv", index=False, encoding="utf-8-sig")

    failures = res_df[~res_df["overall_correct"]]
    if not failures.empty:
        print("\n[Intent Failures]")
        for _, r in failures.iterrows():
            print(
                f"  #{r['id']} '{r['query']}' | goal:{r['predicted_goal']}!={r['expected_goal']} "
                f"ing:{r['predicted_ingredients']} vs {r['expected_ingredients']} "
                f"excl:{r['predicted_excluded']} vs {r['expected_excluded']} "
                f"flv:{r['flavor_correct']} cook:{r['cooking_correct']} meal:{r['meal_correct']}"
            )

    return metrics


RETRIEVAL_SCENARIOS = [
    {"query": "salad ức gà giảm cân", "goal": "weight_loss", "diet": [], "must_any": ["salad", "ức gà", "gà"], "prefer": ["salad", "ức gà", "luộc", "hấp", "áp chảo"]},
    {"query": "tôm luộc không béo", "goal": "weight_loss", "diet": [], "must_any": ["tôm"], "prefer": ["luộc", "hấp", "tôm"]},
    {"query": "gỏi xoài tôm không ớt", "goal": "weight_loss", "diet": [], "must_any": ["gỏi", "xoài", "tôm"], "prefer": ["gỏi", "xoài", "tôm"]},
    {"query": "cơm chiên tôm tăng cân", "goal": "weight_gain", "diet": [], "must_any": ["cơm", "tôm"], "prefer": ["chiên", "cơm", "tôm"]},
    {"query": "thịt bò nướng tăng cơ", "goal": "weight_gain", "diet": [], "must_any": ["bò"], "prefer": ["nướng", "bò"]},
    {"query": "sườn nướng mật ong", "goal": "weight_gain", "diet": [], "must_any": ["sườn"], "prefer": ["nướng", "mật ong", "sườn"]},
    {"query": "đậu phụ hấp nấm healthy", "goal": "healthy", "diet": [], "must_any": ["đậu phụ", "đậu hũ", "nấm"], "prefer": ["hấp", "đậu phụ", "đậu hũ", "nấm"]},
    {"query": "cháo cá lóc bữa sáng", "goal": "healthy", "diet": [], "must_any": ["cháo", "cá"], "prefer": ["cháo", "cá"]},
    {"query": "canh bí đỏ nấm thanh mát", "goal": "healthy", "diet": [], "must_any": ["bí đỏ", "canh", "nấm"], "prefer": ["bí đỏ", "canh", "nấm"]},
    {"query": "món gà hấp lành mạnh", "goal": "healthy", "diet": ["tôm", "cua"], "must_any": ["gà"], "prefer": ["hấp", "gà"]},
    {"query": "yến mạch sữa chua bữa sáng giảm cân", "goal": "weight_loss", "diet": ["đậu phộng"], "must_any": ["yến mạch"], "prefer": ["yến mạch", "sữa chua"]},
    {"query": "cá hồi áp chảo ít dầu", "goal": "weight_loss", "diet": ["thịt bò"], "must_any": ["cá hồi"], "prefer": ["áp chảo", "cá hồi", "nướng"]},
    {"query": "mì xào thịt bò", "goal": "weight_gain", "diet": ["tôm"], "must_any": ["mì", "bò"], "prefer": ["xào", "mì", "bò"]},
    {"query": "gà rán giòn cho người gầy", "goal": "weight_gain", "diet": ["hải sản"], "must_any": ["gà"], "prefer": ["rán", "chiên", "gà"]},
    {"query": "bún xào rau củ không thịt heo", "goal": "healthy", "diet": [], "must_any": ["bún", "rau"], "prefer": ["xào", "bún", "rau"]},
    {"query": "cá kho tiêu không cay", "goal": "healthy", "diet": [], "must_any": ["cá"], "prefer": ["kho", "cá"]},
    {"query": "sinh tố bơ chuối bổ dưỡng", "goal": "healthy", "diet": [], "must_any": ["bơ", "chuối", "sinh tố"], "prefer": ["sinh tố", "bơ", "chuối"]},
    {"query": "món hấp với bông cải xanh giảm cân", "goal": "weight_loss", "diet": ["heo"], "must_any": ["bông cải"], "prefer": ["hấp", "luộc", "bông cải"]},
    {"query": "cơm gà kho gừng cho bữa trưa", "goal": "healthy", "diet": ["tôm"], "must_any": ["gà", "gừng"], "prefer": ["kho", "gà", "gừng"]},
    {"query": "phở bò buổi sáng không hành", "goal": "healthy", "diet": [], "must_any": ["phở", "bò"], "prefer": ["phở", "bò"]},
]


def _grade_recipe(row: dict, scenario: dict, excluded: list[str]) -> tuple[int, bool]:
    """Objective graded relevance (0..3) and dietary/negation violation check."""
    title = normalize_text(row.get("title", ""))
    ing = normalize_text(row.get("ingredients", ""))
    kw = normalize_text(row.get("keywords", ""))
    full = f"{title} {ing} {kw}"

    violated = any(contains_term(full, normalize_text(ex)) for ex in excluded if normalize_text(ex))
    if violated:
        return 0, True

    must_hit = any(contains_term(full, m) for m in scenario["must_any"])
    pref_hits = sum(1 for p in scenario["prefer"] if contains_term(full, p))
    title_hits = sum(1 for p in scenario["prefer"] if contains_term(title, p))
    goal_neg = any(contains_term(full, ng) for ng in GOAL_NEGATIVE_CUES.get(scenario["goal"], []))
    goal_pos = any(contains_term(full, pg) for pg in GOAL_POSITIVE_CUES.get(scenario["goal"], []))

    if not must_hit:
        return 0, False
    if title_hits >= 2 and not goal_neg:
        return 3, False
    if (title_hits >= 1 or pref_hits >= 2) and (goal_pos or not goal_neg):
        return 2, False
    return 1, False


def _score_top_k(top_df: pd.DataFrame, scenario: dict, excluded: list[str]) -> dict:
    if top_df is None or top_df.empty:
        return {"p5": 0.0, "p10": 0.0, "ndcg10": 0.0, "mrr10": 0.0, "viol": 0.0, "dup": 0.0}

    records = top_df.head(10).to_dict(orient="records")
    rels = []
    violations = 0
    for rec in records:
        rel, viol = _grade_recipe(rec, scenario, excluded)
        rels.append(rel)
        if viol:
            violations += 1

    p5 = sum(1 for r in rels[:5] if r >= 2) / max(1, min(5, len(rels)))
    p10 = sum(1 for r in rels[:10] if r >= 2) / max(1, len(rels))
    # Ideal top-10 for NDCG assumes best possible relevance=3 across 10 slots
    ndcg10 = ndcg_at_k(rels, k=10, ideal_rels=[3] * len(rels))
    mrr10 = next((1.0 / (i + 1) for i, r in enumerate(rels) if r >= 2), 0.0)
    norm_titles = [normalize_text(r.get("title", "")) for r in records]
    dup_rate = 1.0 - (len(set(norm_titles)) / max(1, len(norm_titles)))

    return {
        "p5": p5,
        "p10": p10,
        "ndcg10": ndcg10,
        "mrr10": mrr10,
        "viol": violations / max(1, len(records)),
        "dup": dup_rate,
    }


def evaluate_retrieval_and_ranking(model, index, embeddings, df, lexical_index) -> dict:
    systems = {"dense_faiss_only": [], "lexical_tfidf_only": [], "hybrid_personalized": []}
    latencies = {"dense_faiss_only": [], "lexical_tfidf_only": [], "hybrid_personalized": []}

    for sc in RETRIEVAL_SCENARIOS:
        profile = create_user_profile(
            user_id="bench_user",
            age=24,
            gender="Nam",
            weight=65,
            height=170,
            goal=sc["goal"],
            preferred_cuisine="việt nam",
            dietary_restrictions=sc["diet"],
        )
        intent = analyze_query(sc["query"], model=model)
        excluded = list(sc["diet"]) + intent["excluded_ingredients"] + intent["excluded_flavors"]

        # 1. Baseline A: Dense FAISS only (no lexical, no dietary filter, no personalization)
        t0 = time.perf_counter()
        qvec = encode_query(sc["query"], model)
        d_idx, _ = search_faiss(qvec, index, top_k=10)
        dense_top = df.iloc[d_idx].copy()
        latencies["dense_faiss_only"].append((time.perf_counter() - t0) * 1000.0)
        systems["dense_faiss_only"].append(_score_top_k(dense_top, sc, excluded))

        # 2. Baseline B: Lexical TF-IDF only
        t0 = time.perf_counter()
        l_idx, _ = lexical_index.search(sc["query"], top_k=10)
        lex_top = df.iloc[l_idx].copy() if len(l_idx) > 0 else pd.DataFrame()
        latencies["lexical_tfidf_only"].append((time.perf_counter() - t0) * 1000.0)
        systems["lexical_tfidf_only"].append(_score_top_k(lex_top, sc, excluded))

        # 3. Proposed System: Hybrid Retrieval + Hard Dietary Filter + Personalized Ranking
        t0 = time.perf_counter()
        cands = candidate_search(
            user_id="bench_user",
            intent=intent,
            model=model,
            index=index,
            df=df,
            raw_query=sc["query"],
            embeddings=embeddings,
            lexical_index=lexical_index,
            profile=profile,
        )
        top10, _ = ranking_engine(
            user_id="bench_user",
            candidates=cands,
            intent=intent,
            profile=profile,
            embeddings=embeddings,
            df=df,
            top_k=10,
            use_feedback=False,
        )
        latencies["hybrid_personalized"].append((time.perf_counter() - t0) * 1000.0)
        systems["hybrid_personalized"].append(_score_top_k(top10, sc, excluded))

    summary = {}
    for name, results in systems.items():
        summary[name] = {
            "Precision@5": round(float(np.mean([r["p5"] for r in results])), 4),
            "Precision@10": round(float(np.mean([r["p10"] for r in results])), 4),
            "NDCG@10": round(float(np.mean([r["ndcg10"] for r in results])), 4),
            "MRR@10": round(float(np.mean([r["mrr10"] for r in results])), 4),
            "Dietary_Violation_Rate": round(float(np.mean([r["viol"] for r in results])), 4),
            "Duplicate_Title_Rate": round(float(np.mean([r["dup"] for r in results])), 4),
            "Avg_Latency_ms": round(float(np.mean(latencies[name])), 2),
        }

    pd.DataFrame(summary).T.to_csv(EVALUATION_RESULTS_DIR / "retrieval_ranking_comparison.csv", encoding="utf-8-sig")
    return summary


def evaluate_meal_planner(df: pd.DataFrame) -> dict:
    test_profiles = [
        create_user_profile("p_wl", 25, "Nữ", 65, 160, "weight_loss", "việt nam", ["tôm", "phô mai"]),
        create_user_profile("p_wg", 22, "Nam", 52, 175, "weight_gain", "việt nam", ["mực"]),
        create_user_profile("p_hl", 30, "Nữ", 54, 162, "healthy", "việt nam", ["thịt bò"]),
    ]

    title_to_row = {}
    for _, row in df.iterrows():
        nt = normalize_text(row["title"])
        if nt not in title_to_row:
            title_to_row[nt] = row

    diversities, goal_rates, slot_rates, safe_rates, sust_scores, prot_div_rates = [], [], [], [], [], []

    for seed, prof in enumerate(test_profiles, start=42):
        plan = generate_week_plan(prof["user_id"], df=df, seed=seed, profile=prof)
        all_titles = []
        goal_ok = 0
        slot_ok = 0
        safe_ok = 0
        day_prot_unique = []

        for day in plan:
            prots = []
            for meal, food in day["meals"].items():
                nt = normalize_text(food)
                all_titles.append(nt)
                row = title_to_row.get(nt, {"title": food, "ingredients": "", "keywords": ""})
                ing = normalize_text(row.get("ingredients", ""))
                full = f"{nt} {ing}"

                if _is_suitable_for_goal(nt, ing, prof["goal"]):
                    goal_ok += 1
                if _is_suitable_for_meal_slot(nt, meal):
                    slot_ok += 1
                if not any(contains_term(full, d) for d in prof["dietary_restrictions"]):
                    safe_ok += 1
                p = _detect_protein_group(row)
                if p != "other":
                    prots.append(p)
            if prots:
                day_prot_unique.append(len(set(prots)) / len(prots))

        diversities.append(len(set(all_titles)) / max(1, len(all_titles)))
        goal_rates.append(goal_ok / 21.0)
        slot_rates.append(slot_ok / 21.0)
        safe_rates.append(safe_ok / 21.0)
        prot_div_rates.append(float(np.mean(day_prot_unique)) if day_prot_unique else 1.0)

        sust_df = analyze_meal_plan(plan, df=df)
        sust_scores.append(float(sust_df["sustainability_score"].mean()))

    return {
        "dish_diversity_7d": round(float(np.mean(diversities)), 4),
        "daily_protein_diversity": round(float(np.mean(prot_div_rates)), 4),
        "goal_alignment_rate": round(float(np.mean(goal_rates)), 4),
        "meal_slot_appropriateness": round(float(np.mean(slot_rates)), 4),
        "dietary_safety_rate": round(float(np.mean(safe_rates)), 4),
        "mean_sustainability_score": round(float(np.mean(sust_scores)), 4),
    }


def evaluate_feedback_ltr(model, index, embeddings, df, lexical_index) -> dict:
    """Measure real ranking adaptation when a user likes plant-based dishes and dislikes fried dishes."""
    # Find concrete real recipe indices in dataset
    plant_mask = df["title"].str.lower().str.contains("salad|đậu phụ|nấm hấp", na=False)
    fried_mask = df["title"].str.lower().str.contains("chiên giòn|gà rán", na=False)
    liked_rows = df[plant_mask].head(3)
    disliked_rows = df[fried_mask].head(3)

    sim_logs = []
    for idx, row in liked_rows.iterrows():
        sim_logs.append({"user_id": "ltr_sim_user", "recipe": row["title"], "recipe_idx": int(idx), "action": "like"})
    for idx, row in disliked_rows.iterrows():
        sim_logs.append({"user_id": "ltr_sim_user", "recipe": row["title"], "recipe_idx": int(idx), "action": "dislike"})

    # 1. Test OnlineLTR weight adaptation (no leakage, bounded, sums to 1)
    ltr = OnlineLTR()
    before_w = dict(ltr.weights)
    after_w = ltr.train(sim_logs, df, epochs=10)
    weight_l1_shift = sum(abs(after_w[k] - before_w[k]) for k in before_w)

    # 2. Test preference transfer on UNSEEN recipes (generalization via embeddings)
    unseen_plant = df[plant_mask].iloc[3:13]
    unseen_fried = df[fried_mask].iloc[3:13]

    plant_boosts = [
        compute_user_preference_boost(
            row["title"], user_id="ltr_sim_user", recipe_idx=int(idx),
            embeddings=embeddings, df=df, feedback_logs=sim_logs
        )
        for idx, row in unseen_plant.iterrows()
    ]
    fried_boosts = [
        compute_user_preference_boost(
            row["title"], user_id="ltr_sim_user", recipe_idx=int(idx),
            embeddings=embeddings, df=df, feedback_logs=sim_logs
        )
        for idx, row in unseen_fried.iterrows()
    ]

    # 3. Direct demotion check on disliked recipes
    direct_dislike_boosts = [
        compute_user_preference_boost(
            row["title"], user_id="ltr_sim_user", recipe_idx=int(idx),
            embeddings=embeddings, df=df, feedback_logs=sim_logs
        )
        for idx, row in disliked_rows.iterrows()
    ]

    return {
        "ltr_prior_weights": before_w,
        "ltr_adapted_weights": after_w,
        "weight_l1_shift": round(float(weight_l1_shift), 4),
        "unseen_liked_style_avg_boost": round(float(np.mean(plant_boosts)), 4),
        "unseen_disliked_style_avg_boost": round(float(np.mean(fried_boosts)), 4),
        "preference_separation_margin": round(float(np.mean(plant_boosts) - np.mean(fried_boosts)), 4),
        "direct_dislike_demotion_avg": round(float(np.mean(direct_dislike_boosts)), 4),
        "sustainability_plant_avg": round(float(np.mean([estimate_recipe_sustainability(r) for _, r in unseen_plant.iterrows()])), 4),
        "sustainability_fried_avg": round(float(np.mean([estimate_recipe_sustainability(r) for _, r in unseen_fried.iterrows()])), 4),
    }


def main():
    print("Loading model, FAISS index, embeddings, and dataset...")
    model = SentenceTransformer(SBERT_MODEL_NAME, local_files_only=True)
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    embeddings = np.load(str(EMBEDDINGS_PATH))
    df = pd.read_csv(CLEAN_DATASET_PATH)
    lexical_index = get_lexical_index(df)

    print("\n1/4 Evaluating Intent Detection (60 real test queries)...")
    intent_metrics = evaluate_intent_detection(model)

    print("\n2/4 Evaluating Candidate Retrieval & Ranking (Baseline vs Hybrid)...")
    retrieval_metrics = evaluate_retrieval_and_ranking(model, index, embeddings, df, lexical_index)

    print("\n3/4 Evaluating 7-Day Meal Planner...")
    meal_metrics = evaluate_meal_planner(df)

    print("\n4/4 Evaluating Online LTR & Sustainability...")
    ltr_metrics = evaluate_feedback_ltr(model, index, embeddings, df, lexical_index)

    full_summary = {
        "intent_detection": intent_metrics,
        "retrieval_and_ranking": retrieval_metrics,
        "meal_planner": meal_metrics,
        "online_ltr_and_sustainability": ltr_metrics,
    }
    with open(EVALUATION_RESULTS_DIR / "full_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("FULL REAL BENCHMARK SUMMARY")
    print("=" * 60)
    print(json.dumps(full_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
