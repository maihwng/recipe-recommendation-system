"""Explainable AI (XAI) module generating transparent Vietnamese justifications."""

import pandas as pd

from src.sustainability_ltr import sustainability_tier


GOAL_LABELS_VI = {
    "weight_loss": "giảm cân",
    "weight_gain": "tăng cân / tăng cơ",
    "healthy": "ăn uống lành mạnh",
}


def explain_recipe(breakdown: dict, effective_goal: str = "healthy") -> list[str]:
    explanations = [
        f"Độ tương đồng ngữ nghĩa (SBERT Cosine): {breakdown['similarity']:.2f}",
        f"Độ khớp từ khóa (TF-IDF / từ khóa trực tiếp): {breakdown.get('keyword', 0):.2f} (tên món: {breakdown.get('title_keyword', 0):.2f})",
        f"Phù hợp mục tiêu ({GOAL_LABELS_VI.get(effective_goal, effective_goal)}): {breakdown['goal']:.2f}",
        f"Khớp nguyên liệu yêu cầu: {breakdown['ingredient']:.2f}",
        f"Khớp ẩm thực yêu thích: {breakdown['cuisine']:.2f}",
        f"Độ bền vững môi trường: {breakdown.get('sustainability', 0.5):.2f} ({sustainability_tier(breakdown.get('sustainability', 0.5))})",
        f"Độ phổ biến cộng đồng: {breakdown['popularity']:.2f}",
    ]

    fb = breakdown.get("feedback_boost", 0.0)
    if fb > 0.01:
        explanations.append(f"Được ưu tiên (+{fb:.2f}) dựa trên lịch sử món bạn đã thích.")
    elif fb < -0.01:
        explanations.append(f"Bị giảm thứ hạng ({fb:.2f}) do tương đồng với món bạn không thích.")

    # Natural summary sentence
    highlights = []
    if breakdown.get("title_keyword", 0) >= 0.5:
        highlights.append("tên món khớp trực tiếp với từ khóa tìm kiếm")
    if breakdown.get("similarity", 0) >= 0.65:
        highlights.append("rất sát ngữ nghĩa với nhu cầu của bạn")
    if breakdown.get("goal", 0) >= 0.8:
        highlights.append(f"rất phù hợp mục tiêu {GOAL_LABELS_VI.get(effective_goal, effective_goal)}")
    if breakdown.get("sustainability", 0) >= 0.78:
        highlights.append("nguyên liệu thân thiện môi trường")

    if highlights:
        explanations.append("Tóm tắt: Món này nổi bật vì " + ", ".join(highlights) + ".")

    return explanations


def explain_ranked_list(scored_list: list[dict], top_k: int = 10) -> list[dict]:
    results = []

    for item in scored_list[:top_k]:
        recipe = item["recipe"]
        breakdown = item["breakdown"]
        effective_goal = item.get("effective_goal", "healthy")

        likes_val = recipe.get("likes", 0)
        likes_int = int(likes_val) if pd.notna(likes_val) else 0

        results.append({
            "recipe_idx": recipe.get("recipe_idx"),
            "title": str(recipe.get("title", "")),
            "url": str(recipe.get("url", "")),
            "image_url": str(recipe.get("image_url", "")),
            "ingredients": str(recipe.get("ingredients", "")),
            "instructions": str(recipe.get("instructions", "")),
            "likes": likes_int,
            "score": item["score"],
            "search_score": item.get("search_score", 0.0),
            "personal_score": item.get("personal_score", 0.0),
            "relevance_score": item.get("relevance_score", 0.0),
            "effective_goal": effective_goal,
            "retrieval_source": recipe.get("retrieval_source", "hybrid"),
            "explanation": explain_recipe(breakdown, effective_goal),
            "breakdown": breakdown,
        })

    return results
