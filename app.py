"""Streamlit web application for the AI Nutrition & Recipe Recommender System."""

import re

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from src.candidate_search import candidate_search, get_lexical_index
from src.config import (
    CLEAN_DATASET_PATH,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    GOAL_DISPLAY_LABELS,
    SBERT_MODEL_NAME,
    USER_PROFILES_DIR,
)
from src.explainable_ai import explain_ranked_list
from src.intent_detection import analyze_query
from src.meal_planning import generate_week_plan
from src.ranking_engine import ranking_engine
from src.sustainability_ltr import (
    analyze_meal_plan,
    ltr_model,
    memory,
    update_model,
)
from src.user_profile import (
    create_user_profile,
    list_user_profiles,
    load_user_profile,
    save_user_profile,
)


USER_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
st.set_page_config(page_title="AI Nutrition Recommender", layout="wide")


@st.cache_resource
def load_models_and_artifacts():
    model = SentenceTransformer(SBERT_MODEL_NAME)
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    embeddings = np.load(str(EMBEDDINGS_PATH))
    return model, index, embeddings


@st.cache_data
def load_dataset():
    return pd.read_csv(CLEAN_DATASET_PATH)


@st.cache_resource
def build_lexical_index(_df):
    return get_lexical_index(_df)


def split_instruction_steps(instructions: str) -> list[str]:
    text = str(instructions or "").strip()
    if not text or text.lower() == "nan":
        return []

    if "|" in text:
        parts = text.split("|")
    else:
        parts = re.split(r"(?:\n+)|(?:\s+\d+[\.\)]\s+)", text)

    return [part.strip(" -\t\r\n") for part in parts if part.strip(" -\t\r\n")]


with st.spinner("Đang tải dữ liệu và mô hình AI..."):
    model, index, embeddings = load_models_and_artifacts()
    df = load_dataset()
    lexical_index = build_lexical_index(df)
    if memory.logs:
        update_model(df)


if "results" not in st.session_state:
    st.session_state.results = None
if "scored" not in st.session_state:
    st.session_state.scored = None
if "last_intent" not in st.session_state:
    st.session_state.last_intent = None
if "user_id" not in st.session_state:
    st.session_state.user_id = "guest"
if "meal_plan" not in st.session_state:
    st.session_state.meal_plan = None


st.title("AI Nutrition & Recipe Recommender System")
st.caption("Hybrid Retrieval (Vietnamese-SBERT + FAISS + TF-IDF) • Negation-Aware Intent Detection • Explainable Ranking • Online LTR")

# Sidebar quick profile selector
with st.sidebar:
    st.header("Tài khoản hiện tại")
    existing_users = list_user_profiles()
    if existing_users:
        default_idx = existing_users.index(st.session_state.user_id) if st.session_state.user_id in existing_users else 0
        chosen = st.selectbox("Chọn profile đã lưu", existing_users, index=default_idx)
        if chosen != st.session_state.user_id:
            st.session_state.user_id = chosen
            st.session_state.meal_plan = None
    st.write(f"Đang dùng: **`{st.session_state.user_id}`**")
    try:
        active_prof = load_user_profile(st.session_state.user_id)
        st.write(f"Mục tiêu: **{GOAL_DISPLAY_LABELS.get(active_prof['goal'], active_prof['goal'])}**")
        st.write(f"BMI: **{active_prof['features']['bmi']}** ({active_prof['features']['bmi_label']})")
        st.write(f"Mục tiêu năng lượng: **~{active_prof['features'].get('target_calories', 2000)} kcal/ngày**")
        if active_prof["dietary_restrictions"]:
            st.warning("Đang lọc kiêng: " + ", ".join(active_prof["dietary_restrictions"]))
    except Exception:
        st.info("Chưa có profile, hãy tạo ở tab User Profile.")


tab_profile, tab_recommend, tab_meal, tab_feedback = st.tabs([
    "User Profile",
    "Recommendation",
    "Meal Planner",
    "Feedback & Sustainability",
])


with tab_profile:
    st.header("Tạo / Cập nhật User Profile")

    try:
        existing_prof = load_user_profile(st.session_state.user_id)
    except Exception:
        existing_prof = {}

    user_id_input = st.text_input("Tên tài khoản", st.session_state.user_id)
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Tuổi", min_value=1, max_value=120, value=int(existing_prof.get("age", 25)))
        genders = ["Nam", "Nữ", "Khác"]
        gender_idx = genders.index(existing_prof.get("gender", "Nam")) if existing_prof.get("gender") in genders else 0
        gender = st.selectbox("Giới tính", genders, index=gender_idx)
        weight = st.number_input("Cân nặng (kg)", min_value=30.0, max_value=200.0, value=float(existing_prof.get("weight", 60.0)))
        height = st.number_input("Chiều cao (cm)", min_value=100.0, max_value=220.0, value=float(existing_prof.get("height", 165.0)))

    with col2:
        goal_keys = ["healthy", "weight_loss", "weight_gain"]
        cur_goal = existing_prof.get("goal", "healthy")
        goal_idx = goal_keys.index(cur_goal) if cur_goal in goal_keys else 0
        goal = st.selectbox(
            "Mục tiêu",
            goal_keys,
            index=goal_idx,
            format_func=lambda k: GOAL_DISPLAY_LABELS.get(k, k),
        )
        cuisines = ["việt nam", "nhật bản", "hàn quốc", "thái lan", "trung hoa", "âu mỹ", "chay"]
        cur_cuisine = existing_prof.get("preferred_cuisine", "việt nam")
        cuisine_idx = cuisines.index(cur_cuisine) if cur_cuisine in cuisines else 0
        cuisine = st.selectbox("Ẩm thực yêu thích", cuisines, index=cuisine_idx)
        diet_default = ", ".join(existing_prof.get("dietary_restrictions", []))
        diet = st.text_input("Kiêng ăn / dị ứng (cách nhau bằng dấu phẩy, hệ thống sẽ lọc tuyệt đối)", diet_default)

    if st.button("Lưu Profile", type="primary"):
        st.session_state.user_id = user_id_input.strip() or "guest"
        diet_list = [item.strip() for item in diet.split(",") if item.strip()]

        profile = create_user_profile(
            user_id=st.session_state.user_id,
            age=age,
            gender=gender,
            weight=weight,
            height=height,
            goal=goal,
            preferred_cuisine=cuisine,
            dietary_restrictions=diet_list,
        )
        save_user_profile(profile)
        st.success("Đã lưu profile!")

        m1, m2, m3 = st.columns(3)
        m1.metric("BMI", profile["features"]["bmi"], profile["features"]["bmi_label"])
        m2.metric("Cân nặng lý tưởng (kg)", profile["features"]["ideal_weight"]["ideal_weight"])
        m3.metric("Năng lượng mục tiêu", f"{profile['features']['target_calories']} kcal/ngày")


with tab_recommend:
    st.subheader("Tìm món ăn thông minh")

    query = st.text_input("Nhập món ăn / nguyên liệu / nhu cầu (hỗ trợ phủ định như 'không cay', 'không béo')", "Tôi muốn ăn gì đó healthy")

    if st.button("Gợi ý", type="primary"):
        try:
            profile = load_user_profile(st.session_state.user_id)
        except Exception:
            st.error("Profile chưa tồn tại. Vui lòng tạo profile ở tab User Profile trước.")
            st.stop()

        intent = analyze_query(query, model, user_id=st.session_state.user_id)
        candidates = candidate_search(
            user_id=st.session_state.user_id,
            intent=intent,
            model=model,
            index=index,
            df=df,
            raw_query=query,
            embeddings=embeddings,
            lexical_index=lexical_index,
            profile=profile,
        )
        top10, scored = ranking_engine(
            user_id=st.session_state.user_id,
            candidates=candidates,
            intent=intent,
            profile=profile,
            embeddings=embeddings,
            df=df,
        )
        explained = explain_ranked_list(scored, top_k=10)

        st.session_state.last_intent = intent
        st.session_state.results = top10
        st.session_state.scored = explained
        st.success(f"Đã tìm thấy {len(candidates)} ứng viên phù hợp và xếp hạng Top {len(explained)}!")

    if st.session_state.last_intent:
        it = st.session_state.last_intent
        with st.expander("Kết quả phân tích ý định (Intent Detection)", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mục tiêu dự đoán", GOAL_DISPLAY_LABELS.get(it["intent"], it["intent"]))
            c2.metric("Độ tin cậy", f"{it['confidence']:.2f}")
            c3.metric("Bữa ăn", it["meal_type"])
            c4.metric("Phương pháp", it["method"])
            if it["ingredients"]:
                st.write("**Nguyên liệu:**", ", ".join(it["ingredients"]))
            if it["cooking_methods"]:
                st.write("**Cách nấu:**", ", ".join(it["cooking_methods"]))
            if it["flavors"]:
                st.write("**Hương vị:**", ", ".join(it["flavors"]))
            if it["excluded_ingredients"] or it["excluded_flavors"]:
                st.warning(
                    "**Đã tự động loại trừ (phủ định):** "
                    + ", ".join(it["excluded_ingredients"] + it["excluded_flavors"])
                )

    if st.session_state.scored is not None:
        st.write("### Top món ăn gợi ý")

        for rank_idx, item in enumerate(st.session_state.scored[:10], start=1):
            st.markdown("---")
            col1, col2 = st.columns([1, 2])

            with col1:
                if item.get("image_url") and str(item["image_url"]) != "nan":
                    st.image(item["image_url"], use_container_width=True)
                else:
                    st.info("Không có ảnh")

            with col2:
                st.subheader(f"#{rank_idx}. {item.get('title', 'Món ăn')}")
                st.write(
                    f"**Lượt thích:** {item.get('likes', 0)}  |  "
                    f"**Nguồn tìm kiếm:** `{item.get('retrieval_source', 'hybrid')}`  |  "
                    f"**Độ bền vững:** {item['breakdown'].get('sustainability', 0.5):.2f}"
                )

                score_col1, score_col2, score_col3, score_col4 = st.columns(4)
                score_col1.metric("Điểm tổng hợp", round(item.get("score", 0), 3))
                score_col2.metric("Khớp tìm kiếm", round(item.get("search_score", 0), 3))
                score_col3.metric("Cá nhân hóa", round(item.get("personal_score", 0), 3))
                score_col4.metric("Feedback Boost", f"{item['breakdown'].get('feedback_boost', 0):+.3f}")

                with st.expander("Nguyên liệu"):
                    st.write(item.get("ingredients", "Không có thông tin nguyên liệu"))
                with st.expander("Các bước nấu"):
                    steps = split_instruction_steps(item.get("instructions", ""))
                    if steps:
                        for step_number, step in enumerate(steps, start=1):
                            st.markdown(f"**Bước {step_number}:** {step}")
                    else:
                        st.write("Không có thông tin các bước nấu")
                with st.expander("Giải thích gợi ý (XAI)"):
                    for explanation in item["explanation"]:
                        st.write(f"- {explanation}")

                st.write("**Phản hồi của bạn giúp hệ thống cá nhân hóa tốt hơn:**")
                fb_col1, fb_col2, fb_col3 = st.columns(3)
                recipe_title = item.get("title", "Unknown")
                recipe_idx = item.get("recipe_idx")
                btn_suffix = f"{rank_idx}_{recipe_idx}"

                with fb_col1:
                    if st.button("Thích", key=f"like_{btn_suffix}"):
                        memory.log(st.session_state.user_id, recipe_title, "like", recipe_idx=recipe_idx)
                        update_model(df)
                        st.success("Đã ghi nhận 'Thích' và cập nhật LTR!")
                with fb_col2:
                    if st.button("Đã xem", key=f"view_{btn_suffix}"):
                        memory.log(st.session_state.user_id, recipe_title, "view", recipe_idx=recipe_idx)
                        update_model(df)
                        st.success("Đã ghi nhận 'Đã xem'!")
                with fb_col3:
                    if st.button("Không thích", key=f"dislike_{btn_suffix}"):
                        memory.log(st.session_state.user_id, recipe_title, "dislike", recipe_idx=recipe_idx)
                        update_model(df)
                        st.warning("Đã ghi nhận 'Không thích' — hệ thống sẽ giảm ưu tiên món tương tự!")


MEAL_LABEL = {
    "breakfast": "Bữa sáng",
    "lunch": "Bữa trưa",
    "dinner": "Bữa tối",
}


with tab_meal:
    st.subheader("Gợi ý thực đơn tuần (Phân bữa sáng/trưa/tối & lọc đồ kiêng)")

    try:
        profile = load_user_profile(st.session_state.user_id)
        st.info(
            f"Thực đơn theo mục tiêu **{GOAL_DISPLAY_LABELS.get(profile['goal'], profile['goal'])}** "
            f"(~{profile['features'].get('target_calories', 2000)} kcal/ngày) "
            f"của tài khoản **{st.session_state.user_id}**."
        )
    except Exception:
        st.warning("Chưa có profile. Vui lòng tạo profile ở tab User Profile trước.")

    if st.button("Tạo thực đơn 7 ngày", type="primary"):
        try:
            plan = generate_week_plan(st.session_state.user_id, load_user_profile, df)
            st.session_state.meal_plan = plan
            st.success("Đã tạo thực đơn 7 ngày không trùng món và đa dạng đạm!")
        except Exception as exc:
            st.error(f"Lỗi tạo thực đơn: {exc}")

    if st.session_state.meal_plan is not None:
        for day in st.session_state.meal_plan:
            with st.expander(day["day"], expanded=True):
                for meal, food in day["meals"].items():
                    st.write(f"- **{MEAL_LABEL.get(meal, meal)}:** {food}")


with tab_feedback:
    st.subheader("Phân tích Sustainability & Trọng số Online LTR")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Tổng lượt Feedback đã lưu", len(memory.logs))
    with col_b:
        st.write("**Trọng số LTR hiện tại (sau chuẩn hóa L2):**")
        st.json(ltr_model.weights)

    if st.session_state.meal_plan is not None:
        result_df = analyze_meal_plan(st.session_state.meal_plan, df=df)
        st.write("### Sustainability Score theo nguyên liệu của thực đơn 7 ngày")
        st.dataframe(result_df, use_container_width=True)
        score = result_df["sustainability_score"].mean()
        st.metric("Điểm bền vững trung bình tuần", f"{score:.2f} / 1.00")
    else:
        st.info("Vui lòng tạo thực đơn ở tab Meal Planner để xem phân tích bền vững.")
