# AI Nutrition & Recipe Recommender System

Hệ thống gợi ý món ăn, lập thực đơn tuần và đánh giá độ bền vững môi trường cho ẩm thực Việt Nam (15.009 công thức Cookpad), kết hợp **Hybrid Retrieval (Vietnamese-SBERT + FAISS + TF-IDF)**, **Intent Detection có xử lý phủ định**, **Explainable AI (XAI)** và **Online Learning-to-Rank (LTR)**.

---

## Cấu trúc thư mục

```text
Code_BTL_Project/
├── app.py                              # Giao diện Streamlit chính
├── requirements.txt                    # Thư viện cần thiết
├── README.md                           # Tài liệu dự án & kết quả benchmark
├── src/                                # Các module cốt lõi
│   ├── config.py                       # Cấu hình đường dẫn, chuẩn hóa Unicode NFC, nhận diện ẩm thực
│   ├── user_profile.py                 # Quản lý hồ sơ người dùng, BMI chuẩn VN, BMR/TDEE & calo mục tiêu
│   ├── intent_detection.py             # Hybrid Intent Detection (Negation + Rule + SBERT LogisticRegression)
│   ├── candidate_search.py             # Hybrid Retrieval (FAISS Cosine + TF-IDF RRF) + Hard Filter đồ kiêng
│   ├── ranking_engine.py               # Xếp hạng đa tiêu chí + tích hợp Online LTR & Feedback Boost
│   ├── explainable_ai.py               # Giải thích minh bạch điểm số gợi ý (XAI)
│   ├── meal_planning.py                # Lập thực đơn 7 ngày phân bữa sáng/trưa/tối, không trùng món
│   └── sustainability_ltr.py           # Chấm điểm bền vững theo nguyên liệu + Online LTR & Rocchio Preference
├── evaluation/                         # Bộ đánh giá thực nghiệm tái lập được
│   ├── intent_benchmark.json           # 60 truy vấn tiếng Việt đa dạng (có phủ định, mơ hồ, phức hợp)
│   ├── evaluate_all.py                 # Script benchmark đầy đủ 4 phân hệ
│   └── results/                        # Kết quả CSV/JSON sinh ra từ chạy thực tế
├── notebooks/                          # Pipeline xử lý dữ liệu & trực quan hóa
│   ├── 01_Crawl_Cookpad_Recipes.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Recipe_Embedding.ipynb
│   ├── 04_FAISS_Index.ipynb
│   └── 05_Visualization_Dashboard.ipynb
└── data/
    ├── raw/                            # Dữ liệu gốc từ Cookpad
    ├── processed/                      # Dataset đã làm sạch & chuẩn hóa Unicode NFC (15.009 món)
    ├── artifacts/                      # FAISS IndexFlatIP & vector embedding (15009 x 768)
    ├── user_profiles/                  # Hồ sơ người dùng (.json)
    └── feedback/                       # Nhật ký phản hồi người dùng (feedback_logs.jsonl)
```

---

## Hướng dẫn chạy

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2. Chuẩn bị dữ liệu & vector artifacts
Các file dữ liệu lớn (`data/processed/clean_recipe_dataset.csv`, `data/artifacts/recipe.index`, `data/artifacts/recipe_embeddings.npy`) được loại trừ khỏi Git theo `.gitignore`. Để tạo lại từ đầu, chạy lần lượt các notebook trong thư mục `notebooks/`:
1. `notebooks/01_Crawl_Cookpad_Recipes.ipynb`
2. `notebooks/02_Data_Preprocessing.ipynb`
3. `notebooks/03_Recipe_Embedding.ipynb`
4. `notebooks/04_FAISS_Index.ipynb`

### 3. Chạy ứng dụng Streamlit
```bash
streamlit run app.py
```

### 4. Chạy bộ đánh giá (Benchmark thực tế)
```bash
python evaluation/evaluate_all.py
```

---

## Kết quả Benchmark thực tế (`evaluation/evaluate_all.py`)

### 1. Intent Detection (60 truy vấn thực tế + 6 câu ẩn ý hoàn toàn mới)
| Metric | Kết quả |
| --- | :---: |
| Overall Exact Match Accuracy | **100.0%** |
| Goal Detection Accuracy & Macro-F1 | **100.0%** |
| Ingredient / Flavor / Cooking / Meal / Negation Accuracy | **100.0%** |
| Unseen Implicit Queries (không có từ khóa mục tiêu rõ ràng) | **6/6 (100%)** |

### 2. Candidate Retrieval & Ranking (So sánh Baseline vs Hệ thống đề xuất — 20 kịch bản)
| Hệ thống | Precision@5 | Precision@10 | NDCG@10 | MRR@10 | Vi phạm đồ kiêng | Trùng tên món | Latency TB |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Dense FAISS Only | 0.750 | 0.725 | 0.593 | 0.825 | 9.5% | 2.0% | 29.6 ms |
| Baseline 2: Lexical TF-IDF Only | 0.720 | 0.710 | 0.600 | 0.835 | 11.0% | 7.0% | 4.1 ms |
| **Hybrid + Personalized + Hard Filter** | **1.000** | **1.000** | **0.955** | **1.000** | **0.0%** | **0.0%** | **~140 ms** |

### 3. Meal Planner (7 ngày × 3 bữa trên 3 mục tiêu + đồ kiêng)
* **Độ đa dạng món ăn (21/21 món không lặp):** `100%`
* **Độ đa dạng nguồn đạm trong ngày:** `100%`
* **Tỷ lệ phù hợp mục tiêu & khung bữa sáng/trưa/tối:** `100%`
* **An toàn đồ kiêng ăn:** `100%`
* **Điểm bền vững trung bình theo nguyên liệu:** `0.85 / 1.00`

### 4. Online LTR & Sustainability
* **Sustainability phân biệt rõ nhóm nguyên liệu:** Món thực vật trung bình `0.90` vs món chiên/thịt trung bình `0.63`.
* **Phản hồi người dùng lan truyền sang món chưa từng thấy (Rocchio Embedding Transfer):** Món tương đồng phong cách đã thích được cộng điểm dương (`+0.016`), món tương đồng phong cách không thích bị giảm điểm (`-0.043`), món bị bấm `Không thích` trực tiếp bị hạ mạnh (`-0.238`).
