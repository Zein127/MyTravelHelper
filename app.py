import pandas as pd
import streamlit as st

from nlp_service import (
    DEFAULT_ASPECTS,
    DEFAULT_INTENTS,
    DEFAULT_TOPICS,
    NER_MODEL_ID,
    SENTIMENT_MODEL_ID,
    ZERO_SHOT_MODEL_ID,
    analyze_review_sentiment,
    analyze_user_request,
    detect_review_topics,
    load_ner_pipeline,
    load_sentiment_pipeline,
    load_zero_shot_pipeline,
)

st.set_page_config(
    page_title="MyTravelHelper — AI Travel Text Analyzer",
    page_icon="✈️",
    layout="wide",
)


# ========================
# Cached Model Loaders (@st.cache_resource)
# ========================
@st.cache_resource(show_spinner="Đang nạp model Sentiment Analysis (chỉ 1 lần)...")
def get_sentiment_model():
    return load_sentiment_pipeline()


@st.cache_resource(show_spinner="Đang nạp model Zero-Shot Classification (chỉ 1 lần)...")
def get_zero_shot_model():
    return load_zero_shot_pipeline()


@st.cache_resource(show_spinner="Đang nạp model NER (chỉ 1 lần)...")
def get_ner_model():
    return load_ner_pipeline()


def sentiment_badge(label: str) -> str:
    low = label.lower()
    if low == "positive":
        return "🟢 Positive (Tích cực)"
    if low == "negative":
        return "🔴 Negative (Tiêu cực)"
    if low == "neutral":
        return "🟡 Neutral (Trung tính)"
    return "⚪ Không đề cập"


# ========================
# Sidebar: Model Info & Settings
# ========================
with st.sidebar:
    st.title("✈️ MyTravelHelper")
    st.caption("Trợ lý phân tích văn bản du lịch chạy cục bộ bằng Hugging Face Transformers (CPU).")

    st.divider()
    st.subheader("⚙️ Tùy chỉnh ngưỡng dự đoán")
    aspect_threshold = st.slider(
        "Ngưỡng phát hiện khía cạnh (ABSA):",
        min_value=0.20,
        max_value=0.80,
        value=0.45,
        step=0.05,
    )
    topic_threshold = st.slider(
        "Ngưỡng phát hiện chủ đề (Topic):",
        min_value=0.20,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )

    st.divider()
    st.subheader("🤖 Các model đang sử dụng")
    st.markdown(
        f"- **Sentiment:** `{SENTIMENT_MODEL_ID}`\n"
        f"- **Zero-Shot (ABSA, Topic, Intent):** `{ZERO_SHOT_MODEL_ID}`\n"
        f"- **NER:** `{NER_MODEL_ID}`"
    )


# ========================
# Main Header & Tabs
# ========================
st.title("✈️ MyTravelHelper — Phân tích Văn bản Du lịch")

tab_review, tab_request = st.tabs([
    "📝 Phân tích Đánh giá (Sentiment, ABSA & Topics)",
    "🧭 Phân tích Yêu cầu (Intent & Entities)",
])


# ========================
# TAB 1: Travel Review Analysis (Advanced 1 & 3)
# ========================
with tab_review:
    st.subheader("Phân tích cảm xúc theo khía cạnh & Phát hiện chủ đề")

    if "review_text" not in st.session_state:
        st.session_state.review_text = (
            "Khách sạn gần biển rất tiện, phòng sạch đẹp và nhân viên cực kỳ nhiệt tình, "
            "nhưng giá phòng hơi đắt và đồ ăn sáng không đa dạng."
        )

    c_s1, c_s2, _ = st.columns([1.2, 1.2, 2])
    if c_s1.button("📌 Mẫu tiếng Việt", use_container_width=True):
        st.session_state.review_text = (
            "Khách sạn gần biển rất tiện, phòng sạch đẹp và nhân viên cực kỳ nhiệt tình, "
            "nhưng giá phòng hơi đắt và đồ ăn sáng không đa dạng."
        )
        st.rerun()
    if c_s2.button("📌 Mẫu tiếng Anh", use_container_width=True):
        st.session_state.review_text = (
            "The hotel location is amazing and the rooms are spotless, "
            "but the check-in service was very slow and the buffet breakfast was overpriced."
        )
        st.rerun()

    review_input = st.text_area(
        "Nhập bài đánh giá du lịch (Travel Review):",
        key="review_text",
        height=120,
    )

    with st.expander("➕ Tùy chỉnh danh sách chủ đề (Topic Detection)"):
        custom_topics_raw = st.text_input(
            "Thêm chủ đề mới (ngăn cách bởi dấu phẩy, tùy chọn):",
            placeholder="Ví dụ: Hồ bơi, An ninh, Wifi",
        )

    if st.button("🔍 Phân tích đánh giá", type="primary", use_container_width=True):
        if not review_input.strip():
            st.warning("Vui lòng nhập nội dung bài đánh giá.")
        else:
            s_pipe = get_sentiment_model()
            z_pipe = get_zero_shot_model()

            extra_topics = [t.strip() for t in custom_topics_raw.split(",") if t.strip()]
            candidate_topics = DEFAULT_TOPICS + extra_topics

            with st.spinner("Đang phân tích cảm xúc, khía cạnh và chủ đề..."):
                sent_result = analyze_review_sentiment(
                    review_input.strip(),
                    s_pipe,
                    z_pipe,
                    aspects=DEFAULT_ASPECTS,
                    aspect_threshold=aspect_threshold,
                )
                topic_result = detect_review_topics(
                    review_input.strip(),
                    z_pipe,
                    candidate_topics=candidate_topics,
                    threshold=topic_threshold,
                )

            # 1. Overall Sentiment
            st.markdown("### 1. Cảm xúc tổng thể (Overall Sentiment)")
            overall = sent_result["overall"]
            col_ov1, col_ov2 = st.columns([1, 2])
            with col_ov1:
                st.metric("Kết luận", sentiment_badge(overall["label"]))
                st.metric("Độ tin cậy", f"{overall['score'] * 100:.1f}%")
            with col_ov2:
                dist_df = pd.DataFrame(
                    [{"Nhãn": k.capitalize(), "Xác suất": v} for k, v in overall["distribution"].items()]
                ).set_index("Nhãn")
                st.bar_chart(dist_df, horizontal=True)

            st.divider()

            # 2. Aspect-Based Sentiment Analysis (ABSA)
            st.markdown("### 2. Phân tích cảm xúc theo khía cạnh (Aspect-Based Sentiment)")
            absa_rows = []
            for item in sent_result["aspects"]:
                absa_rows.append({
                    "Khía cạnh (Aspect)": item["aspect"],
                    "Cảm xúc": sentiment_badge(item["sentiment"]),
                    "Độ tin cậy": f"{item['confidence'] * 100:.1f}%" if item["mentioned"] else "—",
                    "Trích dẫn bằng chứng": item["evidence"],
                })
            st.dataframe(pd.DataFrame(absa_rows), use_container_width=True, hide_index=True)

            st.divider()

            # 3. Topic Detection
            st.markdown("### 3. Chủ đề được nhắc đến (Topic Detection)")
            detected = topic_result["detected_topics"]
            if detected:
                st.success(
                    f"Phát hiện **{len(detected)}** chủ đề chính (ngưỡng ≥ {topic_threshold:.2f}): "
                    + ", ".join(f"**{t['topic']}**" for t in detected)
                )
            else:
                st.info("Không có chủ đề nào vượt ngưỡng hiện tại. Bạn có thể giảm ngưỡng ở thanh bên trái.")

            for t in topic_result["all_topics"]:
                c_lbl, c_bar = st.columns([2, 3])
                prefix = "✅ " if t["detected"] else "▫️ "
                c_lbl.write(f"{prefix}{t['topic']}")
                c_bar.progress(min(max(t["score"], 0.0), 1.0), text=f"{t['score'] * 100:.1f}%")


# ========================
# TAB 2: User Request Analysis (Advanced 2)
# ========================
with tab_request:
    st.subheader("Phân loại ý định & Trích xuất thực thể từ yêu cầu du lịch")

    if "request_text" not in st.session_state:
        st.session_state.request_text = (
            "Tôi muốn lập lịch trình đi Đà Nẵng 3 ngày 2 đêm cho 2 người, ở Vinpearl, ngân sách 6 triệu vào tháng 12."
        )

    c_r1, c_r2, _ = st.columns([1.2, 1.2, 2])
    if c_r1.button("📌 Yêu cầu tiếng Việt", use_container_width=True):
        st.session_state.request_text = (
            "Tôi muốn lập lịch trình đi Đà Nẵng 3 ngày 2 đêm cho 2 người, ở Vinpearl, ngân sách 6 triệu vào tháng 12."
        )
        st.rerun()
    if c_r2.button("📌 Yêu cầu tiếng Anh", use_container_width=True):
        st.session_state.request_text = (
            "Please help Sarah book a room at Hilton Tokyo for 4 days 3 nights with a budget of $800 next week."
        )
        st.rerun()

    request_input = st.text_area(
        "Nhập yêu cầu du lịch của người dùng (User Request):",
        key="request_text",
        height=110,
    )

    if st.button("🚀 Phân tích yêu cầu", type="primary", use_container_width=True):
        if not request_input.strip():
            st.warning("Vui lòng nhập yêu cầu du lịch.")
        else:
            z_pipe = get_zero_shot_model()
            n_pipe = get_ner_model()

            with st.spinner("Đang phân loại ý định và trích xuất thực thể..."):
                req_result = analyze_user_request(
                    request_input.strip(),
                    z_pipe,
                    n_pipe,
                    candidate_intents=DEFAULT_INTENTS,
                )

            # 1. Intent Classification
            st.markdown("### 1. Phân loại ý định (Intent Classification)")
            top_intent = req_result["top_intent"]
            if top_intent:
                st.success(
                    f"**Ý định chính:** {top_intent['intent']} — Độ tin cậy: **{top_intent['score'] * 100:.1f}%**"
                )

            intent_df = pd.DataFrame(req_result["all_intents"]).rename(
                columns={"intent": "Ý định (Intent)", "score": "Điểm tin cậy"}
            )
            st.dataframe(intent_df, use_container_width=True, hide_index=True)

            st.divider()

            # 2. Entity Extraction
            st.markdown("### 2. Thực thể trích xuất được (Entity Extraction)")
            entities = req_result["entities"]
            if not entities:
                st.info("Không tìm thấy thực thể nổi bật nào trong câu yêu cầu.")
            else:
                ent_df = pd.DataFrame(entities).rename(
                    columns={
                        "entity": "Thực thể (Entity)",
                        "type": "Loại (Type)",
                        "score": "Độ tin cậy",
                        "source": "Nguồn trích xuất",
                    }
                )
                st.dataframe(ent_df, use_container_width=True, hide_index=True)