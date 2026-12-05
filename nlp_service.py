import re
from typing import Dict, List, Optional

from transformers import pipeline

# 3 lightweight multilingual Hugging Face models (CPU-friendly for local & Streamlit Cloud)
SENTIMENT_MODEL_ID = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
ZERO_SHOT_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER_MODEL_ID = "Davlan/distilbert-base-multilingual-cased-ner-hrl"

DEFAULT_ASPECTS = {
    "Price (Giá cả)": "price and cost",
    "Service (Dịch vụ)": "staff and service",
    "Rooms (Phòng ốc)": "hotel room and cleanliness",
    "Food (Ẩm thực)": "food and breakfast",
    "Location (Vị trí)": "location and view",
}

DEFAULT_TOPICS = [
    "Khách sạn & Phòng ở (Hotel & Rooms)",
    "Ẩm thực & Nhà hàng (Food & Dining)",
    "Giá cả & Chi phí (Price & Value)",
    "Dịch vụ & Nhân viên (Service & Staff)",
    "Điểm tham quan & Cảnh đẹp (Attractions & Scenery)",
    "Di chuyển & Vị trí (Transport & Location)",
    "Vệ sinh & Tiện nghi (Cleanliness & Facilities)",
]

DEFAULT_INTENTS = [
    "Đặt phòng khách sạn / lưu trú (Hotel Booking)",
    "Lập lịch trình tham quan (Itinerary Planning)",
    "Gợi ý quán ăn / ẩm thực (Food Recommendation)",
    "Hỏi về chi phí & ngân sách (Budget Inquiry)",
    "Tìm phương tiện / vé di chuyển (Transportation & Flights)",
    "Hỏi thông tin điểm đến / thời tiết (Destination Info)",
]


# ========================
# 1. Model Loaders (CPU)
# ========================
def load_sentiment_pipeline():
    return pipeline("sentiment-analysis", model=SENTIMENT_MODEL_ID, device=-1)


def load_zero_shot_pipeline():
    return pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL_ID, device=-1)


def load_ner_pipeline():
    return pipeline(
        "ner",
        model=NER_MODEL_ID,
        aggregation_strategy="simple",
        device=-1,
    )


# ========================
# 2. Helper Utilities
# ========================
def split_clauses(text: str) -> List[str]:
    """Tách bài đánh giá thành các mệnh đề đơn để phân tích cảm xúc theo từng khía cạnh."""
    pattern = r"[.!?;,\n]+|\b(?:nhưng mà|nhưng|tuy nhiên|còn|và|but|however|although|while|and)\b"
    raw_parts = re.split(pattern, text, flags=re.IGNORECASE)
    clauses = [part.strip(" -–—:") for part in raw_parts if len(part.strip()) >= 4]
    return clauses if clauses else [text.strip()]


def extract_travel_regex_entities(text: str) -> List[Dict]:
    """Trích xuất thêm các thực thể đặc thù du lịch (thời lượng, ngân sách, số khách, ngày tháng)."""
    patterns = [
        ("DURATION", r"\b\d+\s*(?:ngày\s*\d+\s*đêm|ngày|đêm|tuần|days?\s*\d*\s*nights?|days?|nights?|weeks?)\b"),
        ("BUDGET", r"\b\d+(?:[.,]\d+)?\s*(?:triệu|tr|nghìn|ngàn|k|vnd|vnđ|đồng|usd|\$)\b|\$\s*\d+(?:[.,]\d+)?"),
        ("GUESTS", r"\b\d+\s*(?:người lớn|trẻ em|người|khách|phòng|adults?|guests?|people|rooms?)\b"),
        ("DATE", r"\b(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|tháng\s*\d{1,2}|cuối tuần này|tuần sau|next week|next month)\b"),
    ]
    found = []
    seen = set()
    for ent_type, pat in patterns:
        for match in re.finditer(pat, text, flags=re.IGNORECASE):
            val = match.group(0).strip()
            key = (ent_type, val.lower())
            if key not in seen:
                seen.add(key)
                found.append({
                    "entity": val,
                    "type": ent_type,
                    "score": 1.0,
                    "source": "Regex Rule",
                })
    return found


# ========================
# 3. Advanced Feature 1: Sentiment & Aspect-Based Sentiment Analysis
# ========================
def analyze_review_sentiment(
    text: str,
    sentiment_pipe,
    zero_shot_pipe,
    aspects: Optional[Dict[str, str]] = None,
    aspect_threshold: float = 0.45,
) -> Dict:
    """Phân tích cảm xúc tổng thể và cảm xúc theo từng khía cạnh (ABSA)."""
    all_scores = sentiment_pipe(text, top_k=None, truncation=True)
    # Normalize output shape across transformers versions
    if isinstance(all_scores, list) and all_scores and isinstance(all_scores[0], list):
        all_scores = all_scores[0]
    all_scores = sorted(all_scores, key=lambda x: x["score"], reverse=True)
    overall = {
        "label": all_scores[0]["label"],
        "score": round(float(all_scores[0]["score"]), 4),
        "distribution": {item["label"]: round(float(item["score"]), 4) for item in all_scores},
    }

    target_aspects = aspects or DEFAULT_ASPECTS
    aspect_keys = list(target_aspects.keys())
    aspect_descriptions = list(target_aspects.values())
    desc_to_key = {v: k for k, v in target_aspects.items()}

    clauses = split_clauses(text)
    matched_clauses: Dict[str, List[str]] = {k: [] for k in aspect_keys}

    for clause in clauses:
        zs = zero_shot_pipe(
            clause,
            candidate_labels=aspect_descriptions,
            multi_label=False,
        )
        top_desc = zs["labels"][0]
        top_score = float(zs["scores"][0])
        if top_score >= aspect_threshold:
            matched_clauses[desc_to_key[top_desc]].append(clause)

    aspect_results = []
    for aspect_name in aspect_keys:
        snippets = matched_clauses[aspect_name]
        if not snippets:
            aspect_results.append({
                "aspect": aspect_name,
                "mentioned": False,
                "sentiment": "Not mentioned",
                "confidence": 0.0,
                "evidence": "—",
            })
        else:
            combined_snippet = ". ".join(snippets)
            sent_zs = zero_shot_pipe(
                combined_snippet,
                candidate_labels=["positive", "negative", "neutral"],
                multi_label=False,
            )
            aspect_results.append({
                "aspect": aspect_name,
                "mentioned": True,
                "sentiment": sent_zs["labels"][0],
                "confidence": round(float(sent_zs["scores"][0]), 4),
                "evidence": combined_snippet,
            })

    return {
        "overall": overall,
        "aspects": aspect_results,
        "clauses": clauses,
    }


# ========================
# 4. Advanced Feature 2: Intent Classification & Entity Extraction
# ========================
def analyze_user_request(
    text: str,
    zero_shot_pipe,
    ner_pipe,
    candidate_intents: Optional[List[str]] = None,
    ner_min_score: float = 0.50,
) -> Dict:
    """Phân loại ý định và trích xuất thực thể từ yêu cầu du lịch của người dùng."""
    intents = candidate_intents or DEFAULT_INTENTS
    intent_out = zero_shot_pipe(text, candidate_labels=intents, multi_label=False)
    ranked_intents = [
        {"intent": lbl, "score": round(float(sc), 4)}
        for lbl, sc in zip(intent_out["labels"], intent_out["scores"])
    ]

    # 1. NER model entities
    raw_entities = ner_pipe(text)
    entities = []
    seen = set()
    for ent in raw_entities:
        word = ent["word"].replace("##", "").strip()
        ent_type = ent.get("entity_group", ent.get("entity", "MISC"))
        score = float(ent["score"])
        if len(word) < 2 or score < ner_min_score:
            continue
        key = (ent_type, word.lower())
        if key not in seen:
            seen.add(key)
            entities.append({
                "entity": word,
                "type": ent_type,
                "score": round(score, 4),
                "source": "NER Model",
            })

    # 2. Travel-specific regex entities (duration, budget, guests, dates)
    for reg_ent in extract_travel_regex_entities(text):
        key = (reg_ent["type"], reg_ent["entity"].lower())
        if key not in seen:
            seen.add(key)
            entities.append(reg_ent)

    return {
        "top_intent": ranked_intents[0] if ranked_intents else None,
        "all_intents": ranked_intents,
        "entities": entities,
    }


# ========================
# 5. Advanced Feature 3: Topic Detection in Travel Reviews
# ========================
def detect_review_topics(
    text: str,
    zero_shot_pipe,
    candidate_topics: Optional[List[str]] = None,
    threshold: float = 0.50,
) -> Dict:
    """Phát hiện các chủ đề được nhắc đến trong bài đánh giá du lịch."""
    topics = candidate_topics or DEFAULT_TOPICS
    out = zero_shot_pipe(text, candidate_labels=topics, multi_label=True)
    all_topics = [
        {
            "topic": lbl,
            "score": round(float(sc), 4),
            "detected": float(sc) >= threshold,
        }
        for lbl, sc in zip(out["labels"], out["scores"])
    ]
    detected = [t for t in all_topics if t["detected"]]
    return {
        "detected_topics": detected,
        "all_topics": all_topics,
    }


if __name__ == "__main__":
    print("Loading pipelines for quick verification...")
    s_pipe = load_sentiment_pipeline()
    z_pipe = load_zero_shot_pipeline()
    n_pipe = load_ner_pipeline()

    sample_review = (
        "Khách sạn gần biển rất tiện, phòng sạch đẹp và nhân viên cực kỳ nhiệt tình, "
        "nhưng giá phòng hơi đắt và đồ ăn sáng không đa dạng."
    )
    print("\n--- TEST 1: Sentiment & ABSA ---")
    absa = analyze_review_sentiment(sample_review, s_pipe, z_pipe)
    print("Overall:", absa["overall"])
    for a in absa["aspects"]:
        print(f"  {a['aspect']:<22} -> {a['sentiment']:<14} ({a['confidence']}) | {a['evidence']}")

    print("\n--- TEST 2: Topic Detection ---")
    topics = detect_review_topics(sample_review, z_pipe)
    for t in topics["detected_topics"]:
        print(f"  [Detected] {t['topic']} ({t['score']})")

    sample_request = "Tôi muốn lập lịch trình đi Đà Nẵng 3 ngày 2 đêm cho 2 người, ở Vinpearl, ngân sách 6 triệu vào tháng 12."
    print("\n--- TEST 3: Intent & Entity Extraction ---")
    req = analyze_user_request(sample_request, z_pipe, n_pipe)
    print("Top Intent:", req["top_intent"])
    for e in req["entities"]:
        print(f"  {e['entity']:<20} | {e['type']:<10} | {e['source']} ({e['score']})")