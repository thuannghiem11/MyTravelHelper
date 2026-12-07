"""Logic phân tích văn bản du lịch. Không chứa code giao diện.
Model trả về list/dict của Python; ở đây ta lọc, gộp và đặt nhãn theo config.py."""
import re
import config
import models

_SENT_END = re.compile(r"(?<=[.!?])\s+|\n+")
_CONTRAST = re.compile(r"\s*,?\s*\b(?:but|however|although|though)\b\s*", re.IGNORECASE)
# "... and the queue was endless" -> tách khi 'and' đứng trước một mệnh đề mới (có chủ ngữ)
_NEW_CLAUSE = re.compile(r",?\s*\band\s+(?=(?:the|my|our|it|we|i|there|they|he|she)\b)", re.IGNORECASE)


# ------------------------- Tiền xử lý -------------------------
def split_sentences(text, split_contrast=True):
    """Tách review thành câu, rồi tách tiếp ở từ đối lập (but/however...) và ở
    'and + mệnh đề mới' để mỗi mảnh chỉ nói về một ý: 'Nice room but rude staff' -> 2 mảnh."""
    parts = [p.strip() for p in _SENT_END.split(text) if p.strip()]
    if split_contrast:
        pieces = []
        for p in parts:
            for c in _CONTRAST.split(p):
                pieces += [x.strip(" ,;") for x in _NEW_CLAUSE.split(c)]
        parts = pieces
    return [p for p in parts if len(p) >= 3]


# ------------------------- Các hàm model đơn lẻ -------------------------
def get_sentiment(text):
    """-> {'label': 'positive'|'negative'|'neutral', 'score': float, 'uncertain': bool}
    label luôn là nhãn model chọn; uncertain=True nếu điểm < SENTIMENT_CONFIDENCE (UI nên hiện dấu '?')."""
    r = models.get_sentiment()(text, truncation=True)[0]
    score = float(r["score"])
    return {"label": r["label"].lower(), "score": score,
            "uncertain": score < config.SENTIMENT_CONFIDENCE}


def get_entities(text):
    """-> [{'text','type','score'}]"""
    return [
        {"text": e["word"], "type": e["entity_group"], "score": float(e["score"])}
        for e in models.get_ner()(text)
    ]


def classify(text, labels, template, multi_label=False):
    """Zero-shot. -> list[(label, score)] sắp theo điểm giảm dần."""
    r = models.get_zeroshot()(
        text, candidate_labels=list(labels),
        hypothesis_template=template, multi_label=multi_label,
    )
    return [(l, float(s)) for l, s in zip(r["labels"], r["scores"])]


# ------------------------- Các tác vụ dựa trên zero-shot -------------------------
def detect_place_type(text):
    """-> (loại địa điểm, điểm)"""
    return classify(text, config.PLACE_TYPES, config.TEMPLATE_PLACE)[0]


def detect_intent(text):
    """-> (intent_key, điểm, bảng xếp hạng)"""
    inv = {v: k for k, v in config.INTENTS.items()}
    ranking = [(inv[l], s) for l, s in
               classify(text, config.INTENTS.values(), config.TEMPLATE_INTENT)]
    return ranking[0][0], ranking[0][1], ranking


def detect_topics(text):
    """-> list[(topic, điểm)] chỉ giữ topic đạt ngưỡng"""
    ranked = classify(text, config.TOPICS, config.TEMPLATE_TOPIC, multi_label=True)
    return [(l, s) for l, s in ranked if s >= config.TOPIC_THRESHOLD]


def analyze_aspects(text, place_type):
    """Aspect-based sentiment: tách mảnh -> gán aspect -> sentiment -> gộp theo aspect.
    -> (rows, summary)
       rows:    mỗi mảnh một dòng {'text','aspect' (None nếu không rõ),'aspect_score','sentiment'}
       summary: {aspect: {'positive': n, 'negative': n, 'neutral': n}}"""
    aspects = config.ASPECTS[place_type]
    desc = [config.ASPECT_DESC.get(x, x) for x in aspects]
    back = dict(zip(desc, aspects))                      # mô tả -> tên aspect
    rows, summary = [], {}
    for piece in split_sentences(text):
        label, a_score = classify(piece, desc, config.TEMPLATE_ASPECT)[0]
        aspect = back[label]
        if a_score < config.ASPECT_THRESHOLD:
            rows.append({"text": piece, "aspect": None, "aspect_score": a_score,
                         "sentiment": get_sentiment(piece)})
            continue
        sent = get_sentiment(piece)
        rows.append({"text": piece, "aspect": aspect, "aspect_score": a_score, "sentiment": sent})
        counts = summary.setdefault(aspect, {"positive": 0, "negative": 0, "neutral": 0})
        counts[sent["label"]] += 1
    return rows, summary


# ------------------------- Hai chế độ của ứng dụng -------------------------
def overall_from_rows(rows, fallback):
    """Sentiment tổng hợp từ từng mảnh câu (kể cả mảnh chưa gán được aspect).
    Với review vừa khen vừa chê, sentiment trên cả đoạn không đáng tin; gộp theo mảnh thì tốt hơn."""
    labels = [r["sentiment"]["label"] for r in rows if r["sentiment"]]
    pos, neg = labels.count("positive"), labels.count("negative")
    if pos and neg:
        label = "mixed"
    elif pos:
        label = "positive"
    elif neg:
        label = "negative"
    else:
        return fallback
    return {"label": label, "positive_pieces": pos, "negative_pieces": neg}


def analyze_review(text, place_type=None):
    """place_type=None -> tự nhận diện."""
    detected = None
    if place_type is None:
        place_type, score = detect_place_type(text)
        detected = score
    rows, summary = analyze_aspects(text, place_type)
    sentiment_text = get_sentiment(text)
    return {
        "place_type": place_type,
        "place_type_score": detected,        # None nếu người dùng tự chọn
        "sentiment": overall_from_rows(rows, sentiment_text),
        "sentiment_text": sentiment_text,    # kết quả model trên cả đoạn (tham khảo)
        "aspect_rows": rows,
        "aspect_summary": summary,
        "topics": detect_topics(text),
    }


def analyze_request(text):
    intent, score, ranking = detect_intent(text)
    return {
        "intent": intent, "intent_score": score, "intent_ranking": ranking,
        "entities": get_entities(text),
    }