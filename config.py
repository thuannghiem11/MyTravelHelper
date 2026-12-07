"""Cấu hình chung của MyTravelHelper: model, nhãn, ngưỡng.
Mọi thứ có thể chỉnh nằm ở đây để analysis.py / app.py không phải sửa."""

# ---------- Model (kiểm tra lại trên model card trước khi dùng) ----------
# 3 nhãn negative/neutral/positive. Bản cũ (2 nhãn) bị sai với từ như "spotless":
# "distilbert-base-uncased-finetuned-sst-2-english"
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ZEROSHOT_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"  # dự phòng: "facebook/bart-large-mnli"
NER_MODEL = "dslim/bert-base-NER"

# ---------- Loại địa điểm ----------
PLACE_TYPES = ["hotel", "restaurant", "cafe", "tourist attraction"]

# ---------- Aspect theo loại địa điểm ----------
ASPECTS = {
    "hotel": ["price", "service", "room", "cleanliness", "location", "comfort"],
    "restaurant": ["food", "price", "service", "ambiance", "portion size"],
    "cafe": ["drinks", "price", "service", "ambiance", "workspace"],
    "tourist attraction": ["scenery", "crowd", "ticket price", "accessibility", "staff"],
}

# Mô tả rõ nghĩa hơn của từng aspect, đưa cho model zero-shot (từ đơn lẻ dễ bị gán nhầm,
# ví dụ "waiter" bị gán sang "food"). Aspect không có ở đây thì dùng nguyên tên.
ASPECT_DESC = {
    "price": "price and cost",
    "service": "staff and service",
    "room": "the room and its facilities",
    "cleanliness": "cleanliness",
    "location": "location",
    "comfort": "comfort of beds and furniture",
    "food": "food and dishes",
    "ambiance": "ambiance, noise and atmosphere",
    "portion size": "portion size",
    "drinks": "coffee and drinks",
    "workspace": "wifi and working space",
    "scenery": "scenery and views",
    "crowd": "crowds and queues",
    "ticket price": "ticket price",
    "accessibility": "transport and accessibility",
    "staff": "guides and staff",
}

# ---------- Intent: key dùng trong code -> nhãn đưa cho model ----------
INTENTS = {
    "find_hotel": "looking for a hotel",
    "find_restaurant": "looking for a restaurant",
    "find_cafe": "looking for a cafe",
    "find_attraction": "looking for a place to visit",
    "ask_directions": "asking for directions",
    "ask_price": "asking about prices",
}

# ---------- Topic (multi_label) ----------
TOPICS = [
    "food and drink",
    "atmosphere",
    "value for money",
    "transportation",
    "safety",
    "staff and service",
    "accommodation and rooms",
    "sightseeing and scenery",
    "cleanliness",
    "crowds and queues",
]

# ---------- Ngưỡng ----------
ASPECT_THRESHOLD = 0.5      # điểm top-1 tối thiểu để gán aspect cho một câu
TOPIC_THRESHOLD = 0.6       # điểm tối thiểu để hiển thị một topic
SENTIMENT_CONFIDENCE = 0.6  # dưới mức này -> hiển thị "mixed/neutral"

# ---------- Câu giả thuyết (hypothesis_template) cho zero-shot ----------
TEMPLATE_PLACE = "This text is about a {}."
TEMPLATE_ASPECT = "This text is about {}."
TEMPLATE_TOPIC = "This text is about {}."
TEMPLATE_INTENT = "The person is {}."