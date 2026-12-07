"""MyTravelHelper - giao diện Streamlit.  Chạy:  streamlit run app.py"""
import pandas as pd
import streamlit as st

import analysis
import config
import samples

st.set_page_config(page_title="MyTravelHelper", page_icon="🧭", layout="wide")

EMOJI = {"positive": "🟢", "negative": "🔴", "neutral": "⚪", "mixed": "🟡"}
MAX_CHARS = 2000


def pretty(key):
    return key.replace("_", " ").capitalize()


def sentiment_text(s):
    mark = "?" if s.get("uncertain") else ""
    return f"{EMOJI.get(s['label'], '')} {s['label']}{mark}"


# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.title("🧭 MyTravelHelper")
    st.write("Phân tích văn bản du lịch (tiếng Anh) về khách sạn, quán ăn, "
             "quán cà phê và điểm tham quan. Chạy hoàn toàn bằng model "
             "Hugging Face miễn phí trên CPU.")
    st.subheader("Models")
    st.markdown(f"- Sentiment: `{config.SENTIMENT_MODEL}`\n"
                f"- Zero-shot: `{config.ZEROSHOT_MODEL}`\n"
                f"- NER: `{config.NER_MODEL}`")
    st.caption("Lần phân tích đầu tiên sẽ chậm hơn vì phải nạp model.")

st.title("MyTravelHelper")
tab_review, tab_request = st.tabs(["📝 Phân tích review", "🗺️ Hiểu yêu cầu du khách"])

# ----------------------------- Tab 1: Review -----------------------------
with tab_review:
    st.write("Dán một review. App nhận diện loại địa điểm, đánh giá cảm xúc theo "
             "từng khía cạnh và tìm các chủ đề được nhắc đến.")

    example_options = {f"{p.title()} – {t[:45]}…": t for p, t in samples.REVIEWS}
    st.selectbox(
        "Thử một ví dụ", ["(tự nhập)"] + list(example_options), key="review_example",
        on_change=lambda: st.session_state.update(
            review_text=example_options.get(st.session_state.review_example, "")),
    )
    col_a, col_b = st.columns([1, 3])
    with col_a:
        place_choice = st.selectbox("Loại địa điểm", ["Auto-detect"] + config.PLACE_TYPES)
    review_text = st.text_area("Review", key="review_text", height=150,
                               placeholder="The room was spotless, but the staff were rude…")

    if st.button("Phân tích review", type="primary"):
        text = review_text.strip()
        if not text:
            st.warning("Hãy nhập nội dung review.")
        elif len(text) > MAX_CHARS:
            st.warning(f"Review quá dài (tối đa {MAX_CHARS} ký tự).")
        else:
            with st.spinner("Đang phân tích (lần đầu có thể mất vài chục giây để nạp model)…"):
                res = analysis.analyze_review(
                    text, None if place_choice == "Auto-detect" else place_choice)

            c1, c2, c3 = st.columns(3)
            pt = res["place_type"].title()
            if res["place_type_score"] is not None:
                pt += f" ({res['place_type_score']:.0%})"
            c1.metric("Loại địa điểm", pt)
            overall = res["sentiment"]
            c2.metric("Cảm xúc tổng thể", f"{EMOJI.get(overall['label'], '')} {overall['label']}")
            if "positive_pieces" in overall:
                c3.metric("Ý khen / ý chê",
                          f"{overall['positive_pieces']} / {overall['negative_pieces']}")

            st.subheader("Theo từng khía cạnh")
            if res["aspect_summary"]:
                df = pd.DataFrame(res["aspect_summary"]).T
                df.columns = [c.capitalize() for c in df.columns]
                left, right = st.columns([1, 1])
                left.dataframe(df, width="stretch")
                right.bar_chart(df[["Positive", "Negative", "Neutral"]],
                    color=["#2e7d32", "#c62828", "#9e9e9e"])
            else:
                st.info("Không xác định được khía cạnh nào đủ rõ trong review này.")

            st.subheader("Chi tiết từng ý")
            detail = pd.DataFrame([{
                "Ý trong review": r["text"],
                "Khía cạnh": r["aspect"] or "—",
                "Cảm xúc": sentiment_text(r["sentiment"]) if r["sentiment"] else "—",
            } for r in res["aspect_rows"]])
            st.dataframe(detail, width="stretch", hide_index=True)
            st.caption("Dấu ? nghĩa là model chưa chắc chắn. Khía cạnh '—' nghĩa là không đủ rõ để gán.")

            st.subheader("Chủ đề được nhắc đến")
            if res["topics"]:
                st.dataframe(pd.DataFrame(
                    [{"Chủ đề": t, "Độ tin cậy": f"{s:.0%}"} for t, s in res["topics"]]),
                    hide_index=True)
            else:
                st.write("Không có chủ đề nào vượt ngưỡng.")

# ----------------------------- Tab 2: Request -----------------------------
with tab_request:
    st.write("Nhập một yêu cầu của du khách. App nhận diện ý định và các địa danh được nhắc đến.")

    request_options = {t: t for _, t in samples.REQUESTS}
    st.selectbox(
        "Thử một ví dụ", ["(tự nhập)"] + list(request_options), key="request_example",
        on_change=lambda: st.session_state.update(
            request_text=request_options.get(st.session_state.request_example, "")),
    )
    request_text = st.text_area("Yêu cầu", key="request_text", height=100,
                                placeholder="I want to book a hotel in Da Nang next weekend.")

    if st.button("Phân tích yêu cầu", type="primary"):
        text = request_text.strip()
        if not text:
            st.warning("Hãy nhập yêu cầu.")
        elif len(text) > MAX_CHARS:
            st.warning(f"Yêu cầu quá dài (tối đa {MAX_CHARS} ký tự).")
        else:
            with st.spinner("Đang phân tích…"):
                res = analysis.analyze_request(text)

            c1, c2 = st.columns(2)
            c1.metric("Ý định", pretty(res["intent"]))
            c2.metric("Độ tin cậy", f"{res['intent_score']:.0%}")
            if res["intent_score"] < 0.5:
                st.caption("Độ tin cậy thấp: yêu cầu có thể mơ hồ hoặc thuộc nhiều ý định.")

            st.subheader("Xếp hạng ý định")
            rank = pd.DataFrame(res["intent_ranking"], columns=["Intent", "Score"])
            rank["Intent"] = rank["Intent"].map(pretty)
            st.bar_chart(rank.set_index("Intent"))

            st.subheader("Thực thể (địa danh, tên riêng)")
            if res["entities"]:
                ents = pd.DataFrame(res["entities"])
                ents.columns = ["Văn bản", "Loại", "Độ tin cậy"]
                ents["Độ tin cậy"] = ents["Độ tin cậy"].map(lambda x: f"{x:.0%}")
                st.dataframe(ents, hide_index=True, width="stretch")
                st.caption("LOC: địa điểm · ORG: tổ chức/tên cơ sở · PER: người · MISC: khác")
            else:
                st.write("Không tìm thấy thực thể nào.")