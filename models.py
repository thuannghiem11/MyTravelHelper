"""Nạp 3 pipeline Hugging Face đúng một lần.
Trong Streamlit dùng @st.cache_resource; ngoài Streamlit (notebook, test) dùng lru_cache."""
import functools
import config

try:
    import streamlit as st
    _cache = st.cache_resource(show_spinner=False)
except ImportError:                      # chạy không có streamlit
    _cache = functools.lru_cache(maxsize=None)


@_cache
def get_sentiment():
    from transformers import pipeline
    return pipeline("sentiment-analysis", model=config.SENTIMENT_MODEL)


@_cache
def get_zeroshot():
    from transformers import pipeline
    return pipeline("zero-shot-classification", model=config.ZEROSHOT_MODEL)


@_cache
def get_ner():
    from transformers import pipeline
    return pipeline("ner", model=config.NER_MODEL, aggregation_strategy="simple")
