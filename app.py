import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import random

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="🤲 Ramadan Duaa",
    page_icon="🌙",
    layout="wide"
)

# ================= PREMIUM RAMADAN CSS =================
def add_ramadan_style():
    st.markdown("""
    <style>

    /* ===== GLOBAL ===== */
    .stApp {
        background: linear-gradient(180deg, #355872 0%, #7AAACE 100%);
        color: #F7F8F0;
        font-family: 'Poppins', sans-serif;
    }

    /* remove streamlit top padding */
    .block-container {
        padding-top: 2rem;
    }

    /* ===== HERO ===== */
    .hero {
        text-align: center;
        padding: 40px 0 10px 0;
    }

    .hero-title {
        font-size: 3.4rem;
        font-weight: 700;
        color: #F7F8F0;
        margin-bottom: 0.2em;
        letter-spacing: 0.5px;
    }

    .hero-sub {
        font-size: 1.2rem;
        color: #F7F8F0;
        opacity: 0.85;
    }

    /* ===== CRESCENT ===== */
    .crescent {
        font-size: 3rem;
        margin-bottom: 10px;
        animation: floatMoon 4s ease-in-out infinite;
    }

    @keyframes floatMoon {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
        100% { transform: translateY(0px); }
    }

    /* ===== INPUT ===== */
    .stTextInput input {
        border-radius: 40px !important;
        border: 2px solid #7AAACE !important;
        padding: 16px !important;
        text-align: center;
        background: #F7F8F0 !important;
        color: #355872 !important;
        font-size: 1.05rem;
    }

    .stTextInput input:focus {
        border: 2px solid #355872 !important;
        box-shadow: 0 0 0 2px rgba(122,170,206,0.25) !important;
    }

    /* ===== GLASS RESULT CARD ===== */
    .dua-card {
        margin-top: 35px;
        background: rgba(247,248,240,0.12);
        backdrop-filter: blur(18px);
        border: 1px solid rgba(247,248,240,0.25);
        border-radius: 28px;
        padding: 40px 30px;
        box-shadow: 0 20px 50px rgba(0,0,0,0.25);
        animation: fadeUp 0.7s ease;
        width: 100%;
    }

    @keyframes fadeUp {
        from {opacity:0; transform: translateY(20px);}
        to {opacity:1; transform: translateY(0);}
    }

    /* ===== ARABIC ===== */
    .arabic-text {
        font-size: 2.5rem;
        direction: rtl;
        text-align: center;
        line-height: 2.1;
        color: #F7F8F0;
        margin-bottom: 25px;
        font-family: 'Amiri', serif;
    }

    /* ===== TRANSLITERATION ===== */
    .translit {
        text-align: center;
        color: #F7F8F0;
        opacity: 0.8;
        font-style: italic;
        margin-bottom: 20px;
    }

    /* ===== ENGLISH ===== */
    .english-text {
        text-align: center;
        font-size: 1.15rem;
        color: #F7F8F0;
        opacity: 0.9;
        line-height: 1.7;
        margin-top: 25px;
        padding: 20px;
        background: rgba(247,248,240,0.05);
        border-radius: 20px;
    }

    /* ===== SIDEBAR ===== */
    [data-testid="stSidebar"] {
        background: rgba(53,88,114,0.85);
        border-right: 1px solid rgba(247,248,240,0.15);
    }

    /* ===== FOOTER ===== */
    .footer {
        text-align: center;
        margin-top: 70px;
        color: #F7F8F0;
        opacity: 0.7;
        font-size: 0.9rem;
    }

    </style>
    """, unsafe_allow_html=True)


# ================= DATA =================
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_duaas.csv")
    duaa_embeddings = np.load("duaa_embeddings.npy")
    return df, duaa_embeddings


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def recommend_duaa(user_input, df, duaa_embeddings, model):
    user_embedding = model.encode([user_input])
    similarities = cosine_similarity(user_embedding, duaa_embeddings)
    best_index = np.argmax(similarities)
    return df.iloc[best_index]


def get_ramadan_greeting():
    return random.choice([
        "Ramadan Mubarak 🌙",
        "Ramadan Kareem 🤲",
        "Blessed Ramadan ✨",
        "Peace be upon you 🕌"
    ])


# ================= MAIN =================
def main():
    add_ramadan_style()

    # ===== SIDEBAR =====
    with st.sidebar:
        st.markdown(f"## {get_ramadan_greeting()}")
        st.info("Express your feeling and receive a matching duaa.")

    # ===== HERO =====
    st.markdown("""
    <div class="hero">
        <div class="crescent">🌙</div>
        <div class="hero-title">Ramadan Kareem</div>
        <div class="hero-sub">Let your heart speak to Allah and make duaa </div>
    </div>
    """, unsafe_allow_html=True)

    # ===== INPUT =====
    user_input = st.text_input(
        "",
        placeholder="e.g., I feel grateful, I need sabr, I am anxious...",
        label_visibility="collapsed"
    )

    if user_input:
        try:
            df, duaa_embeddings = load_data()
            model = load_model()

            with st.spinner("Finding a beautiful duaa for you..."):
                result = recommend_duaa(user_input, df, duaa_embeddings, model)

            # ===== GLASS CARD WITH ARABIC ONLY =====
            card_content = f"""
            <div class='dua-card'>
                <div class='arabic-text'>{result['arabic_text']}</div>
            """
            
            if "transliteration" in result and pd.notna(result["transliteration"]):
                card_content += f"<div class='translit'>{result['transliteration']}</div>"
            
            card_content += f"</div>"
            
            # Display the glass card with Arabic
            st.markdown(card_content, unsafe_allow_html=True)
            
            # ===== ENGLISH OUTSIDE THE GLASS CARD =====
            st.markdown(f"""
            <div class='english-text'>"{result['english_translation']}"</div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error: {str(e)}")

    st.markdown(
        "<div class='footer'>May this Ramadan bring peace to your heart 🤲</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()