import streamlit as st
import joblib
import json
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

st.set_page_config(
    page_title="Kenyan Language Identifier",
    page_icon="\U0001F1F0\U0001F1EA",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace; }

.result-box {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border: 2px solid #e94560;
    border-radius: 12px;
    padding: 24px 32px;
    text-align: center;
    margin: 16px 0;
}
.result-lang {
    font-family: 'Space Mono', monospace;
    font-size: 2.5rem;
    font-weight: 700;
    color: #e94560;
    margin: 8px 0;
}
.result-label { color: #a0aec0; font-size: 0.9rem; letter-spacing: 2px; text-transform: uppercase; }
.badge {
    display: inline-block;
    background: #e94560;
    color: white;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.8rem;
    font-weight: 600;
    margin: 4px 2px;
}
.flag-card {
    background: #1a1a2e;
    border: 1px solid #2d3748;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
}
</style>
""", unsafe_allow_html=True)

LANG_INFO = {
    "Swahili":  {"flag": "🇰🇪🇹🇿", "family": "Bantu", "speakers": "~200M", "region": "East Africa"},
    "English":  {"flag": "🇬🇧",     "family": "Germanic", "speakers": "~1.5B", "region": "Global"},
    "Sheng":    {"flag": "🏙️",      "family": "Creole/Argot", "speakers": "~10M", "region": "Nairobi & Urban Kenya"},
    "Luo":      {"flag": "🌊",       "family": "Nilo-Saharan", "speakers": "~5M", "region": "Western Kenya"},
    "Swahili+Sheng": {"flag": "🔀", "family": "Code-mixed", "speakers": "N/A", "region": "Urban Kenya"},
    "Swahili+English": {"flag": "🔀","family": "Code-mixed", "speakers": "N/A", "region": "Kenya"},
}

SHENG_NORMALISE = {
    "base": "home", "mob": "many", "poa": "cool", "buda": "friend",
    "maze": "wow",  "fala": "fool", "vibes": "feelings", "show": "event",
    "stage": "level","rada": "awake","fire": "great", "jama": "person",
    "dame": "girl", "pesa": "money","thao": "thousand",
    "mzigo": "burden","sawa": "okay",
}

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|@\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [SHENG_NORMALISE.get(t, t) for t in tokens]
    return " ".join(tokens)

@st.cache_resource
def load_model():
    BASE = os.path.dirname(os.path.abspath(__file__))
    vect = joblib.load(os.path.join(BASE, "outputs", "vectorizer.pkl"))
    clf  = joblib.load(os.path.join(BASE, "outputs", "best_model.pkl"))
    return vect, clf

@st.cache_data
def load_results():
    BASE = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(BASE, "outputs", "results_summary.json")) as f:
        return json.load(f)

with st.sidebar:
    st.markdown("## 🇰🇪 About")
    st.markdown("""
    **CSC423 NLP Term Project**

    Language Identification for:
    - 🇰🇪 Swahili
    - 🇬🇧 English  
    - 🏙️ Sheng
    - 🌊 Luo
    - 🔀 Code-mixed
    """)
    st.divider()
    st.markdown("**Model:** Logistic Regression")
    st.markdown("**Features:** Char n-grams (2-4)")
    st.markdown("**Vectorizer:** TF-IDF")

st.title("🇰🇪 Kenyan Language Identifier")
st.caption("CSC423 Special Topics NLP — Language Detection for Swahili, English, Sheng & Local Languages")

tab1, tab2, tab3 = st.tabs(["🔍 Detect Language", "📊 Model Performance", "📋 Dataset Explorer"])

with tab1:
    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("### Enter Text to Identify")
        user_input = st.text_area(
            "Type or paste your text below:",
            placeholder="e.g., Wacha tuende base, Habari yako, An gi tich matek...",
            height=120,
            label_visibility="collapsed",
        )

        predict_btn = st.button("🔍 Identify Language", type="primary", width='stretch')

    with col2:
        if predict_btn and user_input.strip():
            try:
                vect, clf = load_model()
                clean = preprocess_text(user_input)
                vec = vect.transform([clean])

                probs = clf.predict_proba(vec)[0]
                best_idx = np.argmax(probs)
                pred = clf.classes_[best_idx]
                confidence = probs[best_idx]

                info = LANG_INFO.get(pred, {})

                if confidence < 0.40:
                    st.warning(f"⚠️ Language uncertain — confidence is only {confidence:.1%}. Are you sure this is a Kenyan language?")
                else:
                    flag = info.get('flag', '')
                    family = info.get('family', 'Unknown')
                    region = info.get('region', 'Unknown')
                    conf_pct = f"{confidence:.1%}"
                    st.markdown(
                        f'<div class="result-box">'
                        f'<div class="result-label">Detected Language</div>'
                        f'<div class="result-lang">{flag} {pred}</div>'
                        f'<div style="color:#718096;font-size:0.85rem">{family} · {region}</div>'
                        f'<div style="margin-top:12px"><span class="badge">{conf_pct} Confidence</span></div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(f"**Preprocessed text:** `{clean}`")

                    if info:
                        st.metric("Approximate Speakers", info.get('speakers', 'N/A'))

            except FileNotFoundError:
                st.error("⚠️ Model not found. Please run `python train_models.py` first.")

        elif predict_btn:
            st.warning("Please enter some text first.")
        else:
            st.info("👈 Enter text on the left and click **Identify Language**")

with tab2:
    try:
        data = load_results()
        results = data['results']

        st.markdown(f"### Best Model: **{data['best']}**")

        # Convert results list to DataFrame
        df_res = pd.DataFrame([{k: v for k, v in r.items()} for r in results])
        
        # Display table with uniform coloring
        st.dataframe(
            df_res.style
                .format({
                    'accuracy': '{:.1%}', 
                    'precision': '{:.1%}', 
                    'recall': '{:.1%}', 
                    'f1': '{:.1%}'
                }),
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        names   = [r['model'] for r in results]
        metrics = ['accuracy','precision','recall','f1']
        colors  = ['#4CAF50','#2196F3','#FF9800','#E91E63']
        x = np.arange(len(names))
        w = 0.2
        for i, (m, c) in enumerate(zip(metrics, colors)):
            vals = [r[m] for r in results]
            ax.bar(x + i*w, vals, w, label=m, color=c, alpha=0.85)
        ax.set_xticks(x + w*1.5)
        ax.set_xticklabels(names, rotation=15, ha='right')
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison")
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)

        BASE = os.path.dirname(os.path.abspath(__file__))
        cm_path = os.path.join(BASE, "outputs", "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix (Best Model)")

    except FileNotFoundError:
        st.error("⚠️ Run `python train_models.py` first to generate results.")

with tab3:
    BASE = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(BASE, "dataset.csv")
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        col1, col2 = st.columns([1,2])

        with col1:
            st.markdown("### Distribution")
            counts = df['language'].value_counts()
            fig, ax = plt.subplots(figsize=(5, 4))
            colors_pie = ['#e94560','#0f3460','#4CAF50','#FF9800','#2196F3','#9C27B0']
            ax.pie(counts.values, labels=counts.index, autopct='%1.0f%%',
                   colors=colors_pie, startangle=140)
            ax.set_title("Samples per Language")
            st.pyplot(fig)
            st.metric("Total Samples", len(df))

        with col2:
            st.markdown("### Browse Dataset")
            lang_filter = st.selectbox("Filter by language", ["All"] + sorted(df['language'].unique()))
            filtered = df if lang_filter == "All" else df[df['language'] == lang_filter]
            st.dataframe(filtered, width='stretch', height=400)
    else:
        st.error("dataset.csv not found.")
