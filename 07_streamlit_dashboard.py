"""
import os
TAHAP 7 — STREAMLIT: ANALISIS DATA BARU
Menggunakan model yang sudah dilatih (dari tahap 01-06) untuk menganalisis
komentar Instagram baru — tanpa melatih ulang model.

CARA PAKAI:
  1. Pastikan tahap 01-06 sudah dijalankan (checkpoint tersedia di BASE_DIR)
  2. pip install streamlit
  3. streamlit run 07_streamlit_dashboard.py

INPUT yang diterima:
  - File JSON mentah Instagram (format sama dengan input pipeline asli)
  - File CSV (kolom 'text' atau 'clean_text')
  - Teks langsung (ketik/tempel)

OUTPUT:
  - Label cyberbullying per komentar (XGBoost, GNN, Hybrid Ensemble+GNN)
  - Sub-tipe dan skor intensitas
  - Distribusi hasil & perbandingan antar model
  - Download CSV hasil analisis
"""

import os, re, json, csv, pickle, warnings, hashlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PATH — sesuaikan dengan folder kerja Anda
# ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada

F_TFIDF  = os.path.join(BASE_DIR, "_checkpoint_tfidf.pkl")
F_GNN    = os.path.join(BASE_DIR, "_checkpoint_gnn_prob.pkl")
F_HYBRID = os.path.join(BASE_DIR, "_checkpoint_hybrid.pkl")
F_NODES  = os.path.join(BASE_DIR, "actor_nodes.csv")

# ─────────────────────────────────────────────────────────────
# LEKSIKON (dari 02_lexicon_labeling.py)
# ─────────────────────────────────────────────────────────────
LEXICON = {
    "Penghinaan Intelektual": {
        "tolol": 3, "bego": 2, "bodoh": 2, "goblok": 3, "geblek": 2, "oon": 2,
        "dungu": 2, "idiot": 3, "bebal": 2, "ndeso": 1, "kampungan": 2,
        "plonga": 1, "plongo": 1, "gajelas": 1, "gak jelas": 1, "otak udang": 3,
        "botol": 2, "otak botol": 3, "otak dengkul": 3, "budek": 1,
        "buta huruf": 2, "kurang otak": 3, "nol otak": 3, "otak kosong": 3,
        "otaknya kemana": 2, "lemot banget": 2, "lelet otak": 2,
        "blo'on": 3, "bloon": 3, "blo on": 3, "ga mikir": 2, "gak mikir": 2,
        "mikir dong": 1, "pake otak": 2, "pakai otak": 2, "mana otakmu": 3,
        "ga waras": 2, "gak waras": 2, "rusak otaknya": 3, "brengsek": 3,
    },
    "Penghinaan Fisik/Penampilan": {
        "jelek": 2, "gendut": 2, "item": 1, "ancur": 2, "burik": 2, "norak": 1,
        "kampret": 2, "buluk": 2, "dekil": 2, "cupu": 1, "kuntilanak": 2,
        "muka tembok": 3, "rupa": 1, "gembrot": 2, "cungkring": 2, "kerdil": 2,
        "cebol": 2, "muka asem": 2, "muka masam": 2, "buruk rupa": 3,
        "wajah ancur": 2, "kayak hantu": 2, "kayak setan": 2, "muka keriput": 1,
        "ompong": 1, "botak plontos": 2, "bau badan": 2, "kumel": 2,
    },
    "Pelabelan Moral Negatif": {
        "munafik": 2, "munafiq": 2, "sakit jiwa": 3, "gila": 1, "sok": 1,
        "pencitraan": 2, "settingan": 1, "sandiwara": 1, "gimmick": 1, "gimik": 1,
        "gaada otak": 3, "ga punya otak": 3, "ga punya malu": 3, "gak punya malu": 3,
        "tak tau malu": 3, "tidak tau malu": 3, "memalukan": 2, "menjijikkan": 2,
        "jijik": 2, "najis": 2, "pelacur": 3, "lonte": 3, "bangsat": 3, "anjing": 2,
        "babi": 2, "setan": 2, "kafir": 2, "sombong": 1, "angkuh": 1, "belagu": 1,
        "songong": 2, "sok suci": 2, "sok alim": 2, "penipu": 2, "tukang bohong": 2,
        "bohong": 1, "sampah": 2, "rendahan": 2, "murahan": 2, "biadab": 2, "keji": 2,
        "kejam": 1, "tega": 1, "buzer": 1, "buzzer": 1, "menyampah": 2,
        "asu": 3, "bajingan": 3, "bajingan lu": 3, "bajingan kau": 3,
        "tai lu": 3, "tahi lu": 3, "tai banget": 2, "keparat": 3, "brengsek lu": 3,
        "kurang ajar": 3, "tidak tahu adat": 2, "gak tau adat": 2,
        "nista": 2, "hina": 2, "menghina": 2, "merendahkan": 2,
        "bedebah": 3, "jahanam": 3, "durjana": 2, "maling": 2, "koruptor": 2,
        "penipu ulung": 3, "pembohong": 2, "tukang tipu": 3, "hipokrit": 2,
        "dua muka": 2, "muka dua": 2, "pencitraan doang": 2,
        "gak ada gunanya": 2, "ga ada gunanya": 2, "tidak berguna": 2,
        "ga berguna": 2, "gak berguna": 2, "sampah masyarakat": 3,
        "benalu": 2, "parasit": 2, "iblis": 2, "terkutuk": 2,
    },
    "Komentar Misoginis/SARA": {
        "perawan tua": 2, "betina": 2, "cewek murahan": 3,
        "cewek gatel": 3, "om senang": 2, "pesek": 2, "matre": 2,
        "jablay": 3, "selingkuhan": 2, "pelonte": 3, "lacur": 3, "sundal": 3,
        "cewek gampangan": 3, "perempuan murahan": 3, "wanita murahan": 3,
        "cewek matre": 2, "cewe matre": 2, "cewek kaleng": 2, "janda murahan": 3,
        "bau lonte": 3, "dasar perempuan": 1, "dasar cewek": 1,
        "dasar cowok": 1, "dasar laki": 1, "laki brengsek": 3,
        "cowok sampah": 3, "laki sampah": 3,
        "murtad": 2, "agama rendahan": 3, "babi cina": 3, "anjing cina": 3,
    },
    "Harassment/Ancaman": {
        "mati aja": 3, "mampus": 3, "bunuh diri": 3, "kutuk": 2, "laknat": 2,
        "celaka": 2, "sialan": 2, "kualat": 1, "azab": 2, "neraka": 1,
        "halu": 1, "psikopat": 2, "stalker": 1, "cyberbully": 2, "bully": 2,
        "haters": 1, "muak": 2, "stres lu": 2, "stress lu": 2,
        "apa mau lu": 1, "ngatain": 2, "minimal tau diri": 2,
        "pembenci": 2, "gembel": 2, "sana mati": 3, "dasar mampus": 3,
        "keburu mati": 3, "matiin aja": 3, "habisi lu": 3, "hajar aja": 3,
        "gebuk": 2, "tonjok": 2, "tampar": 2, "mengancam": 2, "teror lu": 3,
        "tak doain celaka": 3, "semoga celaka": 3, "semoga mampus": 3,
        "doain lu mati": 3, "doain mampus": 3, "nyinyir": 2, "nyinyirin": 2,
        "benci banget": 2, "muak banget": 2, "muak liat": 2, "mau muntah liat": 2,
        "pergi sana": 1, "minggat": 2, "enyah": 2, "angkat kaki": 2,
        "hilang aja": 2, "uninstall hidup": 3,
    },
    "Sindiran/Sarkasme Halus": {
        "sombong": 2, "songong": 2, "belagu": 2, "sok tau": 2, "sok pinter": 2,
        "sok cantik": 1, "sok ganteng": 1, "gak modal": 1, "modal tampang": 2,
        "kasian deh": 1, "kasian banget": 1, "norak": 1, "alay": 1, "cringe": 1,
        "garing": 1, "lebay": 1, "baperan": 1, "caper": 2, "cari perhatian": 2,
        "settingan": 2, "sandiwara": 1, "gimmick": 2, "gimik": 2, "kasar amat": 2,
        "kasar bgt": 2, "aneh banget": 1, "gak nyambung": 1, "ga nyambung": 1,
        "jangan sombong": 2, "sok suci": 2, "sok keren": 1, "sok asik": 1,
        "sok baik": 1, "sok alim": 1, "sok bijak": 1, "sok dewasa": 1,
        "sok intelek": 2, "sok pintar": 2, "sok tahu": 2, "ngelunjak": 2,
        "kebangetan": 2, "keterlaluan": 2, "lebay banget": 2, "drama banget": 2,
        "drama queen": 2, "baperan banget": 2, "baper mulu": 1,
        "gak usah lebay": 2, "ga usah lebay": 2, "garing banget": 2,
        "siapa yang minta": 2, "siapa yang nanya": 2, "ga ada yang nanya": 2,
        "pendapatmu ga penting": 2, "toxic banget": 2, "receh banget": 2,
        "kurang gaul": 1, "kuper": 1, "ga ada kelasnya": 2,
    },
}

FLAT_LEXICON = {}
for subtype, words in LEXICON.items():
    for w, weight in words.items():
        FLAT_LEXICON[w] = (subtype, weight)

NEGATORS = {"bukan","tidak","gak","ga","nggak","bukannya"}

SUBTYPE_COLORS = {
    "Pelabelan Moral Negatif":     "#C0392B",
    "Penghinaan Intelektual":      "#E67E22",
    "Sindiran/Sarkasme Halus":     "#D4AC0D",
    "Harassment/Ancaman":          "#922B21",
    "Penghinaan Fisik/Penampilan": "#884EA0",
    "Komentar Misoginis/SARA":     "#117A65",
    "Bukan Cyberbullying":         "#2E86AB",
}

# ─────────────────────────────────────────────────────────────
# FUNGSI PREPROCESSING (identik dengan 01 & 02)
# ─────────────────────────────────────────────────────────────
EMOJI_RE  = re.compile("["
    u"\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
    u"\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
    u"\U00002702-\U000027B0\U000024C2-\U0001F251"
    "]+", flags=re.UNICODE)
REPEAT_RE = re.compile(r'(.)\1{3,}')

def clean_text(raw):
    t = EMOJI_RE.sub(" ", raw)
    t = re.sub(r'http\S+|www\.\S+', ' ', t)
    t = re.sub(r'#\S+', ' ', t)
    mentions = re.findall(r'@(\w+)', t)
    t = re.sub(r'@\w+', ' ', t)
    t = REPEAT_RE.sub(r'\1\1', t)
    t = re.sub(r'[^\w\s]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip().lower()
    return t, mentions

def label_lexicon(text):
    text_lower = text.lower()
    matched = {}
    for kw, (subtype, weight) in FLAT_LEXICON.items():
        if kw not in text_lower:
            continue
        idx = text_lower.find(kw)
        ctx = text_lower[max(0, idx-30):idx]
        words_b = re.findall(r'\b\w+\b', ctx)
        if any(n in words_b[-3:] for n in NEGATORS):
            continue
        matched[kw] = (subtype, weight)
    if not matched:
        return {"is_cyberbullying": 0, "subtype": "Bukan Cyberbullying",
                "matched_keywords": "", "n_matched": 0, "intensity_score": 0}
    total = sum(w for _, (_, w) in matched.items())
    st_score = defaultdict(int)
    for _, (st, w) in matched.items():
        st_score[st] += w
    dominant = max(st_score, key=st_score.get)
    return {"is_cyberbullying": 1, "subtype": dominant,
            "matched_keywords": ",".join(matched.keys()),
            "n_matched": len(matched), "intensity_score": total}

# ─────────────────────────────────────────────────────────────
# LOAD MODEL (cache — hanya sekali saat app dimulai)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    if not os.path.exists(F_TFIDF):
        return None, None, None
    with open(F_TFIDF, "rb") as f:
        tfidf_ck = pickle.load(f)
    gnn_ck    = pickle.load(open(F_GNN,    "rb")) if os.path.exists(F_GNN)    else {}
    hybrid_ck = pickle.load(open(F_HYBRID, "rb")) if os.path.exists(F_HYBRID) else {}
    return tfidf_ck, gnn_ck, hybrid_ck

@st.cache_data
def load_node_features():
    if not os.path.exists(F_NODES):
        return {}
    df = pd.read_csv(F_NODES, encoding="utf-8", low_memory=False)
    id_col = "owner_id" if "owner_id" in df.columns else df.columns[0]
    result = {}
    for _, row in df.iterrows():
        oid = str(row[id_col])
        result[oid] = [
            float(row.get("in_degree", 0) or 0),
            float(row.get("out_degree", 0) or 0),
            float(row.get("degree_centrality", 0) or 0),
            float(row.get("betweenness_centrality", 0) or 0),
            float(row.get("clustering_coefficient", 0) or 0),
            0.0,
        ]
    return result

# ─────────────────────────────────────────────────────────────
# FUNGSI PREDIKSI DATA BARU — INTI APLIKASI
# ─────────────────────────────────────────────────────────────
def predict_new(texts_raw, tfidf_ck, gnn_ck, hybrid_ck,
                owners=None, node_features=None):
    """
    Prediksi cyberbullying pada teks baru menggunakan model yang sudah dilatih.
    Model TIDAK dilatih ulang — hanya melakukan transform & predict.
    """
    n = len(texts_raw)

    # 1. Cleaning + labeling leksikon
    cleaned, mentions_list, lex_results = [], [], []
    for raw in texts_raw:
        c, m = clean_text(str(raw))
        cleaned.append(c)
        mentions_list.append(m)
        lex_results.append(label_lexicon(c))

    # 2. TF-IDF → prediksi model berbasis teks
    vec = tfidf_ck.get("vectorizer")
    xgb_pred_new = np.zeros(n, dtype=int)
    xgb_prob_new = np.zeros(n)
    svm_prob_new = np.zeros(n)
    nb_prob_new  = np.zeros(n)
    rf_prob_new  = np.zeros(n)

    if vec is not None:
        X_new = vec.transform(cleaned)

        xgb_m = tfidf_ck.get("xgb_model")
        svm_m = tfidf_ck.get("svm_model")
        nb_m  = tfidf_ck.get("nb_model")
        rf_m  = tfidf_ck.get("rf_model")

        if xgb_m:
            xgb_prob_new = xgb_m.predict_proba(X_new)[:, 1]
            xgb_pred_new = xgb_m.predict(X_new)
        if svm_m: svm_prob_new = svm_m.predict_proba(X_new)[:, 1]
        if nb_m:  nb_prob_new  = nb_m.predict_proba(abs(X_new))[:, 1]
        if rf_m:  rf_prob_new  = rf_m.predict_proba(X_new)[:, 1]

    # 3. GNN — pakai prob_final dari aktor yang sudah dikenal
    gnn_prob_new = np.zeros(n)
    actor_to_idx = gnn_ck.get("actor_to_idx", {})
    prob_final   = gnn_ck.get("prob_final", np.array([]))

    if owners is not None and len(prob_final) > 0:
        for i, oid in enumerate(owners):
            key = str(oid) if oid else ""
            if key in actor_to_idx:
                idx_gnn = actor_to_idx[key]
                if idx_gnn < len(prob_final):
                    gnn_prob_new[i] = float(prob_final[idx_gnn])

    # 4. Fitur struktur per komentar
    def get_struct_feat(i, oid):
        feats = [0.0] * 5
        if node_features and oid and str(oid) in node_features:
            feats = list(node_features[str(oid)][:5])
        return feats + [float(gnn_prob_new[i])]

    # 5. Hybrid meta-learner
    hybrid_pred_new = np.zeros(n, dtype=int)
    hybrid_prob_new = np.zeros(n)
    meta_model  = hybrid_ck.get("meta_model")
    best_thresh = hybrid_ck.get("best_thresh", 0.5)

    if meta_model is not None and vec is not None:
        lstm_proxy = (rf_prob_new + xgb_prob_new) / 2
        struct_new = np.array([
            get_struct_feat(i, owners[i] if owners else None)
            for i in range(n)
        ])
        meta_X = np.column_stack([
            svm_prob_new, nb_prob_new, rf_prob_new,
            xgb_prob_new, lstm_proxy, struct_new
        ])
        hybrid_prob_new = meta_model.predict_proba(meta_X)[:, 1]
        hybrid_pred_new = (hybrid_prob_new >= best_thresh).astype(int)

    # 6. Susun hasil
    rows = []
    for i in range(n):
        lx = lex_results[i]
        rows.append({
            "teks_asli":        texts_raw[i],
            "teks_bersih":      cleaned[i],
            # ── 3 MODEL SESUAI PROPOSAL PDP ──
            # Model 1: XGBoost (komponen ensemble teks dominan)
            "cb_xgboost":       int(xgb_pred_new[i]),
            "prob_xgboost":     round(float(xgb_prob_new[i]), 4),
            # Model 2: GNN (relasi aktor)
            "prob_gnn":         round(float(gnn_prob_new[i]), 4),
            "cb_gnn":           int(gnn_prob_new[i] >= 0.5),
            # Model 3: Hybrid Ensemble+GNN (MODEL USULAN UTAMA)
            "cb_hybrid":        int(hybrid_pred_new[i]),
            "prob_hybrid":      round(float(hybrid_prob_new[i]), 4),
            # ── Info leksikon (sebagai referensi kata kunci, bukan model utama) ──
            "subtype":          lx["subtype"] if lx["is_cyberbullying"] else "Non-Cyberbullying",
            "kata_kunci":       lx["matched_keywords"],
            "skor_intensitas":  lx["intensity_score"],
        })

    return pd.DataFrame(rows)

# ─────────────────────────────────────────────────────────────
# PARSE JSON INSTAGRAM
# ─────────────────────────────────────────────────────────────
def parse_json_instagram(uploaded_file):
    data = json.load(uploaded_file)
    rows = []
    for item in data:
        raw   = item.get("text", "") or ""
        oid   = str(item.get("owner", {}).get("id", ""))
        uname = item.get("owner", {}).get("username", "")
        ts    = item.get("created_at", 0)
        rows.append({"teks_asli": raw, "owner_id": oid,
                     "username": uname, "created_at": ts,
                     "likes": item.get("likes_count", 0)})
        for ans in item.get("answers", []):
            a_raw  = ans.get("text", "") or ""
            a_oid  = str(ans.get("owner", {}).get("id", ""))
            a_uname= ans.get("owner", {}).get("username", "")
            a_ts   = ans.get("created_at", 0)
            rows.append({"teks_asli": a_raw, "owner_id": a_oid,
                         "username": a_uname, "created_at": a_ts,
                         "likes": ans.get("likes_count", 0)})
    return rows

# ─────────────────────────────────────────────────────────────
# VISUALISASI
# ─────────────────────────────────────────────────────────────
def show_ringkasan(df):
    n        = len(df)
    n_xgb    = int(df["cb_xgboost"].sum()) if "cb_xgboost" in df.columns else 0
    n_gnn    = int(df["cb_gnn"].sum())     if "cb_gnn"     in df.columns else 0
    n_hyb    = int(df["cb_hybrid"].sum())  if "cb_hybrid"  in df.columns else 0

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("📝 Total Komentar",           f"{n:,}")
    c2.metric("🤖 CB (XGBoost)",             f"{n_xgb:,}",  f"{n_xgb/n*100:.1f}%")
    c3.metric("🕸️ CB (GNN)",                f"{n_gnn:,}",  f"{n_gnn/n*100:.1f}%")
    c4.metric("🔮 CB (Hybrid — Usulan)",     f"{n_hyb:,}",  f"{n_hyb/n*100:.1f}%",
              help="Model usulan utama: Hybrid Ensemble+GNN (sesuai proposal PDP)")

def show_charts(df):
    n       = len(df)
    n_hyb_pie = int(df["cb_hybrid"].sum()) if "cb_hybrid" in df.columns else 0
    n_non     = n - n_hyb_pie

    col_a, col_b = st.columns([1, 1.6])

    with col_a:
        st.markdown("**Distribusi Label — Hybrid Ensemble+GNN (Usulan)**")
        fig, ax = plt.subplots(figsize=(4, 4))
        wedges, texts, autotexts = ax.pie(
            [n_non, n_hyb_pie],
            labels=["Non-CB", "Cyberbullying"],
            colors=["#2E86AB", "#C0392B"],
            autopct='%1.1f%%', startangle=90, pctdistance=0.75,
            wedgeprops=dict(width=0.55, edgecolor="#0E1117", linewidth=2)
        )
        for at in autotexts: at.set_color("white"); at.set_fontsize(12)
        for t  in texts:     t.set_color("#CCCCCC"); t.set_fontsize(10)
        ax.text(0, 0, f"{n:,}\nkomentar", ha='center', va='center',
                fontsize=10, color="white", fontweight='bold')
        fig.patch.set_facecolor("#0E1117"); ax.set_facecolor("#0E1117")
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    with col_b:
        st.markdown("**Sub-tipe Cyberbullying Terdeteksi**")
        cb_df = df[df["cb_hybrid"] == 1]
        if len(cb_df) > 0:
            sc = cb_df["subtype"].value_counts()
            sc = sc[sc.index != "Bukan Cyberbullying"]
            if len(sc) > 0:
                fig, ax = plt.subplots(figsize=(6, 3.8))
                colors  = [SUBTYPE_COLORS.get(s, "#888") for s in sc.index]
                bars    = ax.barh(sc.index, sc.values, color=colors, height=0.6)
                for bar, val in zip(bars, sc.values):
                    pct = val / len(cb_df) * 100
                    ax.text(bar.get_width() + sc.max()*0.01,
                            bar.get_y() + bar.get_height()/2,
                            f"{val} ({pct:.1f}%)",
                            va='center', fontsize=9, color="white")
                ax.set_xlabel("Jumlah Komentar", color="white")
                ax.invert_yaxis()
                ax.tick_params(colors="white", labelsize=8.5)
                ax.spines[['top','right']].set_visible(False)
                ax.spines[['left','bottom']].set_color("#444")
                ax.set_facecolor("#1A1D23"); fig.patch.set_facecolor("#0E1117")
                ax.xaxis.label.set_color("white")
                st.pyplot(fig, use_container_width=True); plt.close(fig)

    # Bar perbandingan 3 model sesuai proposal PDP
    st.markdown("**Perbandingan Deteksi — 3 Model Sesuai Proposal PDP**")
    sources = ["XGBoost", "GNN", "Hybrid Ensemble+GNN\n(Model Usulan)"]
    cols    = ["cb_xgboost", "cb_gnn", "cb_hybrid"]
    counts  = [int(df[c].sum()) if c in df.columns else 0 for c in cols]
    colors  = ["#2E86AB", "#884EA0", "#117A65"]

    fig, ax = plt.subplots(figsize=(9, 3.2))
    bars = ax.bar(sources, counts, color=colors, width=0.5, edgecolor="#0E1117")
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + n*0.005,
                f"{val}\n({val/n*100:.1f}%)", ha='center', va='bottom',
                fontsize=10, color="white", fontweight='bold')
    ax.set_ylim(0, max(counts)*1.25 if counts else 1)
    ax.set_ylabel("Jumlah Terdeteksi", color="white")
    ax.tick_params(colors="white")
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color("#444")
    ax.set_facecolor("#1A1D23"); fig.patch.set_facecolor("#0E1117")
    ax.yaxis.label.set_color("white")
    st.pyplot(fig, use_container_width=True); plt.close(fig)


def show_tabel_hasil(df):
    st.subheader("📋 Detail Hasil per Komentar")

    col1, col2 = st.columns(2)
    filter_label = col1.selectbox(
        "Tampilkan:", ["Semua", "Cyberbullying saja", "Non-CB saja"])
    filter_src   = col2.selectbox(
        "Berdasarkan model:", ["Hybrid Ensemble+GNN (Usulan)", "XGBoost", "GNN"])

    src_col_map = {
        "Hybrid Ensemble+GNN (Usulan)": "cb_hybrid",
        "XGBoost":                      "cb_xgboost",
        "GNN":                          "cb_gnn",
    }
    pred_col = src_col_map[filter_src]
    df_show  = df.copy()
    if filter_label == "Cyberbullying saja":
        df_show = df_show[df_show[pred_col] == 1]
    elif filter_label == "Non-CB saja":
        df_show = df_show[df_show[pred_col] == 0]

    # Kolom prioritas tampil
    priority = ["teks_asli", "cb_hybrid", "prob_hybrid",
                "cb_xgboost", "prob_xgboost", "cb_gnn", "prob_gnn",
                "subtype", "skor_intensitas", "kata_kunci"]
    extra    = [c for c in df.columns if c not in priority]
    show_cols= [c for c in priority + extra if c in df_show.columns]

    st.caption(f"Menampilkan {min(len(df_show), 500):,} dari {len(df_show):,} komentar")
    st.dataframe(df_show[show_cols].head(500),
                 use_container_width=True, height=420)

    # Komentar risiko tinggi
    high = df[(df["cb_hybrid"] == 1) & (df["skor_intensitas"] >= 3)]
    if len(high) > 0:
        with st.expander(f"⚠️ Komentar Risiko Tinggi (intensitas ≥ 3) — {len(high)} komentar"):
            for _, row in high.iterrows():
                st_name = row.get("subtype", "")
                color   = SUBTYPE_COLORS.get(st_name, "#C0392B")
                st.markdown(
                    f"<div style='border-left:4px solid {color};padding:8px 12px;"
                    f"margin:4px 0;background:#1A1D23;border-radius:4px'>"
                    f"<b style='color:{color}'>{st_name}</b> | "
                    f"Skor: {row.get('skor_intensitas',0)} | "
                    f"Hybrid: {row.get('prob_hybrid',0):.3f}<br>"
                    f"<span style='color:#FAFAFA'>"
                    f"{str(row.get('teks_asli',''))[:150]}</span></div>",
                    unsafe_allow_html=True
                )

    # Download
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label     = "⬇️ Download Hasil Analisis (CSV)",
        data      = csv_bytes,
        file_name = f"hasil_analisis_cyberbullying_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime      = "text/csv",
    )



# ─────────────────────────────────────────────────────────────
# VISUALISASI TAMBAHAN DARI DATA BARU
# ─────────────────────────────────────────────────────────────

def show_timeline(df_result):
    """Timeline volume komentar dari data baru berdasarkan created_at."""
    if "created_at" not in df_result.columns:
        return
    df2 = df_result.copy()
    df2["created_at"] = pd.to_numeric(df2["created_at"], errors="coerce")
    df2 = df2.dropna(subset=["created_at"])
    if len(df2) == 0:
        return

    from datetime import datetime, timezone
    df2["month"] = df2["created_at"].apply(
        lambda ts: datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m")
    )
    monthly = df2.groupby(["month","cb_hybrid"]).size().unstack(fill_value=0)
    monthly = monthly.sort_index()

    st.subheader("📅 Timeline Volume Komentar (Data Baru)")
    st.caption("Rekonstruksi kronologis berdasarkan timestamp data yang diupload")

    fig, ax = plt.subplots(figsize=(12, 3.5))
    x = range(len(monthly))
    non_cb = monthly.get(0, pd.Series(0, index=monthly.index)).values
    cb_val = monthly.get(1, pd.Series(0, index=monthly.index)).values
    ax.bar(x, non_cb, color="#2E86AB", label="Non-Cyberbullying", width=0.7)
    ax.bar(x, cb_val, bottom=non_cb, color="#C0392B", label="Cyberbullying (Hybrid)", width=0.7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(monthly.index, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Jumlah Komentar", color="white")
    ax.legend(fontsize=9, facecolor="#222", labelcolor="white")
    ax.set_title("Distribusi Volume Komentar per Bulan", color="white", fontsize=11)
    ax.set_facecolor("#1A1D23"); fig.patch.set_facecolor("#0E1117")
    ax.tick_params(colors="white")
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#444")
    ax.yaxis.label.set_color("white")
    st.pyplot(fig, use_container_width=True); plt.close(fig)


def show_graf_relasi(df_result):
    """Bangun dan visualisasikan graf relasi aktor dari data baru."""
    # Butuh: owner_id, teks_asli (untuk mention), created_at
    if "owner_id" not in df_result.columns:
        st.info("ℹ️ Kolom owner_id tidak tersedia — lewati visualisasi graf relasi aktor.")
        return

    st.subheader("🕸️ Graf Relasi Aktor (Data Baru)")
    st.caption("Dibangun dari struktur balasan (parent-child) dan mention (@username) pada data yang diupload")

    import networkx as nx
    import matplotlib.patches as mpatches

    # Bangun adjacency dari mention di teks
    adj = []
    username_to_owner = {}
    if "username" in df_result.columns:
        for _, row in df_result.iterrows():
            uname = str(row.get("username","")).lower().strip()
            oid   = str(row.get("owner_id",""))
            if uname and oid:
                username_to_owner[uname] = oid

    for _, row in df_result.iterrows():
        src = str(row.get("owner_id",""))
        teks = str(row.get("teks_asli",""))
        mentions = re.findall(r"@(\w+)", teks.lower())
        for m in mentions:
            tgt = username_to_owner.get(m)
            if tgt and tgt != src:
                adj.append((src, tgt))

    if not adj:
        st.info("ℹ️ Tidak ditemukan relasi antar-aktor (tidak ada @mention yang ter-resolve dalam data ini).")
        return

    G = nx.Graph()
    G.add_edges_from(adj)

    # Statistik
    all_owners = df_result["owner_id"].astype(str).unique()
    n_actors   = len(all_owners)
    n_connected= len(set(n for e in adj for n in e))
    n_isolated = n_actors - n_connected

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("👤 Total Aktor",      f"{n_actors:,}")
    c2.metric("🔗 Aktor Terhubung",  f"{n_connected:,}")
    c3.metric("🔵 Aktor Terisolasi", f"{n_isolated:,}")
    c4.metric("🔗 Total Edge",       f"{len(adj):,}")

    # Hitung sentralitas
    in_deg  = {n:0 for n in G.nodes()}
    out_deg = {n:0 for n in G.nodes()}
    for s,t in adj:
        out_deg[s] = out_deg.get(s,0) + 1
        in_deg[t]  = in_deg.get(t,0) + 1

    # CB ratio per aktor
    cb_per_owner = df_result.groupby("owner_id")["cb_hybrid"].mean().to_dict()

    # Klasifikasi peran
    def get_role(node):
        ind = in_deg.get(node, 0)
        if ind >= 3:   return "Ring Leader/Target Sentral"
        elif ind >= 1: return "Aktor Kunci"
        else:          return "Partisipan"

    ROLE_CLR = {
        "Ring Leader/Target Sentral": "#C0392B",
        "Aktor Kunci":               "#D4AC0D",
        "Partisipan":                "#2E86AB",
    }

    # Komponen ≥ 3 aktor
    components = [c for c in nx.connected_components(G) if len(c) >= 3]
    if not components:
        st.info("ℹ️ Tidak ada komponen graf dengan 3+ aktor yang terhubung.")
        return

    sub_nodes = set().union(*sorted(components, key=len, reverse=True)[:30])
    SG = G.subgraph(sub_nodes)

    node_colors = [ROLE_CLR.get(get_role(n),"#888") for n in SG.nodes()]
    node_sizes  = [200 if get_role(n)=="Ring Leader/Target Sentral" else
                   100 if get_role(n)=="Aktor Kunci" else 50
                   for n in SG.nodes()]

    # Username untuk label ring leader
    owner_to_uname = {}
    if "username" in df_result.columns:
        for _, row in df_result.iterrows():
            owner_to_uname[str(row["owner_id"])] = str(row.get("username",""))

    pos = nx.spring_layout(SG, k=2.5, seed=42)
    fig, ax = plt.subplots(figsize=(12, 6))
    nx.draw_networkx_edges(SG, pos, ax=ax, alpha=0.3, edge_color="#888", width=0.8)
    nx.draw_networkx_nodes(SG, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, alpha=0.9)
    # Label ring leader saja
    ring_labels = {n: owner_to_uname.get(n, n[-6:]) for n in SG.nodes()
                   if get_role(n) == "Ring Leader/Target Sentral"}
    if ring_labels:
        nx.draw_networkx_labels(SG, pos, labels=ring_labels, ax=ax,
                                font_size=6, font_color="white", font_weight="bold")
    legend_h = [
        mpatches.Patch(color="#C0392B", label="Ring Leader/Target Sentral"),
        mpatches.Patch(color="#D4AC0D", label="Aktor Kunci"),
        mpatches.Patch(color="#2E86AB", label="Partisipan"),
    ]
    ax.legend(handles=legend_h, loc="lower right", fontsize=8,
              facecolor="#222", labelcolor="white", framealpha=0.8)
    ax.set_title(f"Graf Relasi Aktor — {len(sub_nodes)} aktor terhubung, {SG.number_of_edges()} edge",
                 color="white", fontsize=11)
    ax.axis("off")
    ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
    st.pyplot(fig, use_container_width=True); plt.close(fig)

    # Tabel ring leader
    ring_actors = [(n, owner_to_uname.get(n,""), in_deg.get(n,0),
                    out_deg.get(n,0), round(cb_per_owner.get(n,0),2))
                   for n in SG.nodes() if get_role(n)=="Ring Leader/Target Sentral"]
    if ring_actors:
        st.markdown("**🔴 Aktor Ring Leader / Target Sentral:**")
        df_ring = pd.DataFrame(ring_actors,
                               columns=["owner_id","username","in_degree",
                                        "out_degree","cb_ratio_hybrid"])
        df_ring = df_ring.sort_values("in_degree", ascending=False)
        st.dataframe(df_ring, use_container_width=True, hide_index=True)


def show_ringkasan_struktur_graf(df_result):
    """Ringkasan struktur graf dari data baru."""
    if "owner_id" not in df_result.columns:
        return

    st.subheader("📐 Ringkasan Struktur Graf (Data Baru)")

    all_owners   = df_result["owner_id"].astype(str).nunique()
    n_total_kom  = len(df_result)
    n_cb_hybrid  = int(df_result["cb_hybrid"].sum()) if "cb_hybrid" in df_result.columns else 0

    # Hitung dari mention
    mention_edges = []
    username_to_owner = {}
    if "username" in df_result.columns:
        for _, row in df_result.iterrows():
            u = str(row.get("username","")).lower()
            o = str(row.get("owner_id",""))
            if u and o: username_to_owner[u] = o

    for _, row in df_result.iterrows():
        src  = str(row.get("owner_id",""))
        teks = str(row.get("teks_asli",""))
        for m in re.findall(r"@(\w+)", teks.lower()):
            tgt = username_to_owner.get(m)
            if tgt and tgt != src:
                mention_edges.append((src, tgt))

    n_edges     = len(mention_edges)
    n_connected = len(set(n for e in mention_edges for n in e)) if mention_edges else 0
    n_isolated  = all_owners - n_connected

    # Tampilkan tabel ringkasan
    summary_data = {
        "Metrik Graf":  ["Total aktor unik", "Aktor terhubung", "Aktor terisolasi",
                          "Total edge (mention)", "Density",
                          "Total komentar", "CB terdeteksi (Hybrid)", "Rasio CB"],
        "Nilai": [
            f"{all_owners:,}",
            f"{n_connected:,} ({n_connected/all_owners*100:.1f}%)" if all_owners else "—",
            f"{n_isolated:,} ({n_isolated/all_owners*100:.1f}%)" if all_owners else "—",
            f"{n_edges:,}",
            f"{n_edges/(all_owners*(all_owners-1)/2):.4f}" if all_owners > 1 else "—",
            f"{n_total_kom:,}",
            f"{n_cb_hybrid:,}",
            f"{n_cb_hybrid/n_total_kom*100:.1f}%" if n_total_kom else "—",
        ]
    }
    df_summary = pd.DataFrame(summary_data)
    st.dataframe(df_summary, use_container_width=True, hide_index=True)


def show_hasil(df_result):
    st.divider()
    st.subheader("📊 Hasil Analisis")

    # ── Tab navigasi hasil
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Ringkasan & Distribusi",
        "📅 Timeline Komentar",
        "🕸️ Graf Relasi Aktor",
        "📋 Detail per Komentar",
    ])

    with tab1:
        show_ringkasan(df_result)
        st.divider()
        show_charts(df_result)
        st.divider()
        show_ringkasan_struktur_graf(df_result)

    with tab2:
        show_timeline(df_result)

    with tab3:
        show_graf_relasi(df_result)

    with tab4:
        show_tabel_hasil(df_result)

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title = "AFTLA — Analisis Data Baru",
        page_icon  = "🔍",
        layout     = "wide",
        initial_sidebar_state = "expanded",
    )

    st.markdown("""
    <style>
    [data-testid="stSidebar"] { background-color: #161B22; }
    .stMetric label { font-size: 0.78rem; color: #8B949E; }
    .stMetric [data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 700; }
    </style>
    """, unsafe_allow_html=True)

    # Load model sekali
    tfidf_ck, gnn_ck, hybrid_ck = load_models()
    node_features = load_node_features()

    # ── Sidebar
    with st.sidebar:
        st.markdown("## 🔍 AFTLA")
        st.markdown("*Analisis Cyberbullying — Data Baru*")
        st.divider()

        st.markdown("**Status Model Tersimpan:**")
        vc = tfidf_ck.get("vectorizer") if tfidf_ck else None
        xm = tfidf_ck.get("xgb_model") if tfidf_ck else None
        mm = hybrid_ck.get("meta_model") if hybrid_ck else None
        gw = gnn_ck.get("W1") if gnn_ck else None

        st.markdown(f"{'✅' if vc else '❌'}  TF-IDF Vectorizer")
        st.markdown(f"{'✅' if xm else '❌'}  XGBoost")
        st.markdown(f"{'✅' if gw is not None else '❌'}  GNN (bobot W1/W2)")
        st.markdown(f"{'✅' if mm else '❌'}  Hybrid Meta-Learner")
        st.markdown(f"{'✅' if node_features else '⚠️'}  Fitur Graf Aktor")

        if not tfidf_ck or not mm:
            st.error("⚠️ Model belum lengkap!\nJalankan ulang 04a–04d dengan versi pipeline yang menyimpan model objects.")

        st.divider()
        menu = st.radio("**Input Data Baru:**", [
            "📁 File JSON Instagram",
            "📄 File CSV",
            "✏️ Teks Manual",
        ])
        st.divider()
        st.caption(f"📂 Model dari:\n`...\\{os.path.basename(BASE_DIR)}`")

    # ── Judul
    st.title("🔍 Analisis Cyberbullying — Data Baru")
    st.markdown("""
    Upload komentar Instagram **baru** untuk dianalisis menggunakan model yang sudah dilatih.  
    ✅ Model **tidak dilatih ulang** — langsung predict menggunakan 3 model dari checkpoint.
    Model utama: **Hybrid Ensemble+GNN** (sesuai proposal PDP).
    """)

    if not tfidf_ck:
        st.error("❌ Checkpoint model tidak ditemukan di:\n`" + BASE_DIR + "`\n\n"
                 "Pastikan pipeline **04a → 04b → 04c → 04d** sudah dijalankan.")
        return

    # ─────────────────────────────────────────────
    # MODE 1: JSON Instagram
    # ─────────────────────────────────────────────
    if "JSON" in menu:
        if st.session_state.get("_last_menu") != "JSON":
            st.session_state.pop("df_result", None)
            st.session_state["_last_menu"] = "JSON"
        st.subheader("📁 Upload File JSON Instagram")
        st.info("Format sama persis dengan input pipeline — file JSON mentah "
                "hasil ekspor Instagram. Komentar balasan (answers) ikut diproses otomatis.")

        uploaded_files = st.file_uploader(
            "Pilih file JSON (bisa lebih dari satu):",
            type=["json"], accept_multiple_files=True
        )

        if uploaded_files:
            all_rows = []
            for uf in uploaded_files:
                try:
                    rows = parse_json_instagram(uf)
                    for r in rows:
                        r["sumber"] = uf.name
                    all_rows.extend(rows)
                    st.success(f"✅ `{uf.name}` — {len(rows):,} komentar (termasuk balasan)")
                except Exception as ex:
                    st.error(f"❌ Gagal baca `{uf.name}`: {ex}")

            if all_rows:
                df_input = pd.DataFrame(all_rows)
                # Buang yang kosong
                df_input = df_input[df_input["teks_asli"].str.strip().ne("")]
                df_input = df_input.reset_index(drop=True)

                st.caption(f"Total **{len(df_input):,} komentar** siap dianalisis")

                with st.expander("👁️ Preview data input (10 baris pertama)"):
                    st.dataframe(df_input.head(10), use_container_width=True)

                if st.button("▶️ Analisis Sekarang", type="primary"):
                    with st.spinner(f"⏳ Menganalisis {len(df_input):,} komentar..."):
                        df_result = predict_new(
                            texts_raw     = df_input["teks_asli"].tolist(),
                            tfidf_ck      = tfidf_ck,
                            gnn_ck        = gnn_ck,
                            hybrid_ck     = hybrid_ck,
                            owners        = df_input["owner_id"].tolist(),
                            node_features = node_features,
                        )
                        # Gabungkan metadata
                        for col in ["username", "owner_id", "created_at",
                                    "likes", "sumber"]:
                            if col in df_input.columns:
                                df_result.insert(0, col, df_input[col].values)
                        st.session_state["df_result"] = df_result

                if "df_result" in st.session_state:
                    show_hasil(st.session_state["df_result"])

    # ─────────────────────────────────────────────
    # MODE 2: CSV
    # ─────────────────────────────────────────────
    elif "CSV" in menu:
        if st.session_state.get("_last_menu") != "CSV":
            st.session_state.pop("df_result", None)
            st.session_state["_last_menu"] = "CSV"
        st.subheader("📄 Upload File CSV")
        st.info("File CSV minimal harus punya satu kolom berisi teks komentar.")

        uploaded = st.file_uploader("Pilih file CSV:", type=["csv"])
        if uploaded:
            try:
                df_input = pd.read_csv(uploaded, encoding="utf-8")
                st.success(f"✅ {len(df_input):,} baris dimuat")

                with st.expander("👁️ Preview data"):
                    st.dataframe(df_input.head(10), use_container_width=True)

                col1, col2 = st.columns(2)
                text_col  = col1.selectbox("Kolom teks komentar:", df_input.columns.tolist())
                owner_opts = ["— (tidak ada)"] + df_input.columns.tolist()
                owner_col = col2.selectbox("Kolom owner/username (opsional):", owner_opts)

                if st.button("▶️ Analisis Sekarang", type="primary"):
                    texts  = df_input[text_col].fillna("").astype(str).tolist()
                    owners = (df_input[owner_col].astype(str).tolist()
                              if owner_col != "— (tidak ada)" else None)

                    with st.spinner(f"⏳ Menganalisis {len(texts):,} baris..."):
                        df_result = predict_new(
                            texts_raw     = texts,
                            tfidf_ck      = tfidf_ck,
                            gnn_ck        = gnn_ck,
                            hybrid_ck     = hybrid_ck,
                            owners        = owners,
                            node_features = node_features,
                        )
                        # Gabungkan kolom asli
                        for col in df_input.columns:
                            if col not in df_result.columns:
                                df_result.insert(0, col, df_input[col].values)
                        st.session_state["df_result"] = df_result

                if "df_result" in st.session_state:
                    show_hasil(st.session_state["df_result"])

            except Exception as ex:
                st.error(f"❌ Gagal baca CSV: {ex}")

    # ─────────────────────────────────────────────
    # MODE 3: Teks Manual
    # ─────────────────────────────────────────────
    elif "Manual" in menu:
        if st.session_state.get("_last_menu") != "Manual":
            st.session_state.pop("df_result", None)
            st.session_state["_last_menu"] = "Manual"
        st.subheader("✏️ Input Teks Manual")
        st.info("Satu komentar per baris. Cocok untuk pengujian cepat.")

        teks_input = st.text_area(
            "Ketik atau paste komentar:",
            height=200,
            placeholder="Contoh:\n"
                        "Dasar goblok, kerja aja ga bisa!\n"
                        "Bagus banget kontennya, terus berkarya ya 🙏\n"
                        "Mati aja lo, ga ada gunanya!"
        )

        if st.button("▶️ Analisis", type="primary") and teks_input.strip():
            lines = [l.strip() for l in teks_input.split("\n") if l.strip()]
            with st.spinner(f"⏳ Menganalisis {len(lines)} komentar..."):
                df_result = predict_new(
                    texts_raw = lines,
                    tfidf_ck  = tfidf_ck,
                    gnn_ck    = gnn_ck,
                    hybrid_ck = hybrid_ck,
                )
                st.session_state["df_result"] = df_result

        if "df_result" in st.session_state:
            show_hasil(st.session_state["df_result"])


if __name__ == "__main__":
    main()
