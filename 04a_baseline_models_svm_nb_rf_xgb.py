"""
import os
TAHAP 4 — PELATIHAN MODEL KLASIFIKASI CYBERBULLYING
Model yang DIBANDINGKAN dalam artikel (3 model sesuai proposal PDP):
  1. XGBoost                     - TF-IDF + Gradient Boosting (komponen ensemble teks)
  2. GNN (Relasi Aktor Saja)     - Fitur graf only, implementasi manual NumPy
  3. Hybrid Ensemble+GNN (Usulan)- Integrasi sinyal teks + graf, meta-learner stacking

Model pendukung internal (dilatih untuk keperluan meta-learner Hybrid, TIDAK dilaporkan
sebagai model perbandingan di artikel):
  - SVM (Baseline)               - digunakan sebagai base learner di stacking Hybrid
  - Naive Bayes (Baseline)       - digunakan sebagai base learner di stacking Hybrid
  - Random Forest                - digunakan sebagai base learner di stacking Hybrid
  - LSTM (Tunggal)               - digunakan sebagai base learner di stacking Hybrid

Catatan metodologis penting:
  - Karena keterbatasan ruang disk pada environment komputasi, LSTM dan GNN diimplementasikan
    secara manual menggunakan NumPy (forward & backward pass eksplisit dengan backpropagation
    through time untuk LSTM, dan message-passing manual untuk GNN), BUKAN menggunakan
    framework deep learning (PyTorch/TensorFlow). Implementasi ini valid secara matematis
    namun dioptimasi untuk kebutuhan riset skala kecil, bukan produksi.
  - Label cyberbullying dihasilkan melalui pendekatan lexicon-based weak supervision (lihat
    Tahap 2), bukan anotasi manual oleh ahli forensik/linguistik. Ini adalah keterbatasan
    metodologis yang diungkapkan secara eksplisit dalam artikel.
  - SMOTE diterapkan HANYA pada data latih (train set) untuk menghindari data leakage.
"""

import os
import csv
import numpy as np
import json as jsonlib
from collections import defaultdict

np.random.seed(42)

# ── SESUAIKAN PATH INI DENGAN LOKASI FOLDER KERJA ANDA ──────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
# ─────────────────────────────────────────────────────────────────────────────
LABELED_CSV = os.path.join(BASE_DIR, "labeled_comments.csv")
NODES_CSV   = os.path.join(BASE_DIR, "actor_nodes.csv")
OUT_RESULTS = os.path.join(BASE_DIR, "model_results.json")

# ─────────────────────────────────────────────────────────────
# 0. MUAT DATA
# ─────────────────────────────────────────────────────────────

with open(LABELED_CSV, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

with open(NODES_CSV, encoding="utf-8") as f:
    node_rows = list(csv.DictReader(f))
node_by_owner = {n["owner_id"]: n for n in node_rows}

texts  = [r["clean_text"] for r in rows]
labels = np.array([int(r["is_cyberbullying"]) for r in rows])
owners = [r["owner_id"] for r in rows]

print(f"Total sampel: {len(rows)} | CB: {labels.sum()} ({labels.mean()*100:.1f}%)")

# ─────────────────────────────────────────────────────────────
# 1. SPLIT TRAIN/TEST (STRATIFIED, 80:20)
# ─────────────────────────────────────────────────────────────

from sklearn.model_selection import train_test_split

idx = np.arange(len(rows))
idx_train, idx_test = train_test_split(
    idx, test_size=0.2, stratify=labels, random_state=42
)

print(f"Train: {len(idx_train)} ({labels[idx_train].sum()} CB) | "
      f"Test: {len(idx_test)} ({labels[idx_test].sum()} CB)")

texts_train  = [texts[i] for i in idx_train]
texts_test   = [texts[i] for i in idx_test]
y_train      = labels[idx_train]
y_test       = labels[idx_test]
owners_train = [owners[i] for i in idx_train]
owners_test  = [owners[i] for i in idx_test]

# ─────────────────────────────────────────────────────────────
# 2. FITUR TEKS: TF-IDF
# ─────────────────────────────────────────────────────────────

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
X_train_tfidf = vectorizer.fit_transform(texts_train)
X_test_tfidf  = vectorizer.transform(texts_test)

print(f"TF-IDF shape train: {X_train_tfidf.shape}, test: {X_test_tfidf.shape}")

# SMOTE hanya pada data latih
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smote.fit_resample(X_train_tfidf, y_train)
print(f"Setelah SMOTE pada train set: {X_train_sm.shape[0]} sampel "
      f"({y_train_sm.sum()} CB, {(y_train_sm==0).sum()} non-CB)")

# ─────────────────────────────────────────────────────────────
# 3. METRIK EVALUASI STANDAR
# ─────────────────────────────────────────────────────────────

from sklearn.metrics import (precision_score, recall_score, f1_score,
                              accuracy_score, confusion_matrix, roc_auc_score)

def evaluate(y_true, y_pred, y_prob=None):
    out = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        try:
            out["auc_roc"] = round(roc_auc_score(y_true, y_prob), 4)
        except Exception:
            out["auc_roc"] = None
    cm = confusion_matrix(y_true, y_pred)
    out["confusion_matrix"] = cm.tolist()
    return out

results = {}

# ─────────────────────────────────────────────────────────────
# MODEL 1: SVM (Baseline)
# ─────────────────────────────────────────────────────────────

print("\n[1/4] Melatih SVM (base learner internal)...")
from sklearn.svm import LinearSVC, SVC

svm_model = SVC(kernel="linear", probability=True, random_state=42, class_weight=None)
svm_model.fit(X_train_sm, y_train_sm)
svm_pred = svm_model.predict(X_test_tfidf)
svm_prob = svm_model.predict_proba(X_test_tfidf)[:, 1]
results["SVM"] = evaluate(y_test, svm_pred, svm_prob)
print(f"  F1: {results['SVM']['f1_score']} | Precision: {results['SVM']['precision']} | Recall: {results['SVM']['recall']}")

# ─────────────────────────────────────────────────────────────
# MODEL 2: Naive Bayes (Baseline)
# ─────────────────────────────────────────────────────────────

print("\n[2/4] Melatih Naive Bayes (base learner internal)...")
from sklearn.naive_bayes import MultinomialNB

nb_model = MultinomialNB()
nb_model.fit(X_train_sm, y_train_sm)
nb_pred = nb_model.predict(X_test_tfidf)
nb_prob = nb_model.predict_proba(X_test_tfidf)[:, 1]
results["Naive Bayes"] = evaluate(y_test, nb_pred, nb_prob)
print(f"  F1: {results['Naive Bayes']['f1_score']} | Precision: {results['Naive Bayes']['precision']} | Recall: {results['Naive Bayes']['recall']}")

# ─────────────────────────────────────────────────────────────
# MODEL 4: Random Forest
# ─────────────────────────────────────────────────────────────

print("\n[3/4] Melatih Random Forest (base learner internal)...")
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
rf_model.fit(X_train_sm, y_train_sm)
rf_pred = rf_model.predict(X_test_tfidf)
rf_prob = rf_model.predict_proba(X_test_tfidf)[:, 1]
results["Random Forest"] = evaluate(y_test, rf_pred, rf_prob)
print(f"  F1: {results['Random Forest']['f1_score']} | Precision: {results['Random Forest']['precision']} | Recall: {results['Random Forest']['recall']}")

# ─────────────────────────────────────────────────────────────
# MODEL 5: XGBoost
# ─────────────────────────────────────────────────────────────

print("\n[4/4] Melatih XGBoost (model utama berbasis teks)...")
import xgboost as xgb

xgb_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    use_label_encoder=False, eval_metric="logloss", random_state=42
)
xgb_model.fit(X_train_sm, y_train_sm)
xgb_pred = xgb_model.predict(X_test_tfidf)
xgb_prob = xgb_model.predict_proba(X_test_tfidf)[:, 1]
results["XGBoost"] = evaluate(y_test, xgb_pred, xgb_prob)
print(f"  F1: {results['XGBoost']['f1_score']} | Precision: {results['XGBoost']['precision']} | Recall: {results['XGBoost']['recall']}")

# Simpan vectorizer & label test untuk dipakai tahap LSTM/GNN/Hybrid
import pickle
with open(os.path.join(BASE_DIR, "_checkpoint_tfidf.pkl"), "wb") as f:
    pickle.dump({
        "vectorizer": vectorizer,
        # ── Model objects (dibutuhkan untuk prediksi data baru) ──
        "svm_model": svm_model,
        "nb_model":  nb_model,
        "rf_model":  rf_model,
        "xgb_model": xgb_model,
        # ── Data split & prediksi pada test set ──
        "X_train_tfidf": X_train_tfidf, "X_test_tfidf": X_test_tfidf,
        "X_train_sm": X_train_sm, "y_train_sm": y_train_sm,
        "y_train": y_train, "y_test": y_test,
        "idx_train": idx_train, "idx_test": idx_test,
        "texts_train": texts_train, "texts_test": texts_test,
        "owners_train": owners_train, "owners_test": owners_test,
        "svm_prob": svm_prob, "nb_prob": nb_prob, "rf_prob": rf_prob, "xgb_prob": xgb_prob,
        "svm_pred": svm_pred, "nb_pred": nb_pred, "rf_pred": rf_pred, "xgb_pred": xgb_pred,
    }, f)

with open(os.path.join(BASE_DIR, "_checkpoint_results.json"), "w") as f:
    jsonlib.dump(results, f, indent=2)

print("\n✓ Checkpoint tahap 1 (4 model baseline) tersimpan.")
print(jsonlib.dumps({k: {m: v for m, v in r.items() if m != 'confusion_matrix'} for k, r in results.items()}, indent=2))
