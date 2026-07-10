"""
import os
TAHAP 4C — MODEL 6: GNN (Relasi Aktor Saja) — Implementasi Manual NumPy
Graph Neural Network sederhana berbasis message-passing manual yang HANYA menggunakan
fitur graf relasi aktor (TIDAK menggunakan konten teks sama sekali), untuk mengukur
sejauh mana posisi struktural seorang aktor dalam jaringan interaksi saja dapat
memprediksi kemungkinan keterlibatan dalam cyberbullying.

Arsitektur: Node feature (atribut graf) -> 2x Graph Convolution layer (message passing
            manual: agregasi mean dari tetangga + transformasi linear + ReLU) -> Dense (sigmoid)

Catatan: Model ini dilatih pada level KOMENTAR, dengan fitur node graf dari AKTOR yang
membuat komentar tersebut. Komentar dari aktor yang sama berbagi fitur graf yang sama
(reflecting that this model captures actor-level structural signal, not content signal).
"""

import os
import csv, pickle, json as jsonlib
import numpy as np
import networkx as nx
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score,
                              confusion_matrix, roc_auc_score)

np.random.seed(42)

# ── SESUAIKAN PATH INI DENGAN LOKASI FOLDER KERJA ANDA ──────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
# ─────────────────────────────────────────────────────────────────────────────
with open(os.path.join(BASE_DIR, "_checkpoint_tfidf.pkl"), "rb") as f:
    ck = pickle.load(f)

owners_train = ck["owners_train"]
owners_test  = ck["owners_test"]
y_train      = ck["y_train"]
y_test       = ck["y_test"]

with open(os.path.join(BASE_DIR, "actor_nodes.csv"), encoding="utf-8") as f:
    node_rows = list(csv.DictReader(f))
node_by_owner = {n["owner_id"]: n for n in node_rows}

with open(os.path.join(BASE_DIR, "actor_edges.csv"), encoding="utf-8") as f:
    edge_rows = list(csv.DictReader(f))

# ─────────────────────────────────────────────────────────────
# 1. BANGUN GRAF UNTUK MESSAGE PASSING
# ─────────────────────────────────────────────────────────────

G = nx.Graph()
for e in edge_rows:
    G.add_edge(e["source_owner"], e["target_owner"])

all_actors = list(set(owners_train) | set(owners_test))
for a in all_actors:
    if a not in G:
        G.add_node(a)

actor_list = list(G.nodes())
actor_to_idx = {a: i for i, a in enumerate(actor_list)}
N = len(actor_list)
print(f"Jumlah node graf untuk GNN: {N}")

# ─────────────────────────────────────────────────────────────
# 2. FITUR NODE AWAL (dari atribut graf yang sudah dihitung di Tahap 3)
# ─────────────────────────────────────────────────────────────

FEAT_DIM = 6  # in_degree, out_degree, degree_cent, betweenness, closeness, clustering

def get_node_features(owner_id):
    n = node_by_owner.get(owner_id)
    if n is None:
        return np.zeros(FEAT_DIM)
    return np.array([
        float(n.get("in_degree", 0) or 0),
        float(n.get("out_degree", 0) or 0),
        float(n.get("degree_centrality", 0) or 0),
        float(n.get("betweenness_centrality", 0) or 0),
        float(n.get("closeness_centrality", 0) or 0),
        float(n.get("clustering_coefficient", 0) or 0),
    ])

X_node = np.zeros((N, FEAT_DIM))
for a in actor_list:
    X_node[actor_to_idx[a]] = get_node_features(a)

# Normalisasi (z-score) per kolom fitur
mu = X_node.mean(axis=0)
sigma = X_node.std(axis=0) + 1e-7
X_node_norm = (X_node - mu) / sigma

# ─────────────────────────────────────────────────────────────
# 3. MATRIKS ADJACENCY TERNORMALISASI (UNTUK MEAN AGGREGATION)
# ─────────────────────────────────────────────────────────────

from scipy import sparse

adj_list = {actor_to_idx[a]: [] for a in actor_list}
for e in edge_rows:
    if e["source_owner"] in actor_to_idx and e["target_owner"] in actor_to_idx:
        i, j = actor_to_idx[e["source_owner"]], actor_to_idx[e["target_owner"]]
        adj_list[i].append(j)
        adj_list[j].append(i)

# Bangun sparse normalized adjacency (mean aggregation incl. self-loop): A_hat = D^-1 (A + I)
rows_idx, cols_idx = [], []
for i in range(N):
    neighbors = adj_list[i] + [i]
    for nb in neighbors:
        rows_idx.append(i)
        cols_idx.append(nb)
data = np.ones(len(rows_idx))
A_raw = sparse.csr_matrix((data, (rows_idx, cols_idx)), shape=(N, N))
deg = np.array(A_raw.sum(axis=1)).flatten()
deg[deg == 0] = 1
D_inv = sparse.diags(1.0 / deg)
A_hat = D_inv @ A_raw          # row-normalized -> mean aggregation operator
A_hat_T = A_hat.T.tocsr()      # transpose, untuk backward pass (transpose of mean-agg operator)

def mean_aggregate(X):
    return A_hat @ X

def mean_aggregate_transpose(dOut):
    """Backward pass dari mean_aggregate: distribusi gradien via transpose operator."""
    return A_hat_T @ dOut

# ─────────────────────────────────────────────────────────────
# 4. GRAPH CONVOLUTION LAYERS (2 layer, manual)
# ─────────────────────────────────────────────────────────────

HIDDEN1 = 16
HIDDEN2 = 8

def xavier(shape):
    limit = np.sqrt(6 / sum(shape))
    return np.random.uniform(-limit, limit, shape)

W1 = xavier((FEAT_DIM, HIDDEN1))
b1 = np.zeros(HIDDEN1)
W2 = xavier((HIDDEN1, HIDDEN2))
b2 = np.zeros(HIDDEN2)
W3 = xavier((HIDDEN2, 1))
b3 = np.zeros(1)

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

def gnn_forward(X):
    # Layer 1: aggregate -> linear -> relu
    A1 = mean_aggregate(X)
    Z1 = A1 @ W1 + b1
    H1 = relu(Z1)
    # Layer 2: aggregate -> linear -> relu
    A2 = mean_aggregate(H1)
    Z2 = A2 @ W2 + b2
    H2 = relu(Z2)
    # Output layer (per-node, tanpa aggregation lagi)
    logit = H2 @ W3 + b3
    prob = sigmoid(logit)
    cache = {"X": X, "A1": A1, "Z1": Z1, "H1": H1, "A2": A2, "Z2": Z2, "H2": H2, "logit": logit, "prob": prob}
    return prob, cache

def gnn_backward(cache, y_full, mask, lr=0.05):
    global W1, b1, W2, b2, W3, b3
    N_ = cache["prob"].shape[0]
    y_col = y_full.reshape(-1, 1)
    mask_col = mask.reshape(-1, 1)

    n_labeled = mask.sum()
    # dL/dlogit  (N, 1)
    dlogit = mask_col * (cache["prob"] - y_col) / max(n_labeled, 1)

    # Output layer: logit = H2 @ W3 + b3
    dW3 = cache["H2"].T @ dlogit          # (HIDDEN2, 1)
    db3 = dlogit.sum(axis=0)              # (1,)
    dH2 = dlogit @ W3.T                   # (N, HIDDEN2)

    # H2 = relu(Z2)  ->  Z2 = A2 @ W2 + b2  (A2 = mean_aggregate(H1))
    dZ2 = dH2 * (cache["Z2"] > 0)         # (N, HIDDEN2)
    dW2 = cache["A2"].T @ dZ2             # (HIDDEN1, HIDDEN2)
    db2 = dZ2.sum(axis=0)                 # (HIDDEN2,)
    dA2 = dZ2 @ W2.T                      # (N, HIDDEN1)  <- gradient wrt aggregated H1

    # Backward through mean_aggregate (A2 = mean_aggregate(H1)):
    # gradien didistribusikan kembali via transpose dari operator agregasi (vectorized, sparse)
    dH1 = mean_aggregate_transpose(dA2)   # (N, HIDDEN1)

    # H1 = relu(Z1)  ->  Z1 = A1 @ W1 + b1  (A1 = mean_aggregate(X))
    dZ1 = dH1 * (cache["Z1"] > 0)         # (N, HIDDEN1)
    dW1 = cache["A1"].T @ dZ1             # (FEAT_DIM, HIDDEN1)
    db1 = dZ1.sum(axis=0)                 # (HIDDEN1,)

    # Gradient norm clipping global
    all_g = [dW1, db1, dW2, db2, dW3, db3]
    total_norm = np.sqrt(sum(np.sum(g**2) for g in all_g))
    clip_norm = 2.0
    scale = clip_norm / (total_norm + 1e-7) if total_norm > clip_norm else 1.0

    W1 -= lr * dW1 * scale
    b1 -= lr * db1 * scale
    W2 -= lr * dW2 * scale
    b2 -= lr * db2 * scale
    W3 -= lr * dW3 * scale
    b3 -= lr * db3 * scale

# ─────────────────────────────────────────────────────────────
# 5. SIAPKAN LABEL PER-NODE (transductive: gunakan label mayoritas komentar aktor di TRAIN saja)
# ─────────────────────────────────────────────────────────────

y_full = np.zeros(N)
mask_train = np.zeros(N, dtype=bool)
mask_test  = np.zeros(N, dtype=bool)

actor_label_train = {}
for o, y in zip(owners_train, y_train):
    actor_label_train.setdefault(o, []).append(y)

for o, ys in actor_label_train.items():
    if o in actor_to_idx:
        idx = actor_to_idx[o]
        y_full[idx] = 1 if np.mean(ys) >= 0.5 else 0
        mask_train[idx] = True

test_actor_set = set(owners_test)
for o in test_actor_set:
    if o in actor_to_idx:
        mask_test[actor_to_idx[o]] = True

print(f"Node berlabel TRAIN: {mask_train.sum()}, node TEST: {mask_test.sum()}")

# ─────────────────────────────────────────────────────────────
# 6. TRAINING LOOP
# ─────────────────────────────────────────────────────────────

print("\nMelatih GNN manual (NumPy, message-passing 2-layer)...")
EPOCHS = 60
LR = 0.1
best_loss = np.inf
patience = 0

for epoch in range(EPOCHS):
    prob, cache = gnn_forward(X_node_norm)
    eps = 1e-7
    p = prob.flatten()
    loss_terms = -(y_full * np.log(p + eps) + (1 - y_full) * np.log(1 - p + eps))
    loss = (loss_terms * mask_train).sum() / max(mask_train.sum(), 1)

    gnn_backward(cache, y_full, mask_train.astype(float), lr=LR)

    if epoch % 10 == 0 or epoch == EPOCHS - 1:
        print(f"  Epoch {epoch+1}/{EPOCHS} - loss: {loss:.4f}")

    if loss < best_loss - 1e-5:
        best_loss = loss
        patience = 0
    else:
        patience += 1
        LR *= 0.95

# ─────────────────────────────────────────────────────────────
# 7. EVALUASI: prediksi per KOMENTAR test = prediksi node aktor pembuatnya
# ─────────────────────────────────────────────────────────────

prob_final, _ = gnn_forward(X_node_norm)
prob_final = prob_final.flatten()

gnn_prob_per_comment = np.array([
    prob_final[actor_to_idx[o]] if o in actor_to_idx else 0.0
    for o in owners_test
])

# Threshold default 0.5 tidak adil untuk distribusi probabilitas yang condong rendah
# akibat ketidakseimbangan ekstrem pada level node graf. Cari threshold optimal
# berdasarkan F1 pada data TRAIN (bukan test, untuk menghindari data leakage).
train_actor_probs = np.array([
    prob_final[actor_to_idx[o]] if o in actor_to_idx else 0.0
    for o in owners_train
])

best_thresh, best_f1_train = 0.5, -1
for thresh in np.arange(0.05, 0.55, 0.01):
    pred_t = (train_actor_probs >= thresh).astype(int)
    f1_t = f1_score(y_train, pred_t, zero_division=0)
    if f1_t > best_f1_train:
        best_f1_train = f1_t
        best_thresh = thresh

print(f"\nThreshold optimal (dari F1 pada train set): {best_thresh:.2f} (F1 train: {best_f1_train:.4f})")

gnn_pred_per_comment = (gnn_prob_per_comment >= best_thresh).astype(int)

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, roc_auc_score

result = {
    "accuracy": round(accuracy_score(y_test, gnn_pred_per_comment), 4),
    "precision": round(precision_score(y_test, gnn_pred_per_comment, zero_division=0), 4),
    "recall": round(recall_score(y_test, gnn_pred_per_comment, zero_division=0), 4),
    "f1_score": round(f1_score(y_test, gnn_pred_per_comment, zero_division=0), 4),
    "auc_roc": round(roc_auc_score(y_test, gnn_prob_per_comment), 4) if len(set(y_test)) > 1 else None,
    "confusion_matrix": confusion_matrix(y_test, gnn_pred_per_comment).tolist(),
}
print("\nHasil evaluasi GNN (Relasi Aktor Saja):")
print(jsonlib.dumps(result, indent=2))

with open(os.path.join(BASE_DIR, "_checkpoint_results.json")) as f:
    all_results = jsonlib.load(f)
all_results["GNN"] = result
with open(os.path.join(BASE_DIR, "_checkpoint_results.json"), "w") as f:
    jsonlib.dump(all_results, f, indent=2)

with open(os.path.join(BASE_DIR, "_checkpoint_gnn_prob.pkl"), "wb") as f:
    pickle.dump({
        # ── Bobot GNN (dibutuhkan untuk prediksi aktor baru) ──
        "W1": W1, "W2": W2, "b1": b1, "b2": b2,
        "actor_to_idx": actor_to_idx,
        # ── Probabilitas per komentar/aktor (hasil pada data lama) ──
        "gnn_prob_per_comment": gnn_prob_per_comment,
        "gnn_pred_per_comment": gnn_pred_per_comment,
        "prob_final": prob_final,
    }, f)

print("\n✓ Model GNN (Relasi Aktor Saja, manual NumPy) selesai dan tersimpan.")
