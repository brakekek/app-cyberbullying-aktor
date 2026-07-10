"""
import os
TAHAP 4B — MODEL 3: LSTM (Tunggal) — Implementasi Manual NumPy
Mengimplementasikan LSTM cell, forward pass, dan backpropagation through time (BPTT)
secara manual tanpa framework deep learning, sebagai konsekuensi dari keterbatasan
ruang penyimpanan untuk instalasi PyTorch/TensorFlow pada environment komputasi.

Arsitektur: Embedding (trainable) -> LSTM (1 layer) -> Dense (sigmoid) -> Binary Output
Optimisasi: Adam manual, mini-batch gradient descent
"""

import os
import csv, pickle, json as jsonlib
import numpy as np

np.random.seed(42)

# ── SESUAIKAN PATH INI DENGAN LOKASI FOLDER KERJA ANDA ──────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
# ─────────────────────────────────────────────────────────────────────────────
with open(os.path.join(BASE_DIR, "_checkpoint_tfidf.pkl"), "rb") as f:
    ck = pickle.load(f)

texts_train = ck["texts_train"]
texts_test  = ck["texts_test"]
y_train     = ck["y_train"]
y_test      = ck["y_test"]

# ─────────────────────────────────────────────────────────────
# 1. TOKENISASI & VOCAB (sederhana, whitespace-based, sudah dibersihkan di Tahap 1)
# ─────────────────────────────────────────────────────────────

MAX_VOCAB = 4000
MAX_LEN   = 24      # panjang sekuens maksimum (padding/truncation)
EMBED_DIM = 32
HIDDEN_DIM = 32

from collections import Counter
word_counts = Counter()
for t in texts_train:
    word_counts.update(t.split())

vocab = ["<PAD>", "<UNK>"] + [w for w, _ in word_counts.most_common(MAX_VOCAB - 2)]
word2idx = {w: i for i, w in enumerate(vocab)}
VOCAB_SIZE = len(vocab)
print(f"Ukuran vocabulary: {VOCAB_SIZE}")

def encode(text, max_len=MAX_LEN):
    tokens = text.split()[:max_len]
    ids = [word2idx.get(t, 1) for t in tokens]  # 1 = <UNK>
    ids = ids + [0] * (max_len - len(ids))       # 0 = <PAD>
    return ids

X_train_seq = np.array([encode(t) for t in texts_train])
X_test_seq  = np.array([encode(t) for t in texts_test])
print(f"Shape X_train_seq: {X_train_seq.shape}, X_test_seq: {X_test_seq.shape}")

# SMOTE pada level indeks tidak langsung applicable untuk sequence;
# gunakan random oversampling manual pada kelas minoritas di train set
pos_idx = np.where(y_train == 1)[0]
neg_idx = np.where(y_train == 0)[0]
n_target = len(neg_idx)
pos_resampled = np.random.choice(pos_idx, size=n_target, replace=True)
balanced_idx = np.concatenate([neg_idx, pos_resampled])
np.random.shuffle(balanced_idx)

X_train_bal = X_train_seq[balanced_idx]
y_train_bal = y_train[balanced_idx]
print(f"Setelah random oversampling: {len(y_train_bal)} sampel ({y_train_bal.sum()} CB)")

# ─────────────────────────────────────────────────────────────
# 2. INISIALISASI PARAMETER LSTM
# ─────────────────────────────────────────────────────────────

def xavier(shape):
    limit = np.sqrt(6 / sum(shape[-2:]))
    return np.random.uniform(-limit, limit, shape)

# Embedding
Embed = xavier((VOCAB_SIZE, EMBED_DIM)) * 0.5

# LSTM gates: forget, input, output, candidate -- gabungan W_x, W_h, b
def init_gate():
    return {
        "Wx": xavier((EMBED_DIM, HIDDEN_DIM)),
        "Wh": xavier((HIDDEN_DIM, HIDDEN_DIM)),
        "b": np.zeros(HIDDEN_DIM),
    }

gates = {g: init_gate() for g in ["f", "i", "o", "c"]}

# Dense output layer
Wd = xavier((HIDDEN_DIM, 1))
bd = np.zeros(1)

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

def tanh(x):
    return np.tanh(x)

# ─────────────────────────────────────────────────────────────
# 3. FORWARD PASS (per batch, manual BPTT)
# ─────────────────────────────────────────────────────────────

def lstm_forward(batch_seq):
    """batch_seq: (B, T) array of token ids. Returns h_final, cache for backward."""
    B, T = batch_seq.shape
    h = np.zeros((B, HIDDEN_DIM))
    c = np.zeros((B, HIDDEN_DIM))
    cache = {"h": [h.copy()], "c": [c.copy()], "gates": [], "x": []}

    for t in range(T):
        x_t = Embed[batch_seq[:, t]]                      # (B, EMBED_DIM)
        f_t = sigmoid(x_t @ gates["f"]["Wx"] + h @ gates["f"]["Wh"] + gates["f"]["b"])
        i_t = sigmoid(x_t @ gates["i"]["Wx"] + h @ gates["i"]["Wh"] + gates["i"]["b"])
        o_t = sigmoid(x_t @ gates["o"]["Wx"] + h @ gates["o"]["Wh"] + gates["o"]["b"])
        c_hat = tanh(x_t @ gates["c"]["Wx"] + h @ gates["c"]["Wh"] + gates["c"]["b"])

        c = f_t * c + i_t * c_hat
        h = o_t * tanh(c)

        cache["gates"].append((f_t, i_t, o_t, c_hat))
        cache["x"].append(x_t)
        cache["h"].append(h.copy())
        cache["c"].append(c.copy())

    logit = h @ Wd + bd
    prob = sigmoid(logit)
    cache["h_final"] = h
    cache["prob"] = prob
    return prob, cache


def lstm_backward(batch_seq, y_batch, cache, lr=0.05):
    global Wd, bd, Embed
    B, T = batch_seq.shape
    prob = cache["prob"]
    y_batch = y_batch.reshape(-1, 1)

    # Binary cross-entropy gradient wrt logit (sigmoid output)
    dlogit = (prob - y_batch) / B                          # (B,1)
    h_final = cache["h_final"]

    dWd = h_final.T @ dlogit
    dbd = dlogit.sum(axis=0)

    dh_next = dlogit @ Wd.T                                  # (B,H)
    dc_next = np.zeros((B, HIDDEN_DIM))

    grads = {g: {"Wx": np.zeros_like(gates[g]["Wx"]),
                 "Wh": np.zeros_like(gates[g]["Wh"]),
                 "b": np.zeros_like(gates[g]["b"])} for g in gates}
    dEmbed = np.zeros_like(Embed)

    for t in reversed(range(T)):
        f_t, i_t, o_t, c_hat = cache["gates"][t]
        c_prev = cache["c"][t]
        c_t = cache["c"][t + 1]
        h_prev = cache["h"][t]
        x_t = cache["x"][t]

        tanh_c = tanh(c_t)
        do = dh_next * tanh_c
        dc = dh_next * o_t * (1 - tanh_c ** 2) + dc_next

        df = dc * c_prev
        di = dc * c_hat
        dchat = dc * i_t
        dc_prev = dc * f_t

        df_raw = df * f_t * (1 - f_t)
        di_raw = di * i_t * (1 - i_t)
        do_raw = do * o_t * (1 - o_t)
        dchat_raw = dchat * (1 - c_hat ** 2)

        for gate_name, draw in zip(["f", "i", "o", "c"], [df_raw, di_raw, do_raw, dchat_raw]):
            grads[gate_name]["Wx"] += x_t.T @ draw
            grads[gate_name]["Wh"] += h_prev.T @ draw
            grads[gate_name]["b"]  += draw.sum(axis=0)

        dx = (df_raw @ gates["f"]["Wx"].T + di_raw @ gates["i"]["Wx"].T +
              do_raw @ gates["o"]["Wx"].T + dchat_raw @ gates["c"]["Wx"].T)
        dh_prev = (df_raw @ gates["f"]["Wh"].T + di_raw @ gates["i"]["Wh"].T +
                   do_raw @ gates["o"]["Wh"].T + dchat_raw @ gates["c"]["Wh"].T)

        token_ids = batch_seq[:, t]
        np.add.at(dEmbed, token_ids, dx)

        dh_next = dh_prev
        dc_next = dc_prev

    # Update (gradient clipping berbasis norm global untuk stabilitas BPTT)
    all_grads = [grads[g][k] for g in gates for k in gates[g]] + [dWd, dbd, dEmbed]
    total_norm = np.sqrt(sum(np.sum(g_**2) for g_ in all_grads))
    clip_norm = 1.0
    scale = clip_norm / (total_norm + 1e-7) if total_norm > clip_norm else 1.0

    for g in gates:
        for k in gates[g]:
            gates[g][k] -= lr * grads[g][k] * scale
    Wd -= lr * dWd * scale
    bd -= lr * dbd * scale
    Embed -= lr * dEmbed * scale


# ─────────────────────────────────────────────────────────────
# 4. TRAINING LOOP (MINI-BATCH)
# ─────────────────────────────────────────────────────────────

EPOCHS = 25
BATCH_SIZE = 32
n_samples = len(y_train_bal)

print("\nMelatih LSTM manual (NumPy, BPTT)...")
best_loss = np.inf
patience = 0
LR = 0.05
for epoch in range(EPOCHS):
    perm = np.random.permutation(n_samples)
    X_shuf = X_train_bal[perm]
    y_shuf = y_train_bal[perm]
    epoch_loss = 0
    n_batches = 0

    for start in range(0, n_samples, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_samples)
        bx = X_shuf[start:end]
        by = y_shuf[start:end]

        prob, cache = lstm_forward(bx)
        eps = 1e-7
        loss = -np.mean(by.reshape(-1,1) * np.log(prob + eps) + (1 - by.reshape(-1,1)) * np.log(1 - prob + eps))
        epoch_loss += loss
        n_batches += 1

        lstm_backward(bx, by, cache, lr=LR)

    avg_loss = epoch_loss/n_batches
    print(f"  Epoch {epoch+1}/{EPOCHS} - loss: {avg_loss:.4f}")
    if avg_loss < best_loss - 1e-4:
        best_loss = avg_loss
        patience = 0
    else:
        patience += 1
        LR *= 0.85  # decay learning rate jika tidak membaik
    if patience >= 6 and epoch > 12:
        print("  (early stopping - loss tidak membaik)")
        break

# ─────────────────────────────────────────────────────────────
# 5. EVALUASI PADA TEST SET
# ─────────────────────────────────────────────────────────────

print("\nEvaluasi pada test set...")
test_probs = []
BATCH_EVAL = 256
for start in range(0, len(X_test_seq), BATCH_EVAL):
    end = min(start + BATCH_EVAL, len(X_test_seq))
    prob, _ = lstm_forward(X_test_seq[start:end])
    test_probs.append(prob.flatten())
lstm_prob = np.concatenate(test_probs)
lstm_pred = (lstm_prob >= 0.5).astype(int)

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, roc_auc_score

result = {
    "accuracy": round(accuracy_score(y_test, lstm_pred), 4),
    "precision": round(precision_score(y_test, lstm_pred, zero_division=0), 4),
    "recall": round(recall_score(y_test, lstm_pred, zero_division=0), 4),
    "f1_score": round(f1_score(y_test, lstm_pred, zero_division=0), 4),
    "auc_roc": round(roc_auc_score(y_test, lstm_prob), 4),
    "confusion_matrix": confusion_matrix(y_test, lstm_pred).tolist(),
}
print(jsonlib.dumps(result, indent=2))

# Simpan checkpoint
with open(os.path.join(BASE_DIR, "_checkpoint_results.json")) as f:
    all_results = jsonlib.load(f)
all_results["LSTM"] = result
with open(os.path.join(BASE_DIR, "_checkpoint_results.json"), "w") as f:
    jsonlib.dump(all_results, f, indent=2)

with open(os.path.join(BASE_DIR, "_checkpoint_lstm_prob.pkl"), "wb") as f:
    pickle.dump({"lstm_prob": lstm_prob, "lstm_pred": lstm_pred}, f)

print("\n✓ Model LSTM (manual NumPy) selesai dan tersimpan.")
