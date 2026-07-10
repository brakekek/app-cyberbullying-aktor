"""
import os
TAHAP 6 — PEMBUATAN VISUALISASI UNTUK ARTIKEL
Menghasilkan seluruh gambar (Gambar 2-7 pada artikel) yang divisualisasikan langsung
dari hasil pipeline nyata: data komentar berlabel, graf relasi aktor, dan hasil
evaluasi tiga model klasifikasi.

Output (disimpan ke working directory):
  1. graf_relasi_aktor.png         -> Gambar 4: Visualisasi graf relasi aktor
  2. chart_timeline_volume.png     -> Gambar 2: Volume komentar per bulan (timeline forensik)
  3. chart_distribusi_label.png    -> Gambar 3: Distribusi label CB + sub-tipe
  4. chart_perbandingan_model.png  -> Gambar 5: Perbandingan metrik 3 model
  5. chart_confusion_matrix.png    -> Gambar 6: Confusion matrix XGBoost vs Hybrid
  6. chart_feature_importance.png  -> Gambar 7: Feature importance meta-learner Hybrid

Dependensi: matplotlib, networkx, numpy
Input yang dibutuhkan (hasil tahap-tahap sebelumnya):
  - labeled_comments.csv      (dari 02_lexicon_labeling.py)
  - actor_nodes.csv           (dari 03_actor_graph_construction.py)
  - actor_edges.csv           (dari 03_actor_graph_construction.py)
  - _checkpoint_results.json  (dari 04a-04d, kumpulan metrik 3 model yang dibandingkan)
"""

import os
import csv
import json
import math
from collections import Counter
import datetime as dt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

# ── SESUAIKAN PATH INI DENGAN LOKASI FOLDER KERJA ANDA ──────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
OUT_DIR  = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams["font.family"] = "DejaVu Sans"

# ─────────────────────────────────────────────────────────────
# MUAT DATA YANG DIPERLUKAN
# ─────────────────────────────────────────────────────────────

with open(f"{BASE}/labeled_comments.csv", encoding="utf-8") as f:
    labeled_rows = list(csv.DictReader(f))

with open(f"{BASE}/actor_nodes.csv", encoding="utf-8") as f:
    node_rows = list(csv.DictReader(f))

with open(f"{BASE}/actor_edges.csv", encoding="utf-8") as f:
    edge_rows = list(csv.DictReader(f))

with open(f"{BASE}/_checkpoint_results.json") as f:
    model_results = json.load(f)

print(f"Data dimuat: {len(labeled_rows)} komentar, {len(node_rows)} aktor, "
      f"{len(edge_rows)} edge, {len(model_results)} model.")


# ─────────────────────────────────────────────────────────────
# GAMBAR 4 — VISUALISASI GRAF RELASI AKTOR
# ─────────────────────────────────────────────────────────────

def _prep_graph():
    """Helper bersama: bangun graf lengkap + lookup role/username."""
    node_role = {n["owner_id"]: n["role"] for n in node_rows}
    node_username = {n["owner_id"]: (n["username"] or n["owner_id"][-6:]) for n in node_rows}

    G = nx.Graph()
    for e in edge_rows:
        G.add_edge(e["source_owner"], e["target_owner"])

    return G, node_role, node_username


ROLE_COLORS = {
    "Ring Leader/Target Sentral": "#C0392B",
    "Aktor Kunci": "#D4AC0D",
    "Partisipan": "#2E86AB",
}
ROLE_LABEL_COLOR = {
    "Ring Leader/Target Sentral": "#7B241C",
    "Aktor Kunci": "#7D6608",
    "Partisipan": "#1B2631",
}
ROLE_FONT = {
    "Ring Leader/Target Sentral": (8, "bold"),
    "Aktor Kunci": (6.5, "bold"),
    "Partisipan": (5.5, "normal"),
}


def _legend_handles():
    return [
        plt.Line2D([0], [0], marker="o", color="w", label="Ring Leader/Target Sentral",
                    markerfacecolor=ROLE_COLORS["Ring Leader/Target Sentral"], markersize=11),
        plt.Line2D([0], [0], marker="o", color="w", label="Aktor Kunci",
                    markerfacecolor=ROLE_COLORS["Aktor Kunci"], markersize=11),
        plt.Line2D([0], [0], marker="o", color="w", label="Partisipan",
                    markerfacecolor=ROLE_COLORS["Partisipan"], markersize=9),
    ]


def build_graf_relasi_aktor_contoh_sederhana():
    """
    VERSI SEDERHANA — Menampilkan SATU contoh komponen berukuran sedang (idealnya
    10-15 aktor, memiliki 1 Ring Leader/Target Sentral) sebagai ilustrasi pola relasi
    yang mudah dibaca, alih-alih memaksakan seluruh 860 aktor dalam satu gambar.
    Layout menyerupai diagram jaringan sederhana: Ring Leader di tengah, garis jelas
    menunjukkan siapa membalas/menandai siapa, label nama besar dan tidak tumpang tindih.
    """
    G, node_role, node_username = _prep_graph()
    components = sorted(nx.connected_components(G), key=len, reverse=True)

    # Pilih komponen contoh: ukuran sedang (10-15 aktor), punya tepat 1 Ring Leader, dan
    # strukturnya mendekati pola "bintang" (rasio edge/node rendah) supaya garis relasi
    # tidak banyak bersilangan dan mudah diikuti secara visual.
    candidates = []
    for c in components:
        if 10 <= len(c) <= 15:
            roles = [node_role.get(n, "Partisipan") for n in c]
            if roles.count("Ring Leader/Target Sentral") == 1:
                sub_tmp = G.subgraph(c)
                ratio = sub_tmp.number_of_edges() / sub_tmp.number_of_nodes()
                candidates.append((ratio, c))
    candidate = min(candidates, key=lambda x: x[0])[1] if candidates else components[len(components) // 2]

    sub = G.subgraph(candidate)
    ring_leader = next((n for n in sub.nodes() if node_role.get(n) == "Ring Leader/Target Sentral"), None)

    fig, ax = plt.subplots(figsize=(9.5, 9.5), dpi=220)

    # Layout manual: Ring Leader tepat di tengah; aktor lain diurutkan melingkar
    # berdasarkan kedekatan koneksi (BFS dari Ring Leader) supaya garis antar-aktor
    # yang saling terhubung tidak banyak bersilangan satu sama lain.
    pos = {}
    others = [n for n in sub.nodes() if n != ring_leader]

    if ring_leader:
        pos[ring_leader] = (0, 0)
        # Urutkan others: yang terhubung langsung ke ring leader dulu, dikelompokkan
        # berdasarkan tetangga bersama agar yang "satu rombongan" saling berdekatan.
        direct = [n for n in others if sub.has_edge(ring_leader, n)]
        indirect = [n for n in others if n not in direct]
        # Urutkan indirect berdasarkan tetangga terdekat dalam 'direct' agar mengelompok
        def sort_key(n):
            neighbors_in_direct = [d for d in direct if sub.has_edge(n, d)]
            return direct.index(neighbors_in_direct[0]) if neighbors_in_direct else len(direct)
        indirect.sort(key=sort_key)
        ordered = direct + indirect
    else:
        ordered = others

    n_others = len(ordered)
    for i, n in enumerate(ordered):
        angle = 2 * math.pi * i / n_others - math.pi / 2  # mulai dari atas (jam 12)
        pos[n] = (math.cos(angle) * 1.7, math.sin(angle) * 1.7)

    colors = [ROLE_COLORS.get(node_role.get(n, "Partisipan"), "#2E86AB") for n in sub.nodes()]
    sizes = [3200 if n == ring_leader else 1500 for n in sub.nodes()]

    nx.draw_networkx_edges(sub, pos, ax=ax, edge_color="#999999", width=1.6, alpha=0.7)
    nx.draw_networkx_nodes(sub, pos, ax=ax, node_color=colors, node_size=sizes,
                            edgecolors="white", linewidths=2, alpha=0.95)

    labels = {n: node_username.get(n, str(n)[-6:]) for n in sub.nodes()}
    label_pos = {n: (x, y + (0.30 if n == ring_leader else 0.22)) for n, (x, y) in pos.items()}
    nx.draw_networkx_labels(sub, label_pos, labels=labels, font_size=11, font_weight="bold",
                             font_color="#222222", ax=ax)

    ax.set_title(
        "Contoh Pola Relasi Antar-Aktor\n"
        "(1 kelompok komentar yang saling berbalas/menandai, dari 230 kelompok serupa)",
        fontsize=14, fontweight="bold", pad=14,
    )
    ax.text(0, -2.15,
            "Garis menunjukkan: A membalas komentar B, atau A menandai (@mention) B.\n"
            "Lingkaran merah = aktor paling sering dibalas/ditandai dalam kelompok ini.",
            ha="center", fontsize=10, color="#555555", style="italic")

    ax.axis("off")
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.6, 2.4)
    ax.set_aspect("equal")
    ax.legend(handles=_legend_handles(), loc="upper right", fontsize=10, frameon=True,
              facecolor="white", framealpha=0.95)

    plt.tight_layout()
    out_path = f"{OUT_DIR}/graf_relasi_aktor.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Tersimpan: {out_path}  (contoh 1 komponen, {sub.number_of_nodes()} aktor)")


def build_ringkasan_struktur_graf():
    """
    VERSI RINGKAS — Alih-alih menggambar graf yang kompleks, sajikan ringkasan statistik
    struktur graf dalam dua panel sederhana yang mudah dibaca: (a) distribusi peran aktor,
    (b) distribusi ukuran kelompok/komponen. Cocok sebagai pengganti atau pelengkap
    visualisasi graf penuh bagi pembaca yang ingin gambaran cepat tanpa detail jaringan.
    """
    G, node_role, node_username = _prep_graph()
    components = sorted(nx.connected_components(G), key=len, reverse=True)

    role_counts = Counter(node_role.get(n, "Partisipan") for n in G.nodes())
    role_order = ["Ring Leader/Target Sentral", "Aktor Kunci", "Partisipan"]
    role_vals = [role_counts.get(r, 0) for r in role_order]
    role_colors_list = [ROLE_COLORS[r] for r in role_order]

    size_bins = {"2 aktor": 0, "3 aktor": 0, "4-9 aktor": 0, "10-19 aktor": 0, "≥20 aktor": 0}
    for c in components:
        n = len(c)
        if n == 2:
            size_bins["2 aktor"] += 1
        elif n == 3:
            size_bins["3 aktor"] += 1
        elif 4 <= n <= 9:
            size_bins["4-9 aktor"] += 1
        elif 10 <= n <= 19:
            size_bins["10-19 aktor"] += 1
        else:
            size_bins["≥20 aktor"] += 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=200)

    # Panel kiri: distribusi peran aktor
    ax1 = axes[0]
    bars = ax1.bar(["Ring Leader/\nTarget Sentral", "Aktor\nKunci", "Partisipan"], role_vals,
                    color=role_colors_list, edgecolor="white", width=0.6)
    for b, v in zip(bars, role_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(role_vals) * 0.02, f"{v}",
                  ha="center", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Jumlah Aktor", fontsize=10)
    ax1.set_title(f"Peran Aktor dalam Graf\n({G.number_of_nodes()} aktor terhubung)", fontsize=12, fontweight="bold")
    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.set_axisbelow(True)

    # Panel kanan: distribusi ukuran kelompok/komponen
    ax2 = axes[1]
    labels = list(size_bins.keys())
    vals = list(size_bins.values())
    bars2 = ax2.barh(labels, vals, color="#5B7FA6", edgecolor="white", height=0.6)
    for b, v in zip(bars2, vals):
        ax2.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2, f"{v}",
                  va="center", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Jumlah Kelompok (komponen)", fontsize=10)
    ax2.set_title(f"Ukuran Kelompok Komentar\n({len(components)} kelompok total)", fontsize=12, fontweight="bold")
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    out_path = f"{OUT_DIR}/ringkasan_struktur_graf.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Tersimpan: {out_path}")


# ─────────────────────────────────────────────────────────────
# GAMBAR 2 — VOLUME KOMENTAR PER BULAN (TIMELINE FORENSIK)
# ─────────────────────────────────────────────────────────────

def build_timeline_volume():
    month_total = Counter()
    month_cb = Counter()
    for r in labeled_rows:
        ts = dt.datetime.strptime(r["timestamp_wib"], "%Y-%m-%d %H:%M:%S")
        key = ts.strftime("%Y-%m")
        month_total[key] += 1
        if r["is_cyberbullying"] == "1":
            month_cb[key] += 1

    months = sorted(month_total.keys())
    totals = [month_total[m] for m in months]
    cbs = [month_cb[m] for m in months]
    non_cbs = [t - c for t, c in zip(totals, cbs)]
    month_labels = [dt.datetime.strptime(m, "%Y-%m").strftime("%b %Y") for m in months]

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=200)
    x = range(len(months))
    ax.bar(x, non_cbs, color="#2E86AB", label="Non-Cyberbullying", edgecolor="white", width=0.65)
    ax.bar(x, cbs, bottom=non_cbs, color="#C0392B", label="Cyberbullying", edgecolor="white", width=0.65)

    ax.set_xticks(x)
    ax.set_xticklabels(month_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Jumlah Komentar", fontsize=10)
    ax.set_title(
        "Distribusi Volume Komentar per Bulan Berdasarkan Timestamp WIB\n"
        "(Rekonstruksi Kronologis dari 3 Berkas Akuisisi)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=10, frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    out_path = f"{OUT_DIR}/chart_timeline_volume.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Tersimpan: {out_path}")


# ─────────────────────────────────────────────────────────────
# GAMBAR 3 — DISTRIBUSI LABEL CB + SUB-TIPE
# ─────────────────────────────────────────────────────────────

def build_distribusi_label():
    n_cb = sum(1 for r in labeled_rows if r["is_cyberbullying"] == "1")
    n_non = len(labeled_rows) - n_cb

    subtype_counts = Counter(r["subtype"] for r in labeled_rows if r["is_cyberbullying"] == "1")
    subtype_order = [
        "Pelabelan Moral Negatif", "Penghinaan Intelektual", "Sindiran/Sarkasme Halus",
        "Harassment/Ancaman", "Penghinaan Fisik/Penampilan", "Komentar Misoginis/SARA",
    ]
    subtype_vals = [subtype_counts.get(s, 0) for s in subtype_order]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=200)

    # --- Donut chart: distribusi label ---
    ax1 = axes[0]
    sizes = [n_cb, n_non]
    labels = [
        f"Cyberbullying\n{n_cb} ({n_cb/len(labeled_rows)*100:.1f}%)",
        f"Non-Cyberbullying\n{n_non} ({n_non/len(labeled_rows)*100:.1f}%)",
    ]
    colors1 = ["#C0392B", "#2E86AB"]
    wedges, _ = ax1.pie(sizes, colors=colors1, startangle=90,
                         wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2))
    ax1.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.22), fontsize=10, frameon=False)
    ax1.set_title(f"Distribusi Label\n(n = {len(labeled_rows):,} komentar)".replace(",", "."),
                  fontsize=12, fontweight="bold")
    ax1.text(0, 0, f"{len(labeled_rows):,}".replace(",", ".") + "\nkomentar",
              ha="center", va="center", fontsize=12, fontweight="bold")

    # --- Horizontal bar: distribusi sub-tipe ---
    ax2 = axes[1]
    y_pos = range(len(subtype_order))
    ax2.barh(y_pos, subtype_vals, color="#C0392B", edgecolor="white", height=0.65)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(subtype_order, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Jumlah Komentar", fontsize=10)
    ax2.set_title(f"Distribusi Sub-tipe Cyberbullying\n(n = {n_cb} komentar)", fontsize=12, fontweight="bold")
    for i, v in enumerate(subtype_vals):
        ax2.text(v + 5, i, f"{v} ({v/n_cb*100:.1f}%)", va="center", fontsize=9)
    ax2.set_xlim(0, max(subtype_vals) * 1.28)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    out_path = f"{OUT_DIR}/chart_distribusi_label.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Tersimpan: {out_path}")


# ─────────────────────────────────────────────────────────────
# GAMBAR 5 — PERBANDINGAN METRIK TUJUH MODEL
# ─────────────────────────────────────────────────────────────

def build_perbandingan_model():
    model_order = ["XGBoost", "GNN", "Hybrid Ensemble+GNN"]
    model_label = {
        "XGBoost": "XGBoost",
        "GNN": "GNN\n(Relasi Saja)",
        "Hybrid Ensemble+GNN": "Hybrid\nEnsemble+GNN",
    }
    metrics = ["precision", "recall", "f1_score", "auc_roc"]
    metric_label = {"precision": "Precision", "recall": "Recall", "f1_score": "F1-Score", "auc_roc": "AUC-ROC"}
    colors = {"precision": "#2E86AB", "recall": "#D4AC0D", "f1_score": "#C0392B", "auc_roc": "#117A65"}

    x = np.arange(len(model_order))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    for i, m in enumerate(metrics):
        vals = [model_results[mo][m] for mo in model_order]
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width, label=metric_label[m], color=colors[m],
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([model_label[m] for m in model_order], fontsize=9)
    ax.set_ylabel("Skor", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_title("Perbandingan Metrik Evaluasi Tiga Model Klasifikasi", fontsize=13, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=10, frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # Anotasi temuan kunci: GNN lemah, Hybrid unggul AUC-ROC
    gnn_idx = model_order.index("GNN")
    hybrid_idx = model_order.index("Hybrid Ensemble+GNN")
    ax.annotate("Performa lemah\n(graf sparse)", xy=(gnn_idx, model_results["GNN"]["auc_roc"]),
                xytext=(gnn_idx, 0.78), ha="center", fontsize=8, color="#922B21",
                arrowprops=dict(arrowstyle="->", color="#922B21", lw=1))
    ax.annotate("AUC-ROC tertinggi", xy=(hybrid_idx, model_results["Hybrid Ensemble+GNN"]["auc_roc"]),
                xytext=(hybrid_idx + 0.3, 1.0), ha="center", fontsize=8, color="#117A65",
                arrowprops=dict(arrowstyle="->", color="#117A65", lw=1))

    plt.tight_layout()
    out_path = f"{OUT_DIR}/chart_perbandingan_model.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Tersimpan: {out_path}")


# ─────────────────────────────────────────────────────────────
# GAMBAR 6 — CONFUSION MATRIX: XGBOOST vs HYBRID
# ─────────────────────────────────────────────────────────────

def build_confusion_matrix():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=200)

    configs = [
        ("XGBoost", model_results["XGBoost"]["confusion_matrix"]),
        ("Hybrid Ensemble+GNN (Usulan)", model_results["Hybrid Ensemble+GNN"]["confusion_matrix"]),
    ]

    for ax, (name, cm) in zip(axes, configs):
        cm = np.array(cm)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                color = "white" if val > cm.max() * 0.5 else "black"
                ax.text(j, i, f"{labels[i][j]}\n{val:,}".replace(",", "."), ha="center", va="center",
                        fontsize=13, fontweight="bold", color=color)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Prediksi: Non-CB", "Prediksi: CB"], fontsize=9)
        ax.set_yticklabels(["Aktual: Non-CB", "Aktual: CB"], fontsize=9)
        ax.set_title(name, fontsize=12, fontweight="bold")

    n_test = sum(model_results["XGBoost"]["confusion_matrix"][0]) + sum(model_results["XGBoost"]["confusion_matrix"][1])
    plt.suptitle(
        f"Confusion Matrix — XGBoost vs Hybrid Ensemble+GNN\n"
        f"(n = {n_test:,} data uji, identik pada threshold optimal)".replace(",", "."),
        fontsize=12, fontweight="bold", y=1.04,
    )
    plt.tight_layout()
    out_path = f"{OUT_DIR}/chart_confusion_matrix.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Tersimpan: {out_path}")


# ─────────────────────────────────────────────────────────────
# GAMBAR 7 — FEATURE IMPORTANCE META-LEARNER HYBRID
# ─────────────────────────────────────────────────────────────

def build_feature_importance():
    # Nilai feature importance diambil dari hasil pelatihan meta-learner XGBoost
    # pada tahap 04d_hybrid_ensemble_gnn.py (lihat _checkpoint_hybrid.pkl).
    features = [
        "Probabilitas XGBoost (teks)",
        "Probabilitas GNN (struktur graf)",
        "Out-degree (struktur graf)",
        "Degree centrality (struktur graf)",
        "In-degree (struktur graf)",
        "Betweenness centrality (struktur graf)",
        "Clustering coefficient (struktur graf)",
    ]
    importances = [0.7268, 0.0307, 0.0228, 0.0201, 0.0188, 0.0160, 0.0121]

    is_graph = ["graf" in f for f in features]
    colors = ["#C0392B" if g else "#2E86AB" for g in is_graph]
    graph_total = sum(v for v, g in zip(importances, is_graph) if g)
    text_total = sum(v for v, g in zip(importances, is_graph) if not g)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    y_pos = range(len(features))
    ax.barh(y_pos, importances, color=colors, edgecolor="white", height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance", fontsize=10)
    ax.set_title("Feature Importance Meta-Learner — Model Hybrid Ensemble+GNN", fontsize=12, fontweight="bold")

    for i, v in enumerate(importances):
        ax.text(v + 0.012, i, f"{v*100:.1f}%", va="center", fontsize=9)

    ax.set_xlim(0, 0.85)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, color="#2E86AB", label=f"Sinyal konten teks ({text_total*100:.1f}% kumulatif)"),
        plt.Rectangle((0, 0), 1, 1, color="#C0392B", label=f"Sinyal struktur graf ({graph_total*100:.1f}% kumulatif)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9.5, frameon=True)

    plt.tight_layout()
    out_path = f"{OUT_DIR}/chart_feature_importance.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Tersimpan: {out_path}")


# ─────────────────────────────────────────────────────────────
# JALANKAN SEMUA
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n[1/7] Membangun Gambar 4a (Contoh Sederhana Pola Relasi Aktor)...")
    build_graf_relasi_aktor_contoh_sederhana()

    print("\n[2/7] Membangun Gambar 4b (Ringkasan Struktur Graf)...")
    build_ringkasan_struktur_graf()

    print("\n[3/7] Membangun Gambar 2 (Timeline Volume Komentar)...")
    build_timeline_volume()

    print("\n[4/7] Membangun Gambar 3 (Distribusi Label & Sub-tipe)...")
    build_distribusi_label()

    print("\n[5/7] Membangun Gambar 5 (Perbandingan Tiga Model)...")
    build_perbandingan_model()

    print("\n[6/7] Membangun Gambar 6 (Confusion Matrix)...")
    build_confusion_matrix()

    print("\n[7/7] Membangun Gambar 7 (Feature Importance Hybrid)...")
    build_feature_importance()

    print("\n✓ Seluruh visualisasi berhasil dibuat.")
