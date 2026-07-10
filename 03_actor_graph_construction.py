"""
import os
TAHAP 3 — KONSTRUKSI GRAF RELASI AKTOR (DARI STRUKTUR ASLI, BUKAN SINTETIS)
Membangun graf interaksi antar-aktor menggunakan dua sumber relasi yang BENAR-BENAR
terjadi pada platform (bukan konstruksi acak):
  (a) Edge REPLY    : siapa membalas komentar siapa (dari struktur 'answers' bersarang asli)
  (b) Edge MENTION  : siapa men-tag (@username) siapa, di-resolve ke owner_id jika
                       username tersebut juga muncul sebagai pemilik komentar lain di dataset

Output: actor_edges.csv (edge list) dan actor_nodes.csv (node + metrik graf + agregasi label CB)
"""

import os
import csv
import networkx as nx
from collections import defaultdict

# ── SESUAIKAN PATH INI DENGAN LOKASI FOLDER KERJA ANDA ──────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
# ─────────────────────────────────────────────────────────────────────────────
IN_CSV    = os.path.join(BASE_DIR, "labeled_comments.csv")
OUT_EDGES = os.path.join(BASE_DIR, "actor_edges.csv")
OUT_NODES = os.path.join(BASE_DIR, "actor_nodes.csv")

with open(IN_CSV, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

owner_by_comment = {r["comment_id"]: r["owner_id"] for r in rows}
username_to_owner = {r["username"].lower(): r["owner_id"] for r in rows if r["username"]}
comment_by_id = {r["comment_id"]: r for r in rows}

# ─────────────────────────────────────────────────────────────
# 1. EDGE DARI STRUKTUR REPLY ASLI
# ─────────────────────────────────────────────────────────────

edges = []

for r in rows:
    if not r["parent_id"]:
        continue
    parent_owner = owner_by_comment.get(r["parent_id"])
    src_owner = r["owner_id"]
    if parent_owner and parent_owner != src_owner:
        edges.append({
            "source_owner": src_owner,
            "target_owner": parent_owner,
            "edge_type": "REPLY",
            "comment_id": r["comment_id"],
            "timestamp_wib": r["timestamp_wib"],
            "is_cyberbullying": r["is_cyberbullying"],
            "subtype": r["subtype"],
        })

n_reply_edges = len(edges)

# ─────────────────────────────────────────────────────────────
# 2. EDGE DARI MENTION (@username) YANG TER-RESOLVE
# ─────────────────────────────────────────────────────────────

for r in rows:
    if r["had_mention"] != "True" or not r["mentioned_users"]:
        continue
    src_owner = r["owner_id"]
    for u in r["mentioned_users"].split(","):
        u = u.strip().lower()
        if not u:
            continue
        tgt_owner = username_to_owner.get(u)
        if tgt_owner and tgt_owner != src_owner:
            edges.append({
                "source_owner": src_owner,
                "target_owner": tgt_owner,
                "edge_type": "MENTION",
                "comment_id": r["comment_id"],
                "timestamp_wib": r["timestamp_wib"],
                "is_cyberbullying": r["is_cyberbullying"],
                "subtype": r["subtype"],
            })

n_mention_edges = len(edges) - n_reply_edges

print(f"Edge REPLY   : {n_reply_edges}")
print(f"Edge MENTION : {n_mention_edges}")
print(f"Total edge   : {len(edges)}")

with open(OUT_EDGES, "w", newline="", encoding="utf-8") as f:
    fn = ["source_owner", "target_owner", "edge_type", "comment_id",
          "timestamp_wib", "is_cyberbullying", "subtype"]
    w = csv.DictWriter(f, fieldnames=fn)
    w.writeheader()
    w.writerows(edges)

# ─────────────────────────────────────────────────────────────
# 3. BANGUN GRAF & HITUNG METRIK SENTRALITAS
# ─────────────────────────────────────────────────────────────

G = nx.DiGraph()
edge_weight = defaultdict(int)
edge_cb_count = defaultdict(int)

for e in edges:
    key = (e["source_owner"], e["target_owner"])
    edge_weight[key] += 1
    if e["is_cyberbullying"] == "1":
        edge_cb_count[key] += 1

for (src, tgt), w in edge_weight.items():
    G.add_edge(src, tgt, weight=w, cb_count=edge_cb_count[(src, tgt)])

print(f"\nJumlah simpul (aktor unik dalam graf): {G.number_of_nodes()}")
print(f"Jumlah sisi unik (setelah agregasi multi-edge): {G.number_of_edges()}")

deg_cent  = nx.degree_centrality(G)
in_deg    = dict(G.in_degree())
out_deg   = dict(G.out_degree())
try:
    betw_cent = nx.betweenness_centrality(G, weight="weight")
except Exception:
    betw_cent = {n: 0.0 for n in G.nodes()}
try:
    clo_cent  = nx.closeness_centrality(G)
except Exception:
    clo_cent = {n: 0.0 for n in G.nodes()}

Gu = G.to_undirected()
clustering = nx.clustering(Gu)

try:
    communities = nx.community.louvain_communities(Gu, seed=42)
except Exception:
    communities = nx.community.greedy_modularity_communities(Gu)

node_to_community = {}
for i, comm in enumerate(communities):
    for n in comm:
        node_to_community[n] = f"COM-{i+1}"

print(f"Jumlah komunitas terdeteksi: {len(communities)}")

# ─────────────────────────────────────────────────────────────
# 4. AGREGASI ATRIBUT AKTOR
# ─────────────────────────────────────────────────────────────

actor_stats = defaultdict(lambda: {
    "total_comments": 0, "total_cb_comments": 0, "username": "", "full_name": "",
    "is_private": "", "is_verified": "", "total_likes_received": 0,
})

for r in rows:
    oid = r["owner_id"]
    s = actor_stats[oid]
    s["total_comments"] += 1
    if r["is_cyberbullying"] == "1":
        s["total_cb_comments"] += 1
    s["username"] = r["username"]
    s["full_name"] = r["full_name"]
    s["is_private"] = r["is_private"]
    s["is_verified"] = r["is_verified"]
    s["total_likes_received"] += int(r["likes_count"]) if r["likes_count"] else 0


def determine_role(node, in_deg, out_deg, betw_cent):
    indeg = in_deg.get(node, 0)
    outdeg = out_deg.get(node, 0)
    betw = betw_cent.get(node, 0)
    if indeg >= 5 or betw > 0.01:
        return "Ring Leader/Target Sentral"
    elif indeg >= 2 or outdeg >= 3:
        return "Aktor Kunci"
    else:
        return "Partisipan"

nodes_out = []
for node in G.nodes():
    s = actor_stats.get(node, {})
    cb_ratio = (s.get("total_cb_comments", 0) / s.get("total_comments", 1)) if s.get("total_comments") else 0
    nodes_out.append({
        "owner_id": node,
        "username": s.get("username", ""),
        "full_name": s.get("full_name", ""),
        "is_private": s.get("is_private", ""),
        "is_verified": s.get("is_verified", ""),
        "total_comments": s.get("total_comments", 0),
        "total_cb_comments": s.get("total_cb_comments", 0),
        "cb_ratio": round(cb_ratio, 4),
        "total_likes_received": s.get("total_likes_received", 0),
        "in_degree": in_deg.get(node, 0),
        "out_degree": out_deg.get(node, 0),
        "degree_centrality": round(deg_cent.get(node, 0), 6),
        "betweenness_centrality": round(betw_cent.get(node, 0), 6),
        "closeness_centrality": round(clo_cent.get(node, 0), 6),
        "clustering_coefficient": round(clustering.get(node, 0), 6),
        "community_id": node_to_community.get(node, "COM-0"),
        "role": determine_role(node, in_deg, out_deg, betw_cent),
    })

all_owners_with_comments = set(actor_stats.keys())
owners_in_graph = set(G.nodes())
isolated = all_owners_with_comments - owners_in_graph
for node in isolated:
    s = actor_stats[node]
    cb_ratio = (s["total_cb_comments"] / s["total_comments"]) if s["total_comments"] else 0
    nodes_out.append({
        "owner_id": node,
        "username": s["username"], "full_name": s["full_name"],
        "is_private": s["is_private"], "is_verified": s["is_verified"],
        "total_comments": s["total_comments"], "total_cb_comments": s["total_cb_comments"],
        "cb_ratio": round(cb_ratio, 4), "total_likes_received": s["total_likes_received"],
        "in_degree": 0, "out_degree": 0, "degree_centrality": 0.0,
        "betweenness_centrality": 0.0, "closeness_centrality": 0.0,
        "clustering_coefficient": 0.0, "community_id": "ISOLATED", "role": "Tidak Terhubung",
    })

print(f"\nTotal aktor (termasuk yang tidak terhubung dalam graf): {len(nodes_out)}")
print(f"  Terhubung dalam graf relasi : {len(owners_in_graph)}")
print(f"  Terisolasi (komentar root tanpa reply/mention) : {len(isolated)}")

role_counts = defaultdict(int)
for n in nodes_out:
    role_counts[n["role"]] += 1
print("\nDistribusi peran aktor:")
for role, c in role_counts.items():
    print(f"  {role}: {c}")

with open(OUT_NODES, "w", newline="", encoding="utf-8") as f:
    fn = list(nodes_out[0].keys())
    w = csv.DictWriter(f, fieldnames=fn)
    w.writeheader()
    w.writerows(nodes_out)

print(f"\n✓ Tersimpan: {OUT_EDGES}")
print(f"✓ Tersimpan: {OUT_NODES}")

density = nx.density(G)
print(f"\nDensity graf       : {density:.6f}")
try:
    diameter = nx.diameter(Gu.subgraph(max(nx.connected_components(Gu), key=len)))
    print(f"Diameter (komponen terbesar): {diameter}")
except Exception as e:
    print(f"Diameter: tidak dapat dihitung ({e})")
n_components = nx.number_connected_components(Gu)
print(f"Jumlah komponen terhubung: {n_components}")
