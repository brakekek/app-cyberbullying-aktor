"""
import os
TAHAP 5 — KONSOLIDASI DATASET FINAL (EXCEL)
Menggabungkan seluruh hasil pipeline (data bersih, label, graf aktor, hasil 3 model yang dilaporkan)
menjadi satu workbook penelitian yang siap dilampirkan pada artikel:
  Rekonstruksi Kronologi dan Analisis Relasi Aktor pada Bukti Digital Cyberbullying
  Berdasarkan Standar Chain of Custody
"""

import os
import csv, json, pickle
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── SESUAIKAN PATH INI DENGAN LOKASI FOLDER KERJA ANDA ──────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
# ─────────────────────────────────────────────────────────────────────────────
OUT = os.path.join(BASE, "Dataset_Cyberbullying_Instagram_Primer.xlsx")

def cell_fill(hexc): return PatternFill("solid", fgColor=hexc)
def thin():
    s = Side(style="thin", color="BBBBBB")
    return Border(left=s, right=s, top=s, bottom=s)
def safe_val(v):
    """Cegah Excel/LibreOffice menafsirkan teks yang dimulai dgn =,+,-,@ sebagai formula."""
    if isinstance(v, str) and v and v[0] in ("=", "+", "-", "@"):
        return "'" + v
    return v
def style_hdr(cell, bg="2E86AB", fg="FFFFFF", sz=11):
    cell.font = Font(name="Arial", bold=True, color=fg, size=sz)
    cell.fill = cell_fill(bg)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = thin()
def style_dat(cell, bg="FFFFFF", fg="000000", center=False, bold=False):
    cell.font = Font(name="Arial", color=fg, size=10, bold=bold)
    cell.fill = cell_fill(bg)
    cell.alignment = Alignment(horizontal="center" if center else "left", vertical="center", wrap_text=True)
    cell.border = thin()
def alt(ri, even="EBF7FC", odd="FFFFFF"): return even if ri % 2 == 0 else odd
def set_width(ws, col, w): ws.column_dimensions[get_column_letter(col)].width = w

wb = openpyxl.Workbook()
wb.remove(wb.active)

# ─────────────────────────────────────────────────────────────
# SHEET 0: README
# ─────────────────────────────────────────────────────────────

ws0 = wb.create_sheet("0_README", 0)
ws0.column_dimensions["A"].width = 115

readme = [
    ("DATASET PRIMER CYBERBULLYING INSTAGRAM — DATA MENTAH ASLI", True, "1B4F72", "FFFFFF", 20),
    ("Rekonstruksi Kronologi dan Analisis Relasi Aktor pada Bukti Digital Cyberbullying", True, "2E86AB", "FFFFFF", 13),
    ("Berdasarkan Standar Chain of Custody", True, "2E86AB", "FFFFFF", 13),
    ("", False, "FFFFFF", "000000", 11),
    ("SUMBER DATA (DATA PRIMER, BUKAN SEKUNDER)", True, "D5DBDB", "000000", 12),
    ("Jenis Data    : Komentar Instagram ASLI (mentah), diunduh langsung dari platform", False, "EBF5FB", "000000", 11),
    ("Jumlah Berkas : 3 berkas ekspor JSON (periode akuisisi berbeda)", False, "EBF5FB", "000000", 11),
    ("  - 2025-09-19_10-27-18_UTC_comments.json  (1.412 komentar utama)", False, "EBF5FB", "000000", 11),
    ("  - 2026-01-23_08-09-44_UTC_comments.json  (5.993 komentar utama)", False, "EBF5FB", "000000", 11),
    ("  - 2026-02-25_06-31-53_UTC_comments.json  (3.354 komentar utama)", False, "EBF5FB", "000000", 11),
    ("Total Mentah  : 11.796 unit teks (termasuk balasan/reply bersarang)", False, "EBF5FB", "000000", 11),
    ("Setelah Cleaning: 10.338 komentar bersih (1.458 dibuang: hanya emoji/mention/URL)", False, "EBF5FB", "000000", 11),
    ("Metadata Asli : comment_id, created_at (Unix timestamp), owner (id/username/full_name/", False, "EBF5FB", "000000", 11),
    ("                is_private), likes_count, struktur reply (answers, bersarang)", False, "EBF5FB", "000000", 11),
    ("", False, "FFFFFF", "000000", 11),
    ("METODE PELABELAN CYBERBULLYING", True, "D5DBDB", "000000", 12),
    ("Metode      : Lexicon-based weak supervision (leksikon kata kunci bahasa Indonesia)", False, "FEF9E7", "000000", 11),
    ("Leksikon    : 6 kategori (Penghinaan Intelektual, Penghinaan Fisik, Pelabelan Moral", False, "FEF9E7", "000000", 11),
    ("              Negatif, Komentar Misoginis/SARA, Harassment/Ancaman, Sindiran/Sarkasme)", False, "FEF9E7", "000000", 11),
    ("Hasil       : 970 dari 10.338 komentar (9,4%) berlabel cyberbullying", False, "FEF9E7", "000000", 11),
    ("Keterbatasan: Label dihasilkan otomatis via leksikon, BUKAN anotasi manual oleh ahli.", False, "FEF9E7", "000000", 11),
    ("              Berpotensi false positive/negative pada kasus sarkasme implisit atau", False, "FEF9E7", "000000", 11),
    ("              konteks budaya yang tidak tertangkap kata kunci eksplisit.", False, "FEF9E7", "000000", 11),
    ("", False, "FFFFFF", "000000", 11),
    ("GRAF RELASI AKTOR (DARI STRUKTUR ASLI, BUKAN SINTETIS)", True, "D5DBDB", "000000", 12),
    ("Edge REPLY  : 684 (siapa membalas komentar siapa, dari struktur 'answers' asli)", False, "EAFAF1", "000000", 11),
    ("Edge MENTION: 811 (siapa men-tag siapa via @username, di-resolve ke owner_id)", False, "EAFAF1", "000000", 11),
    ("Total Aktor : 9.369 unik | Terhubung dalam graf: 860 | Terisolasi: 8.509", False, "EAFAF1", "000000", 11),
    ("Komunitas   : 231 komunitas terdeteksi (algoritma Louvain)", False, "EAFAF1", "000000", 11),
    ("", False, "FFFFFF", "000000", 11),
    ("HASIL PERBANDINGAN 3 MODEL KLASIFIKASI (sesuai proposal PDP)", True, "D5DBDB", "000000", 12),
    ("Lihat sheet '6_Hasil_Model_Klasifikasi' untuk detail metrik (Accuracy, Precision,", False, "FDEBD0", "000000", 11),
    ("Recall, F1-Score, AUC-ROC, Confusion Matrix) dari tiga model yang dilaporkan.", False, "FDEBD0", "000000", 11),
    ("XGBoost: F1=0.8969 | Prec=0.9758 | Rec=0.8299 | AUC=0.9562", False, "FDEBD0", "000000", 11),
    ("Hybrid (Usulan): F1=0.8895 | AUC-ROC=0.9564 | TN=1857 FP=17 FN=25 TP=169", False, "FDEBD0", "000000", 11),
    ("GNN: F1=0.1684 | AUC-ROC=0.478 — lemah karena 90,8% aktor terisolasi dalam graf", False, "FDEBD0", "000000", 11),
    ("", False, "FFFFFF", "000000", 11),
    ("ISI WORKBOOK", True, "D5DBDB", "000000", 12),
    ("Sheet 1 — 1_Komentar_Bersih_Berlabel : 10.338 komentar bersih + label CB + metadata", False, "FFFFFF", "000000", 11),
    ("Sheet 2 — 2_Actor_Nodes              : 9.369 aktor + metrik graf (sentralitas, komunitas)", False, "FFFFFF", "000000", 11),
    ("Sheet 3 — 3_Actor_Edges              : 1.495 edge relasi (REPLY + MENTION)", False, "FFFFFF", "000000", 11),
    ("Sheet 4 — 4_Leksikon_Cyberbullying   : Daftar lengkap kata kunci & bobot per kategori", False, "FFFFFF", "000000", 11),
    ("Sheet 5 — 5_Statistik_Ringkasan      : Statistik agregat dataset (untuk Bagian Hasil)", False, "FFFFFF", "000000", 11),
    ("Sheet 6 — 6_Hasil_Model_Klasifikasi  : Perbandingan metrik 3 model (XGBoost, GNN, Hybrid)", False, "FFFFFF", "000000", 11),
    ("", False, "FFFFFF", "000000", 11),
    ("CATATAN ETIK & PRIVASI", True, "FADBD8", "000000", 12),
    ("1. Data merupakan komentar publik Instagram yang dapat diakses tanpa otentikasi khusus.", False, "FEF9E7", "000000", 11),
    ("2. Username dan full_name dipertahankan sebagaimana data asli untuk keperluan forensik", False, "FEF9E7", "000000", 11),
    ("   (chain of custody mensyaratkan keterlacakan penuh ke sumber), namun PENERBITAN", False, "FEF9E7", "000000", 11),
    ("   PUBLIK artikel sebaiknya mempertimbangkan anonimisasi/pseudonimisasi sesuai etika", False, "FEF9E7", "000000", 11),
    ("   penelitian dan UU PDP yang berlaku.", False, "FEF9E7", "000000", 11),
    ("3. Hash SHA-256 dihitung dari konten asli (bukan teks yang sudah dibersihkan) sebagai", False, "FEF9E7", "000000", 11),
    ("   sidik jari integritas bukti sesuai prinsip chain of custody.", False, "FEF9E7", "000000", 11),
]

for ri, (text, bold, bg, fg, sz) in enumerate(readme, 1):
    c = ws0.cell(ri, 1, text)
    c.font = Font(name="Arial", bold=bold, size=sz, color=fg)
    c.fill = cell_fill(bg)
    c.alignment = Alignment(vertical="center", wrap_text=True)
    ws0.row_dimensions[ri].height = 32 if sz > 12 else 19

print("Sheet 0 README selesai.")

# ─────────────────────────────────────────────────────────────
# SHEET 1: KOMENTAR BERSIH + BERLABEL
# ─────────────────────────────────────────────────────────────

with open(f"{BASE}/labeled_comments.csv", encoding="utf-8") as f:
    labeled_rows = list(csv.DictReader(f))

ws1 = wb.create_sheet("1_Komentar_Bersih_Berlabel")
ws1.freeze_panes = "A2"

hdrs1 = list(labeled_rows[0].keys())
for ci, h in enumerate(hdrs1, 1):
    c = ws1.cell(1, ci, h.replace("_", " "))
    style_hdr(c, bg="1B4F72")
    set_width(ws1, ci, 16)

wide_cols = {"raw_text": 50, "clean_text": 45, "hash_sha256": 66, "matched_keywords": 30,
             "mentioned_users": 25, "source_file": 32, "username": 18, "full_name": 18}
for ci, h in enumerate(hdrs1, 1):
    if h in wide_cols:
        set_width(ws1, ci, wide_cols[h])

label_bg = {"1": "F8D7DA", "0": "FFFFFF"}
for ri, row in enumerate(labeled_rows, 2):
    bg = label_bg.get(row["is_cyberbullying"], "FFFFFF")
    for ci, key in enumerate(hdrs1, 1):
        cell = ws1.cell(ri, ci, safe_val(row[key]))
        style_dat(cell, bg=bg, center=(key not in ["raw_text", "clean_text", "username", "full_name", "mentioned_users", "matched_keywords"]))
        if key == "is_cyberbullying" and row[key] == "1":
            cell.font = Font(name="Arial", size=10, color="922B21", bold=True)

ws1.row_dimensions[1].height = 40
ws1.auto_filter.ref = f"A1:{get_column_letter(len(hdrs1))}1"
print(f"Sheet 1 selesai: {len(labeled_rows)} baris.")

# ─────────────────────────────────────────────────────────────
# SHEET 2: ACTOR NODES
# ─────────────────────────────────────────────────────────────

with open(f"{BASE}/actor_nodes.csv", encoding="utf-8") as f:
    node_rows = list(csv.DictReader(f))

ws2 = wb.create_sheet("2_Actor_Nodes")
ws2.freeze_panes = "A2"
hdrs2 = list(node_rows[0].keys())
widths2 = [20,18,20,12,12,14,14,12,10,11,12,18,18,20,20,16,22]
for ci, h in enumerate(hdrs2, 1):
    c = ws2.cell(1, ci, h.replace("_", " "))
    style_hdr(c, bg="6C3483")
    if ci <= len(widths2): set_width(ws2, ci, widths2[ci-1])

role_bg = {"Ring Leader/Target Sentral": "F9EBEA", "Aktor Kunci": "FEF9E7", "Partisipan": "F0F3F4", "Tidak Terhubung": "FFFFFF"}
for ri, row in enumerate(node_rows, 2):
    bg = role_bg.get(row["role"], "FFFFFF")
    for ci, key in enumerate(hdrs2, 1):
        cell = ws2.cell(ri, ci, safe_val(row[key]))
        style_dat(cell, bg=bg, center=(key not in ["username", "full_name"]))
        if key == "role" and row[key] == "Ring Leader/Target Sentral":
            cell.font = Font(name="Arial", size=10, color="922B21", bold=True)

ws2.row_dimensions[1].height = 30
ws2.auto_filter.ref = f"A1:{get_column_letter(len(hdrs2))}1"
print(f"Sheet 2 selesai: {len(node_rows)} baris.")

# ─────────────────────────────────────────────────────────────
# SHEET 3: ACTOR EDGES
# ─────────────────────────────────────────────────────────────

with open(f"{BASE}/actor_edges.csv", encoding="utf-8") as f:
    edge_rows = list(csv.DictReader(f))

ws3 = wb.create_sheet("3_Actor_Edges")
ws3.freeze_panes = "A2"
hdrs3 = list(edge_rows[0].keys())
widths3 = [20,20,12,20,20,16,28]
for ci, h in enumerate(hdrs3, 1):
    c = ws3.cell(1, ci, h.replace("_", " "))
    style_hdr(c, bg="117A65")
    if ci <= len(widths3): set_width(ws3, ci, widths3[ci-1])

edge_type_bg = {"REPLY": "EBF5FB", "MENTION": "FEF9E7"}
for ri, row in enumerate(edge_rows, 2):
    bg = edge_type_bg.get(row["edge_type"], "FFFFFF")
    for ci, key in enumerate(hdrs3, 1):
        cell = ws3.cell(ri, ci, safe_val(row[key]))
        style_dat(cell, bg=bg, center=True)

ws3.row_dimensions[1].height = 25
ws3.auto_filter.ref = f"A1:{get_column_letter(len(hdrs3))}1"
print(f"Sheet 3 selesai: {len(edge_rows)} baris.")

# ─────────────────────────────────────────────────────────────
# SHEET 4: LEKSIKON CYBERBULLYING
# ─────────────────────────────────────────────────────────────

LEXICON = {
    "Penghinaan Intelektual": {"tolol":3,"bego":2,"bodoh":2,"goblok":3,"geblek":2,"oon":2,"dungu":2,"idiot":3,"bebal":2,"ndeso":1,"kampungan":2,"plonga":1,"plongo":1,"gajelas":1,"gak jelas":1,"otak udang":3},
    "Penghinaan Fisik/Penampilan": {"jelek":2,"gendut":2,"item":1,"ancur":2,"burik":2,"norak":1,"kampret":2,"buluk":2,"dekil":2,"cupu":1,"kuntilanak":2,"muka tembok":3,"rupa":1},
    "Pelabelan Moral Negatif": {"munafik":2,"munafiq":2,"sakit jiwa":3,"gila":1,"sok":1,"pencitraan":2,"settingan":1,"sandiwara":1,"gimmick":1,"gimik":1,"gaada otak":3,"ga punya otak":3,"ga punya malu":3,"gak punya malu":3,"tak tau malu":3,"tidak tau malu":3,"memalukan":2,"menjijikkan":2,"jijik":2,"najis":2,"pelacur":3,"lonte":3,"bangsat":3,"anjing":2,"babi":2,"setan":2,"kafir":2,"sombong":1,"angkuh":1,"belagu":1,"songong":2,"sok suci":2,"sok alim":2,"penipu":2,"tukang bohong":2,"bohong":1,"sampah":2,"rendahan":2,"murahan":2,"biadab":2,"keji":2,"kejam":1,"tega":1,"buzer":1,"buzzer":1,"menyampah":2},
    "Komentar Misoginis/SARA": {"perawan tua":2,"betina":2,"cewek murahan":3,"cewek gatel":3,"om senang":2,"pesek":2,"matre":2},
    "Harassment/Ancaman": {"mati aja":3,"mampus":3,"bunuh diri":3,"kutuk":2,"laknat":2,"celaka":2,"sialan":2,"kualat":1,"azab":2,"neraka":1,"halu":1,"psikopat":2,"stalker":1,"cyberbully":2,"bully":2,"haters":1,"muak":2,"stres lu":2,"stress lu":2,"apa mau lu":1,"ngatain":2,"minimal tau diri":2,"pembenci":2,"gembel":2},
    "Sindiran/Sarkasme Halus": {"sombong":2,"songong":2,"belagu":2,"sok tau":2,"sok pinter":2,"sok cantik":1,"sok ganteng":1,"gak modal":1,"modal tampang":2,"kasian deh":1,"kasian banget":1,"norak":1,"alay":1,"cringe":1,"garing":1,"lebay":1,"baperan":1,"caper":2,"cari perhatian":2,"settingan":2,"sandiwara":1,"gimmick":2,"gimik":2,"kasar amat":2,"kasar bgt":2,"aneh banget":1,"gak nyambung":1,"ga nyambung":1,"jangan sombong":2,"sok suci":2},
}

ws4 = wb.create_sheet("4_Leksikon_Cyberbullying")
ws4.freeze_panes = "A2"
hdr4 = ["Kategori/Sub-tipe", "Kata Kunci", "Bobot Intensitas (1-3)"]
for ci, h in enumerate(hdr4, 1):
    c = ws4.cell(1, ci, h)
    style_hdr(c, bg="B7950B", fg="000000")
set_width(ws4, 1, 32); set_width(ws4, 2, 28); set_width(ws4, 3, 22)

ri = 2
for cat, words in LEXICON.items():
    for w, weight in words.items():
        bg = alt(ri)
        style_dat(ws4.cell(ri, 1, cat), bg=bg)
        style_dat(ws4.cell(ri, 2, w), bg=bg)
        style_dat(ws4.cell(ri, 3, weight), bg=bg, center=True)
        ri += 1

ws4.row_dimensions[1].height = 22
ws4.auto_filter.ref = "A1:C1"
print(f"Sheet 4 selesai: {ri-2} kata kunci.")

# ─────────────────────────────────────────────────────────────
# SHEET 5: STATISTIK RINGKASAN
# ─────────────────────────────────────────────────────────────

ws5 = wb.create_sheet("5_Statistik_Ringkasan")
ws5.column_dimensions["A"].width = 45
ws5.column_dimensions["B"].width = 25
ws5.column_dimensions["C"].width = 60

n_cb = sum(1 for r in labeled_rows if r["is_cyberbullying"] == "1")
n_total = len(labeled_rows)
n_actors = len(node_rows)
n_connected = sum(1 for r in node_rows if r["role"] != "Tidak Terhubung")
n_reply_edges = sum(1 for e in edge_rows if e["edge_type"] == "REPLY")
n_mention_edges = sum(1 for e in edge_rows if e["edge_type"] == "MENTION")

from collections import Counter
subtype_counts = Counter(r["subtype"] for r in labeled_rows if r["is_cyberbullying"] == "1")
role_counts = Counter(r["role"] for r in node_rows)
source_counts = Counter(r["source_file"] for r in labeled_rows)

stats = [
    ("STATISTIK DATASET", "", True),
    ("Total komentar mentah (termasuk reply bersarang)", "11.796", False),
    ("Total komentar setelah cleaning", f"{n_total:,}".replace(",", "."), False),
    ("Dibuang saat cleaning (hanya emoji/mention/URL)", "1.458", False),
    ("Komentar berlabel cyberbullying", f"{n_cb:,}".replace(",", ".") + f" ({n_cb/n_total*100:.1f}%)", False),
    ("Komentar berlabel non-cyberbullying", f"{n_total-n_cb:,}".replace(",", ".") + f" ({(n_total-n_cb)/n_total*100:.1f}%)", False),
    ("", "", False),
    ("DISTRIBUSI SUB-TIPE CYBERBULLYING", "", True),
] + [(f"  {st}", str(c), False) for st, c in subtype_counts.most_common()] + [
    ("", "", False),
    ("STATISTIK GRAF RELASI AKTOR", "", True),
    ("Total aktor unik", f"{n_actors:,}".replace(",", "."), False),
    ("Aktor terhubung dalam graf relasi", f"{n_connected:,}".replace(",", "."), False),
    ("Aktor terisolasi (komentar root tanpa reply/mention)", f"{n_actors-n_connected:,}".replace(",", "."), False),
    ("Edge REPLY (relasi balas-membalas asli)", str(n_reply_edges), False),
    ("Edge MENTION (relasi tag @username, ter-resolve)", str(n_mention_edges), False),
    ("", "", False),
] + [(f"  Peran: {role}", str(c), False) for role, c in role_counts.items()] + [
    ("", "", False),
    ("DISTRIBUSI SUMBER DATA (PER BERKAS AKUISISI)", "", True),
] + [(f"  {src}", str(c), False) for src, c in source_counts.items()]

for ri, (label, val, is_header) in enumerate(stats, 1):
    c1 = ws5.cell(ri, 1, label)
    c2 = ws5.cell(ri, 2, val)
    if is_header:
        c1.font = Font(name="Arial", bold=True, size=12, color="FFFFFF")
        c1.fill = cell_fill("1B4F72")
        c2.fill = cell_fill("1B4F72")
    else:
        bg = "F0F3F4" if label.strip() else "FFFFFF"
        c1.font = Font(name="Arial", size=10)
        c2.font = Font(name="Arial", size=10, bold=True)
        c1.fill = cell_fill(bg)
        c2.fill = cell_fill(bg)
    c2.alignment = Alignment(horizontal="right")

print("Sheet 5 Statistik Ringkasan selesai.")

# ─────────────────────────────────────────────────────────────
# SHEET 6: HASIL MODEL KLASIFIKASI
# ─────────────────────────────────────────────────────────────

with open(f"{BASE}/_checkpoint_results.json") as f:
    model_results = json.load(f)

ws6 = wb.create_sheet("6_Hasil_Model_Klasifikasi")
hdr6 = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC", "TN", "FP", "FN", "TP"]
for ci, h in enumerate(hdr6, 1):
    c = ws6.cell(1, ci, h)
    style_hdr(c, bg="1A5276")
set_width(ws6, 1, 26)
for ci in range(2, 11): set_width(ws6, ci, 13)

model_order = ["XGBoost", "GNN", "Hybrid Ensemble+GNN"]
model_label = {
    "XGBoost": "XGBoost (Komponen Ensemble Teks)",
    "GNN": "GNN (Relasi Aktor Saja)",
    "Hybrid Ensemble+GNN": "Hybrid Ensemble+GNN (Usulan)",
}

ri = 2
for m in model_order:
    r = model_results[m]
    cm = r["confusion_matrix"]
    tn, fp = cm[0]
    fn, tp = cm[1]
    is_proposed = (m == "Hybrid Ensemble+GNN")
    bg = "D5F5E3" if is_proposed else alt(ri)
    vals = [model_label[m], r["accuracy"], r["precision"], r["recall"], r["f1_score"], r.get("auc_roc", "-"), tn, fp, fn, tp]
    for ci, v in enumerate(vals, 1):
        cell = ws6.cell(ri, ci, v)
        style_dat(cell, bg=bg, center=(ci != 1), bold=is_proposed)
    ri += 1

ws6.row_dimensions[1].height = 22
print("Sheet 6 Hasil Model Klasifikasi selesai.")

note_row = ri + 1
notes = [
    "CATATAN INTERPRETASI:",
    "- XGBoost: F1=0.8969 | Prec=0.9758 | Rec=0.8299 | AUC-ROC=0.9562.",
    "- Hybrid Ensemble+GNN: F1=0.8895 | AUC-ROC=0.9564 (tertinggi) | TN=1857 FP=17 FN=25 TP=169.",
    "  Model usulan utama — integrasi Modul Ensemble Teks (XGBoost) + Modul GNN relasi aktor.",
    "- GNN: F1=0.1684 | AUC-ROC=0.478 — lemah karena 90,8% aktor terisolasi dalam graf sparse.",
    "  Konfirmasi bahwa sinyal konten tekstual tetap esensial — sinyal struktural murni tidak cukup.",
    
    "- Feature importance meta-learner Hybrid: sinyal teks 99.2% | fitur graf 0.8% (XGB_prob=45.5%).",
    "  Sinyal graf sangat marginal pada kondisi data sparse nyata.",
]
for i, n in enumerate(notes):
    c = ws6.cell(note_row + i, 1, n)
    c.font = Font(name="Arial", size=10, italic=(i > 0), bold=(i == 0))
    ws6.merge_cells(start_row=note_row+i, start_column=1, end_row=note_row+i, end_column=10)

# ─────────────────────────────────────────────────────────────
# SIMPAN
# ─────────────────────────────────────────────────────────────

wb.save(OUT)
print(f"\n✓ Tersimpan: {OUT}")
