"""
import os
TAHAP 1 — CLEANING & FLATTENING DATA MENTAH INSTAGRAM (MULTI-SUMBER)
Penelitian: Rekonstruksi Kronologi dan Analisis Relasi Aktor pada Bukti Digital
            Cyberbullying Berdasarkan Standar Chain of Custody

Input  : 3 berkas data mentah Instagram (komentar + balasan bersarang):
         1) 2025-09-19_10-27-18_UTC_comments.json  (1.412 komentar utama)
         2) 2026-01-23_08-09-44_UTC_comments.json  (5.993 komentar utama)
         3) 2026-02-25_06-31-53_UTC_comments.json  (3.354 komentar utama)
Output : cleaned_comments.csv — data terstruktur, bersih, dengan relasi reply asli
         dipertahankan, dan sumber berkas asal dicatat sebagai metadata forensik
         (Source_File) untuk menjaga keterlacakan (chain of custody) per akuisisi.
"""

import json, re, csv, hashlib, os
import datetime as dt

SOURCE_FILES = [
    "2025-09-19_10-27-18_UTC_comments.json",
    "2026-01-23_08-09-44_UTC_comments.json",
    "2026-02-25_06-31-53_UTC_comments.json",
]
# ── SESUAIKAN PATH INI DENGAN LOKASI FOLDER KERJA ANDA ──────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
SOURCE_DIR  = BASE_DIR  # folder tempat file JSON mentah disimpan
OUT_DIR     = BASE_DIR  # folder output (sama dengan BASE_DIR)
# ─────────────────────────────────────────────────────────────────────────────
OUT_CSV = os.path.join(OUT_DIR, "cleaned_comments.csv")

# ─────────────────────────────────────────────────────────────
# 1. MUAT & FLATTEN STRUKTUR BERSARANG (PER BERKAS SUMBER)
# ─────────────────────────────────────────────────────────────

records = []

def flatten(comment, source_file, parent_id=None, thread_root_id=None, depth=0):
    """Ratakan struktur reply bersarang, simpan relasi parent->child asli."""
    cid = comment["id"]
    owner = comment.get("owner", {}) or {}
    rec = {
        "comment_id"   : cid,
        "source_file"  : source_file,
        "parent_id"    : parent_id,           # None jika komentar utama (root)
        "thread_root_id": thread_root_id if thread_root_id is not None else cid,
        "depth"        : depth,
        "created_at_unix": comment["created_at"],
        "raw_text"     : comment.get("text", "") or "",
        "owner_id"     : owner.get("id"),
        "username"     : owner.get("username", ""),
        "full_name"    : owner.get("full_name", ""),
        "is_private"   : owner.get("is_private", None),
        "is_verified"  : (owner.get("iphone_struct", {}) or {}).get("is_verified", None),
        "likes_count"  : comment.get("likes_count", 0),
        "n_replies"    : len(comment.get("answers", []) or []),
    }
    records.append(rec)
    root = thread_root_id if thread_root_id is not None else cid
    for ans in (comment.get("answers", []) or []):
        flatten(ans, source_file, parent_id=cid, thread_root_id=root, depth=depth + 1)

for fname in SOURCE_FILES:
    path = os.path.join(SOURCE_DIR, fname)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    n_before = len(records)
    for c in raw:
        flatten(c, fname)
    print(f"  {fname}: {len(raw)} komentar utama -> {len(records) - n_before} total unit teks (termasuk reply)")

print(f"\nTotal unit teks gabungan setelah flatten: {len(records)}")
print(f"  Root (komentar utama)        : {sum(1 for r in records if r['parent_id'] is None)}")
print(f"  Balasan (reply)              : {sum(1 for r in records if r['parent_id'] is not None)}")

# ─────────────────────────────────────────────────────────────
# 2. TEXT CLEANING
# ─────────────────────────────────────────────────────────────

EMOJI_PATTERN = re.compile(
    "[" 
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF"
    "\U0001FA70-\U0001FAFF"
    "]+", flags=re.UNICODE
)

MENTION_PATTERN = re.compile(r"@[A-Za-z0-9_.]+")
URL_PATTERN     = re.compile(r"https?://\S+|www\.\S+")
HASHTAG_PATTERN = re.compile(r"#\w+")
REPEAT_CHAR     = re.compile(r"(.)\1{2,}")   # 3+ huruf berulang -> 2

def clean_text(text):
    if not text:
        return "", {"had_emoji": False, "had_mention": False, "n_mentions": 0,
                     "had_url": False, "had_hashtag": False}

    had_emoji   = bool(EMOJI_PATTERN.search(text))
    mentions    = MENTION_PATTERN.findall(text)
    had_url     = bool(URL_PATTERN.search(text))
    had_hashtag = bool(HASHTAG_PATTERN.search(text))

    t = EMOJI_PATTERN.sub(" ", text)
    t = URL_PATTERN.sub(" ", t)
    t = MENTION_PATTERN.sub(" ", t)        # mention disimpan terpisah di metadata
    t = HASHTAG_PATTERN.sub(" ", t)
    t = REPEAT_CHAR.sub(r"\1\1", t)         # normalisasi elongasi: "ngakaaak" -> "ngakaak"
    t = re.sub(r"\s+", " ", t).strip()
    t = t.lower()

    return t, {
        "had_emoji": had_emoji, "had_mention": len(mentions) > 0,
        "n_mentions": len(mentions), "had_url": had_url, "had_hashtag": had_hashtag,
        "mentioned_users": ",".join(m.lstrip("@") for m in mentions),
    }

for r in records:
    cleaned, flags = clean_text(r["raw_text"])
    r["clean_text"] = cleaned
    r.update(flags)
    r["text_length_raw"]   = len(r["raw_text"])
    r["text_length_clean"] = len(cleaned)
    r["token_count"]       = len(cleaned.split()) if cleaned else 0

# Buang record dengan teks kosong setelah cleaning (noise murni / hanya emoji/mention)
before = len(records)
records = [r for r in records if r["token_count"] > 0]
after = len(records)
print(f"\nDibuang karena teks kosong setelah cleaning (hanya emoji/mention/URL): {before - after}")
print(f"Total rekaman bersih: {after}")

# ─────────────────────────────────────────────────────────────
# 3. KONVERSI TIMESTAMP & METADATA FORENSIK TURUNAN
# ─────────────────────────────────────────────────────────────

for r in records:
    ts = dt.datetime.fromtimestamp(r["created_at_unix"], dt.timezone.utc)
    ts_wib = ts + dt.timedelta(hours=7)
    r["timestamp_utc"] = ts.strftime("%Y-%m-%d %H:%M:%S")
    r["timestamp_wib"] = ts_wib.strftime("%Y-%m-%d %H:%M:%S")
    # Hash SHA-256 atas konten ASLI (bukan teks bersih) -> sidik jari integritas bukti
    fingerprint_src = f"{r['comment_id']}|{r['owner_id']}|{r['created_at_unix']}|{r['raw_text']}"
    r["hash_sha256"] = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()

# Urutkan kronologis (penting untuk timeline analysis nanti)
records.sort(key=lambda r: r["created_at_unix"])
for i, r in enumerate(records, 1):
    r["chrono_order"] = i

# ─────────────────────────────────────────────────────────────
# 4. SIMPAN CSV BERSIH
# ─────────────────────────────────────────────────────────────

fieldnames = [
    "chrono_order", "comment_id", "source_file", "parent_id", "thread_root_id", "depth",
    "owner_id", "username", "full_name", "is_private", "is_verified",
    "timestamp_utc", "timestamp_wib", "created_at_unix",
    "raw_text", "clean_text", "token_count", "text_length_raw", "text_length_clean",
    "had_emoji", "had_mention", "n_mentions", "mentioned_users", "had_url", "had_hashtag",
    "likes_count", "n_replies", "hash_sha256",
]

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for r in records:
        writer.writerow({k: r.get(k, "") for k in fieldnames})

print(f"\n✓ Tersimpan: {OUT_CSV}")
print(f"  Total baris       : {len(records)}")
print(f"  Aktor unik (owner): {len({r['owner_id'] for r in records})}")
print(f"  Rentang waktu     : {records[0]['timestamp_wib']} s.d. {records[-1]['timestamp_wib']} (WIB)")
print(f"  Rata-rata token   : {sum(r['token_count'] for r in records)/len(records):.1f}")

from collections import Counter
src_counts = Counter(r["source_file"] for r in records)
print("\n  Distribusi per berkas sumber:")
for src, c in src_counts.items():
    print(f"    {src}: {c}")
