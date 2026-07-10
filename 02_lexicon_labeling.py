"""
import os
TAHAP 2 — PELABELAN OTOMATIS BERBASIS LEKSIKON
Memberi label biner (cyberbullying / non-cyberbullying) + sub-tipe + skor intensitas
pada 1.463 komentar bersih, menggunakan leksikon kata kunci bahasa Indonesia informal.

Metode: keyword/lexicon-based weak supervision — pendekatan yang umum digunakan untuk
membangun label awal pada data tidak berlabel sebelum pelatihan model supervised,
dan harus diungkapkan secara transparan sebagai keterbatasan (lihat artikel, Bagian 3.8).
"""

import os
import csv, re

# ── SESUAIKAN PATH INI DENGAN LOKASI FOLDER KERJA ANDA ──────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # otomatis = folder tempat file .py ini berada
# ─────────────────────────────────────────────────────────────────────────────
IN_CSV  = os.path.join(BASE_DIR, "cleaned_comments.csv")
OUT_CSV = os.path.join(BASE_DIR, "labeled_comments.csv")

# ─────────────────────────────────────────────────────────────
# LEKSIKON KATA KUNCI CYBERBULLYING BAHASA INDONESIA (INFORMAL)
# Dikelompokkan per sub-tipe untuk analisis granular + bobot intensitas (1-3)
# ─────────────────────────────────────────────────────────────

LEXICON = {
    "Penghinaan Intelektual": {
        # --- LEKSIKON ASLI ---
        "tolol": 3, "bego": 2, "bodoh": 2, "goblok": 3, "geblek": 2, "oon": 2,
        "dungu": 2, "idiot": 3, "bebal": 2, "ndeso": 1, "kampungan": 2,
        "plonga": 1, "plongo": 1, "gajelas": 1, "gak jelas": 1, "otak udang": 3,
        # --- TAMBAHAN ---
        "botol": 2, "otak botol": 3, "otak dengkul": 3,
        "budek": 1, "buta huruf": 2, "ga ngerti apa apa": 2, "gak ngerti apa apa": 2,
        "kurang otak": 3, "nol otak": 3, "otak kosong": 3, "otaknya kemana": 2,
        "lemot banget": 2, "lelet otak": 2, "blo'on": 3, "bloon": 3,
        "blo on": 3, "ga mikir": 2, "gak mikir": 2,
        "mikir dong": 1, "pake otak": 2, "pakai otak": 2, "mana otakmu": 3,
        "ga waras": 2, "gak waras": 2, "rusak otaknya": 3, "brengsek": 3,
    },
    "Penghinaan Fisik/Penampilan": {
        # --- LEKSIKON ASLI ---
        "jelek": 2, "gendut": 2, "item": 1, "ancur": 2, "burik": 2, "norak": 1,
        "kampret": 2, "buluk": 2, "dekil": 2, "cupu": 1, "kuntilanak": 2,
        "muka tembok": 3, "rupa": 1,
        # --- TAMBAHAN ---
        "gembrot": 2, "cungkring": 2, "kerdil": 2, "cebol": 2,
        "muka asem": 2, "muka masam": 2, "buruk rupa": 3, "wajah ancur": 2,
        "kayak hantu": 2, "kayak setan": 2, "muka keriput": 1, "ompong": 1,
        "botak plontos": 2, "bau badan": 2, "kumel": 2,
    },
    "Pelabelan Moral Negatif": {
        # --- LEKSIKON ASLI ---
        "munafik": 2, "munafiq": 2, "sakit jiwa": 3, "gila": 1, "sok": 1,
        "pencitraan": 2, "settingan": 1, "sandiwara": 1, "gimmick": 1, "gimik": 1,
        "gaada otak": 3, "ga punya otak": 3, "ga punya malu": 3, "gak punya malu": 3,
        "tak tau malu": 3, "tidak tau malu": 3, "memalukan": 2, "menjijikkan": 2,
        "jijik": 2, "najis": 2, "pelacur": 3, "lonte": 3, "bangsat": 3, "anjing": 2,
        "babi": 2, "setan": 2, "kafir": 2, "sombong": 1, "angkuh": 1, "belagu": 1,
        "songong": 2, "sok suci": 2, "sok alim": 2, "penipu": 2, "tukang bohong": 2,
        "bohong": 1, "sampah": 2, "rendahan": 2, "murahan": 2, "biadab": 2, "keji": 2,
        "kejam": 1, "tega": 1, "buzer": 1, "buzzer": 1, "menyampah": 2,
        # --- TAMBAHAN ---
        "asu": 3, "bajingan": 3, "bajingan lu": 3, "bajingan kau": 3,
        "tai lu": 3, "tahi lu": 3, "tai banget": 2,
        "keparat": 3, "brengsek": 3, "brengsek lu": 3,
        "kurang ajar": 3, "tidak tahu adat": 2, "gak tau adat": 2,
        "nista": 2, "hina": 2, "menghina": 2, "merendahkan": 2,
        "bedebah": 3, "jahanam": 3, "durjana": 2,
        "maling": 2, "koruptor": 2, "penipu ulung": 3, "pembohong": 2,
        "tukang tipu": 3, "hipokrit": 2, "dua muka": 2, "muka dua": 2,
        "pencitraan doang": 2,
        "gak ada gunanya": 2, "ga ada gunanya": 2, "tidak berguna": 2,
        "ga berguna": 2, "gak berguna": 2, "sampah masyarakat": 3,
        "benalu": 2, "parasit": 2, "iblis": 2, "terkutuk": 2,
    },
    "Komentar Misoginis/SARA": {
        # --- LEKSIKON ASLI ---
        "perawan tua": 2, "betina": 2, "cewek murahan": 3,
        "cewek gatel": 3, "om senang": 2, "pesek": 2, "matre": 2,
        # --- TAMBAHAN ---
        "jablay": 3, "selingkuhan": 2, "pelonte": 3,
        "lacur": 3, "sundal": 3, "cewek gampangan": 3, "perempuan murahan": 3,
        "wanita murahan": 3, "cewek matre": 2, "cewe matre": 2,
        "cewek kaleng": 2, "janda murahan": 3,
        "bau lonte": 3, "dasar perempuan": 1, "dasar cewek": 1,
        "dasar cowok": 1, "dasar laki": 1, "laki brengsek": 3,
        "cowok sampah": 3, "laki sampah": 3,
        "murtad": 2, "agama rendahan": 3,
        "babi cina": 3, "anjing cina": 3,
    },
    "Harassment/Ancaman": {
        # --- LEKSIKON ASLI ---
        "mati aja": 3, "mampus": 3, "bunuh diri": 3, "kutuk": 2, "laknat": 2,
        "celaka": 2, "sialan": 2, "kualat": 1, "azab": 2, "neraka": 1,
        "halu": 1, "psikopat": 2, "stalker": 1, "cyberbully": 2, "bully": 2,
        "haters": 1, "muak": 2, "stres lu": 2, "stress lu": 2,
        "apa mau lu": 1, "ngatain": 2, "minimal tau diri": 2,
        "pembenci": 2, "gembel": 2,
        # --- TAMBAHAN ---
        "sana mati": 3, "dasar mampus": 3, "keburu mati": 3,
        "matiin aja": 3, "habisi lu": 3, "hajar aja": 3,
        "gebuk": 2, "tonjok": 2, "tampar": 2,
        "mengancam": 2, "teror lu": 3,
        "tak doain celaka": 3, "semoga celaka": 3, "semoga mampus": 3,
        "doain lu mati": 3, "doain mampus": 3,
        "nyinyir": 2, "nyinyirin": 2, "benci banget": 2,
        "muak banget": 2, "muak liat": 2, "mau muntah liat": 2,
        "pergi sana": 1, "minggat": 2,
        "enyah": 2, "angkat kaki": 2, "hilang aja": 2,
        "uninstall hidup": 3,
    },
    "Sindiran/Sarkasme Halus": {
        # --- LEKSIKON ASLI ---
        "sombong": 2, "songong": 2, "belagu": 2, "sok tau": 2, "sok pinter": 2,
        "sok cantik": 1, "sok ganteng": 1, "gak modal": 1, "modal tampang": 2,
        "kasian deh": 1, "kasian banget": 1, "norak": 1, "alay": 1, "cringe": 1,
        "garing": 1, "lebay": 1, "baperan": 1, "caper": 2, "cari perhatian": 2,
        "settingan": 2, "sandiwara": 1, "gimmick": 2, "gimik": 2, "kasar amat": 2,
        "kasar bgt": 2, "aneh banget": 1, "gak nyambung": 1, "ga nyambung": 1,
        "jangan sombong": 2, "sok suci": 2,
        # --- TAMBAHAN ---
        "sok keren": 1, "sok asik": 1, "sok baik": 1, "sok alim": 1,
        "sok bijak": 1, "sok dewasa": 1, "sok intelek": 2, "sok pintar": 2,
        "sok tahu": 2, "ngelunjak": 2, "kebangetan": 2, "keterlaluan": 2,
        "lebay banget": 2, "drama banget": 2, "drama queen": 2,
        "baperan banget": 2, "baper mulu": 1,
        "gak usah lebay": 2, "ga usah lebay": 2,
        "garing banget": 2,
        "siapa yang minta": 2, "siapa yang nanya": 2, "ga ada yang nanya": 2,
        "pendapatmu ga penting": 2,
        "toxic banget": 2, "receh banget": 2,
        "kurang gaul": 1, "kuper": 1, "ga ada kelasnya": 2,
    },
}

FLAT_LEXICON = {}
for subtype, words in LEXICON.items():
    for w, weight in words.items():
        FLAT_LEXICON[w] = (subtype, weight)

NEGATORS = {"bukan", "tidak", "gak", "ga", "nggak", "bukannya"}

def word_pattern(kw):
    if " " in kw:
        return re.compile(re.escape(kw))
    return re.compile(r"(?<!\w)" + re.escape(kw) + r"(?!\w)")


def label_comment(text):
    if not text:
        return {
            "is_cyberbullying": 0, "subtype": "Bukan Cyberbullying",
            "matched_keywords": "", "n_matched": 0, "intensity_score": 0,
            "has_negation_nearby": False,
        }

    matched = []
    total_weight = 0
    for kw, (subtype, weight) in FLAT_LEXICON.items():
        if word_pattern(kw).search(text):
            matched.append((kw, subtype, weight))
            total_weight += weight

    has_negation = any(neg in text.split() for neg in NEGATORS)

    if not matched:
        return {
            "is_cyberbullying": 0, "subtype": "Bukan Cyberbullying",
            "matched_keywords": "", "n_matched": 0, "intensity_score": 0,
            "has_negation_nearby": has_negation,
        }

    subtype_weights = {}
    for kw, subtype, weight in matched:
        subtype_weights[subtype] = subtype_weights.get(subtype, 0) + weight
    dominant_subtype = max(subtype_weights, key=subtype_weights.get)

    return {
        "is_cyberbullying": 1,
        "subtype": dominant_subtype,
        "matched_keywords": ",".join(kw for kw, _, _ in matched),
        "n_matched": len(matched),
        "intensity_score": total_weight,
        "has_negation_nearby": has_negation,
    }


with open(IN_CSV, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

for r in rows:
    label = label_comment(r["clean_text"])
    r.update(label)

n_cb = sum(1 for r in rows if r["is_cyberbullying"] == 1)
n_non = len(rows) - n_cb

print(f"Total komentar       : {len(rows)}")
print(f"Cyberbullying (label 1): {n_cb} ({n_cb/len(rows)*100:.1f}%)")
print(f"Non-cyberbullying (label 0): {n_non} ({n_non/len(rows)*100:.1f}%)")
print(f"Komentar dgn sinyal negasi berdekatan: {sum(1 for r in rows if r['has_negation_nearby'])}")

from collections import Counter
print("\nDistribusi sub-tipe (untuk yang berlabel cyberbullying):")
subtype_counts = Counter(r["subtype"] for r in rows if r["is_cyberbullying"] == 1)
for st, c in subtype_counts.most_common():
    print(f"  {st:35s}: {c}")

fieldnames = list(rows[0].keys())
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"\n✓ Tersimpan: {OUT_CSV}")

print("\n--- Contoh label CYBERBULLYING (5 sampel) ---")
samples_cb = [r for r in rows if r["is_cyberbullying"] == 1][:5]
for r in samples_cb:
    print(f"  [{r['subtype']}] \"{r['clean_text'][:60]}\" -> kw: {r['matched_keywords']}")

print("\n--- Contoh label NON-CYBERBULLYING (5 sampel) ---")
samples_non = [r for r in rows if r["is_cyberbullying"] == 0][:5]
for r in samples_non:
    print(f"  \"{r['clean_text'][:60]}\"")
