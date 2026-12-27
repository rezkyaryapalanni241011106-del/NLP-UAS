# -*- coding: utf-8 -*-
"""
buat_data.py -- pembangkit data pendukung proyek (dipakai notebook).

Karena kamus gkamus-id-en (HuggingFace) dan korpus Tatoeba/IDENTIC (OPUS) tidak dapat
diunduh pada lingkungan pengembangan ini, modul ini membangun pengganti yang
berformat sama dan dapat ditukar dengan data asli tanpa mengubah kode lain:

  data/kamus_id_en.tsv            kamus dwibahasa (kata<TAB>arti1|arti2<TAB>KELAS)
  data/korpus_paralel_latih.tsv   pasangan kalimat ID-EN untuk IBM Model 1 dan bigram
  data/uji_terjemahan_200.tsv     200 pasang uji (tidak ada di data latih), tag acuan
  data/uji_aplikasi_skenario.json skenario uji fungsi aplikasi (black box)
  data/pembagian_verifikasi.csv   pembagian 20 kalimat uji per anggota kelompok

Semua kalimat dibangkitkan dari templat bertata bahasa eksplisit (bukan dari
mt_transfer), sehingga acuan terjemahan tidak bergantung pada kode sistem.
"""
import csv
import json
import os
import random

# ----------------------------------------------------------------------------
# LEKSIKON: (id, en_tunggal, en_jamak | None bila tak terhitung)
# ----------------------------------------------------------------------------
NOUNS = [
    ("buku", "book", "books"), ("pensil", "pencil", "pencils"), ("meja", "table", "tables"),
    ("kursi", "chair", "chairs"), ("rumah", "house", "houses"), ("sekolah", "school", "schools"),
    ("kantor", "office", "offices"), ("pasar", "market", "markets"), ("toko", "shop", "shops"),
    ("taman", "park", "parks"), ("kota", "city", "cities"), ("desa", "village", "villages"),
    ("pantai", "beach", "beaches"), ("sungai", "river", "rivers"), ("gunung", "mountain", "mountains"),
    ("kamar", "room", "rooms"), ("dapur", "kitchen", "kitchens"), ("jalan", "road", "roads"),
    ("mobil", "car", "cars"), ("sepeda", "bicycle", "bicycles"), ("bus", "bus", "buses"),
    ("kereta", "train", "trains"), ("pesawat", "plane", "planes"), ("kapal", "ship", "ships"),
    ("anak", "child", "children"), ("guru", "teacher", "teachers"), ("siswa", "student", "students"),
    ("dokter", "doctor", "doctors"), ("petani", "farmer", "farmers"),
    ("nelayan", "fisherman", "fishermen"), ("pedagang", "trader", "traders"),
    ("sopir", "driver", "drivers"), ("teman", "friend", "friends"),
    ("tetangga", "neighbor", "neighbors"), ("kucing", "cat", "cats"), ("anjing", "dog", "dogs"),
    ("burung", "bird", "birds"), ("ikan", "fish", "fish"), ("kuda", "horse", "horses"),
    ("sapi", "cow", "cows"), ("ayam", "chicken", "chickens"), ("apel", "apple", "apples"),
    ("jeruk", "orange", "oranges"), ("pisang", "banana", "bananas"), ("nasi", "rice", None),
    ("roti", "bread", None), ("air", "water", None), ("susu", "milk", None),
    ("kopi", "coffee", None), ("teh", "tea", None), ("kue", "cake", "cakes"),
    ("telur", "egg", "eggs"), ("baju", "shirt", "shirts"), ("sepatu", "shoe", "shoes"),
    ("tas", "bag", "bags"), ("topi", "hat", "hats"), ("jam", "clock", "clocks"),
    ("telepon", "phone", "phones"), ("komputer", "computer", "computers"),
    ("lampu", "lamp", "lamps"), ("pintu", "door", "doors"), ("jendela", "window", "windows"),
    ("bunga", "flower", "flowers"), ("pohon", "tree", "trees"), ("cerita", "story", "stories"),
    ("lagu", "song", "songs"), ("film", "movie", "movies"), ("surat", "letter", "letters"),
    ("uang", "money", None), ("pekerjaan", "job", "jobs"), ("pelajaran", "lesson", "lessons"),
    ("ujian", "exam", "exams"), ("hadiah", "gift", "gifts"), ("koran", "newspaper", "newspapers"),
    ("majalah", "magazine", "magazines"), ("makanan", "food", None), ("minuman", "drink", "drinks"),
    ("hari", "day", "days"), ("ibu", "mother", "mothers"), ("ayah", "father", "fathers"),
    ("nenek", "grandmother", "grandmothers"), ("kakek", "grandfather", "grandfathers"),
    ("paman", "uncle", "uncles"), ("bibi", "aunt", "aunts"), ("perpustakaan", "library", "libraries"),
    ("bola", "ball", "balls"), ("musik", "music", None), ("meja makan", "dining table", "dining tables"),
]
# ungkapan multikata (MWE) tambahan: (id, en, kelas)
MWE = [("rumah sakit", "hospital", "N"), ("kamar mandi", "bathroom", "N"),
       ("bahasa inggris", "English", "N"), ("sepak bola", "football", "N"),
       ("hari ini", "today", "ADV"), ("terima kasih", "thank you", "X"),
       ("ibu kota", "capital city", "N"), ("kereta api", "train", "N")]

# (id, dasar, orang-3-tunggal, lampau, partisip, -ing, transitif)
VERBS = [
    ("membeli", "buy", "buys", "bought", "bought", "buying", True),
    ("makan", "eat", "eats", "ate", "eaten", "eating", True),
    ("minum", "drink", "drinks", "drank", "drunk", "drinking", True),
    ("membaca", "read", "reads", "read", "read", "reading", True),
    ("menulis", "write", "writes", "wrote", "written", "writing", True),
    ("melihat", "see", "sees", "saw", "seen", "seeing", True),
    ("mendengar", "hear", "hears", "heard", "heard", "hearing", True),
    ("menonton", "watch", "watches", "watched", "watched", "watching", True),
    ("mencuci", "wash", "washes", "washed", "washed", "washing", True),
    ("memasak", "cook", "cooks", "cooked", "cooked", "cooking", True),
    ("menyanyi", "sing", "sings", "sang", "sung", "singing", False),
    ("menari", "dance", "dances", "danced", "danced", "dancing", False),
    ("berlari", "run", "runs", "ran", "run", "running", False),
    ("berjalan", "walk", "walks", "walked", "walked", "walking", False),
    ("berenang", "swim", "swims", "swam", "swum", "swimming", False),
    ("bermain", "play", "plays", "played", "played", "playing", False),
    ("belajar", "study", "studies", "studied", "studied", "studying", False),
    ("bekerja", "work", "works", "worked", "worked", "working", False),
    ("tidur", "sleep", "sleeps", "slept", "slept", "sleeping", False),
    ("duduk", "sit", "sits", "sat", "sat", "sitting", False),
    ("berdiri", "stand", "stands", "stood", "stood", "standing", False),
    ("datang", "come", "comes", "came", "come", "coming", False),
    ("pergi", "go", "goes", "went", "gone", "going", False),
    ("membawa", "bring", "brings", "brought", "brought", "bringing", True),
    ("mengambil", "take", "takes", "took", "taken", "taking", True),
    ("memberi", "give", "gives", "gave", "given", "giving", True),
    ("menjual", "sell", "sells", "sold", "sold", "selling", True),
    ("membuka", "open", "opens", "opened", "opened", "opening", True),
    ("menutup", "close", "closes", "closed", "closed", "closing", True),
    ("memakai", "wear", "wears", "wore", "worn", "wearing", True),
    ("menggambar", "draw", "draws", "drew", "drawn", "drawing", True),
    ("membantu", "help", "helps", "helped", "helped", "helping", True),
    ("mengunjungi", "visit", "visits", "visited", "visited", "visiting", True),
    ("mengirim", "send", "sends", "sent", "sent", "sending", True),
    ("menerima", "receive", "receives", "received", "received", "receiving", True),
    ("mencari", "look for", "looks for", "looked for", "looked for", "looking for", True),
    ("menemukan", "find", "finds", "found", "found", "finding", True),
    ("mengajar", "teach", "teaches", "taught", "taught", "teaching", True),
    ("mencintai", "love", "loves", "loved", "loved", "loving", True),
    ("menyukai", "like", "likes", "liked", "liked", "liking", True),
    ("memiliki", "have", "has", "had", "had", "having", True),
    ("mengendarai", "drive", "drives", "drove", "driven", "driving", True),
    ("membersihkan", "clean", "cleans", "cleaned", "cleaned", "cleaning", True),
    ("memperbaiki", "repair", "repairs", "repaired", "repaired", "repairing", True),
    ("menanam", "plant", "plants", "planted", "planted", "planting", True),
    ("memotong", "cut", "cuts", "cut", "cut", "cutting", True),
    ("menunggu", "wait for", "waits for", "waited for", "waited for", "waiting for", True),
    ("bertemu", "meet", "meets", "met", "met", "meeting", True),
    ("berbicara", "speak", "speaks", "spoke", "spoken", "speaking", False),
    ("tersenyum", "smile", "smiles", "smiled", "smiled", "smiling", False),
    ("tertawa", "laugh", "laughs", "laughed", "laughed", "laughing", False),
    ("menangis", "cry", "cries", "cried", "cried", "crying", False),
    ("pulang", "go home", "goes home", "went home", "gone home", "going home", False),
    ("membangun", "build", "builds", "built", "built", "building", True),
    ("membuat", "make", "makes", "made", "made", "making", True),
    ("menggunakan", "use", "uses", "used", "used", "using", True),
]
# bentuk pasif (di-) yang dipakai pada templat: (id, indeks verba aktif)
PASSIVES = {"dibeli": "membeli", "dibaca": "membaca", "ditulis": "menulis", "dimakan": "makan",
            "diminum": "minum", "dibuat": "membuat", "dibawa": "membawa", "dibangun": "membangun",
            "dikirim": "mengirim", "dijual": "menjual", "dicuci": "mencuci", "dimasak": "memasak",
            "dilihat": "melihat", "diperbaiki": "memperbaiki", "dibersihkan": "membersihkan",
            "ditanam": "menanam", "dibuka": "membuka", "ditutup": "menutup"}
ADJS = [("merah", "red"), ("biru", "blue"), ("hijau", "green"), ("kuning", "yellow"), ("putih", "white"),
        ("hitam", "black"), ("besar", "big"), ("kecil", "small"), ("panjang", "long"), ("pendek", "short"),
        ("tinggi", "tall"), ("baru", "new"), ("lama", "old"), ("muda", "young"), ("cantik", "beautiful"),
        ("tampan", "handsome"), ("pintar", "smart"), ("rajin", "diligent"), ("malas", "lazy"),
        ("baik", "good"), ("mahal", "expensive"), ("murah", "cheap"), ("bersih", "clean"),
        ("kotor", "dirty"), ("enak", "delicious"), ("panas", "hot"), ("dingin", "cold"),
        ("cepat", "fast"), ("lambat", "slow"), ("senang", "happy"), ("sedih", "sad"),
        ("lelah", "tired"), ("lapar", "hungry"), ("haus", "thirsty"), ("kuat", "strong"),
        ("lemah", "weak"), ("penting", "important"), ("mudah", "easy"), ("sulit", "difficult"),
        ("ramai", "crowded"), ("sepi", "quiet"), ("bagus", "nice"), ("sakit", "sick"),
        ("sibuk", "busy"), ("kaya", "rich"), ("miskin", "poor"), ("berat", "heavy"), ("ringan", "light")]
HUMAN_ADJ = {"cantik", "tampan", "pintar", "rajin", "malas", "baik", "muda", "senang", "sedih", "lelah",
             "lapar", "haus", "kuat", "lemah", "kaya", "miskin", "sakit", "sibuk", "tinggi", "lama"}
ANIMAL_ADJ = {"besar", "kecil", "cepat", "lambat", "lapar", "haus", "kuat", "lemah", "muda", "sakit",
              "merah", "hitam", "putih", "kuning", "baik", "cantik", "pintar", "malas", "lelah", "senang"}
THING_ADJ = {"merah", "biru", "hijau", "kuning", "putih", "hitam", "besar", "kecil", "panjang", "pendek",
             "baru", "lama", "mahal", "murah", "bersih", "kotor", "berat", "ringan", "bagus", "penting"}
FOOD_ADJ = {"enak", "panas", "dingin", "mahal", "murah", "baru", "bersih", "kecil", "besar", "bagus"}
PLACE_ADJ = {"besar", "kecil", "bersih", "kotor", "baru", "lama", "ramai", "sepi", "bagus", "panas", "dingin",
             "indah" if False else "cantik", "mahal", "murah"}
NAMES = ["Budi", "Siti", "Andi", "Rina", "Ahmad", "Dewi", "Rudi", "Lina"]
PLACES_PROP = ["Makassar", "Jakarta", "Barru", "Bali", "Sulawesi", "Indonesia"]

# kata fungsi dan lainnya: (id, [arti], kelas)
FUNCTION = [
    ("saya", ["I"], "PRON"), ("aku", ["I"], "PRON"), ("kamu", ["you"], "PRON"), ("anda", ["you"], "PRON"),
    ("dia", ["he", "she"], "PRON"), ("ia", ["he", "she"], "PRON"), ("kami", ["we"], "PRON"),
    ("kita", ["we"], "PRON"), ("mereka", ["they"], "PRON"), ("nya", ["his", "her", "its"], "PRON"),
    ("ku", ["my"], "PRON"), ("mu", ["your"], "PRON"), ("itu", ["that"], "DET"), ("ini", ["this"], "DET"),
    ("tersebut", ["that"], "DET"),
    ("di", ["in", "at", "on"], "PREP"), ("ke", ["to"], "PREP"), ("dari", ["from"], "PREP"),
    ("dengan", ["with"], "PREP"), ("untuk", ["for"], "PREP"), ("pada", ["at", "on"], "PREP"),
    ("oleh", ["by"], "PREP"), ("tentang", ["about"], "PREP"), ("dalam", ["in"], "PREP"),
    ("antara", ["between"], "PREP"), ("bagi", ["for"], "PREP"), ("sejak", ["since"], "PREP"),
    ("sampai", ["until", "to"], "PREP"), ("bersama", ["together with"], "PREP"),
    ("dan", ["and"], "CONJ"), ("atau", ["or"], "CONJ"), ("tetapi", ["but"], "CONJ"),
    ("karena", ["because"], "CONJ"), ("jika", ["if"], "CONJ"), ("ketika", ["when"], "CONJ"),
    ("sehingga", ["so that"], "CONJ"), ("yang", ["that", "which", "who"], "CONJ"),
    ("sangat", ["very"], "ADV"), ("selalu", ["always"], "ADV"), ("sering", ["often"], "ADV"),
    ("jarang", ["rarely"], "ADV"), ("kemarin", ["yesterday"], "ADV"), ("besok", ["tomorrow"], "ADV"),
    ("sekarang", ["now"], "ADV"), ("tadi", ["earlier"], "ADV"), ("dulu", ["formerly"], "ADV"), ("nanti", ["later"], "ADV"),
    ("masih", ["still"], "ADV"), ("juga", ["also"], "ADV"), ("sekali", ["very"], "ADV"),
    ("hanya", ["only"], "ADV"), ("segera", ["soon"], "ADV"), ("lagi", ["again"], "ADV"),
    ("sudah", ["already"], "AUX"), ("telah", ["already"], "AUX"), ("akan", ["will"], "AUX"),
    ("sedang", ["currently"], "AUX"), ("belum", ["not yet"], "AUX"), ("bisa", ["can"], "AUX"),
    ("dapat", ["can"], "AUX"), ("harus", ["must"], "AUX"), ("boleh", ["may"], "AUX"),
    ("ingin", ["want"], "AUX"), ("mau", ["want"], "AUX"), ("perlu", ["need"], "AUX"),
    ("tidak", ["not"], "NEG"), ("bukan", ["not"], "NEG"), ("tak", ["not"], "NEG"),
    ("adalah", ["be"], "V"), ("merupakan", ["be"], "V"),
    ("satu", ["one"], "NUM"), ("dua", ["two"], "NUM"), ("tiga", ["three"], "NUM"),
    ("empat", ["four"], "NUM"), ("lima", ["five"], "NUM"), ("enam", ["six"], "NUM"),
    ("tujuh", ["seven"], "NUM"), ("delapan", ["eight"], "NUM"), ("sembilan", ["nine"], "NUM"),
    ("sepuluh", ["ten"], "NUM"), ("sebuah", ["a"], "NUM"), ("seorang", ["a"], "NUM"),
    ("seekor", ["a"], "NUM"),
    ("setiap", ["every"], "DET"), ("banyak", ["many"], "DET"), ("beberapa", ["some"], "DET"),
    ("semua", ["all"], "DET"), ("para", ["the"], "DET"), ("seluruh", ["all"], "DET"),
]
# kosakata tambahan umum (bukan templat) agar aplikasi dapat menerjemahkan kalimat lain
EXTRA = [
    ("pagi", ["morning"], "N"), ("malam", ["night", "evening"], "N"), ("sore", ["afternoon"], "N"),
    ("minggu", ["week", "Sunday"], "N"), ("bulan", ["month", "moon"], "N"), ("tahun", ["year"], "N"),
    ("waktu", ["time"], "N"), ("orang", ["person"], "N"), ("bahasa", ["language"], "N"),
    ("negara", ["country"], "N"), ("universitas", ["university"], "N"), ("mahasiswa", ["college student"], "N"),
    ("dosen", ["lecturer"], "N"), ("pasien", ["patient"], "N"), ("perawat", ["nurse"], "N"),
    ("pemerintah", ["government"], "N"), ("presiden", ["president"], "N"), ("berita", ["news"], "N"),
    ("masalah", ["problem"], "N"), ("kegiatan", ["activity"], "N"), ("hasil", ["result"], "N"),
    ("ketua", ["chairman"], "N"), ("posisi", ["position"], "N"), ("tim", ["team"], "N"),
    ("pelatih", ["coach"], "N"), ("izin", ["permission"], "N"), ("rencana", ["plan"], "N"),
    ("cuaca", ["weather"], "N"), ("hujan", ["rain"], "N"), ("kelas", ["class"], "N"),
    ("sejarah", ["history"], "N"), ("matematika", ["mathematics"], "N"), ("ilmu", ["science"], "N"),
    ("rapat", ["meeting"], "N"), ("acara", ["event"], "N"), ("keluarga", ["family"], "N"),
    ("senang", ["happy"], "ADJ"), ("aman", ["safe"], "ADJ"), ("kompak", ["solid"], "ADJ"),
    ("nyata", ["real"], "ADJ"), ("hebat", ["great"], "ADJ"), ("indah", ["beautiful", "lovely"], "ADJ"),
    ("memastikan", ["ensure"], "V"), ("menyambut", ["welcome"], "V"), ("meminta", ["ask for"], "V"),
    ("mengatakan", ["say"], "V"), ("mengetahui", ["know"], "V"), ("mengerti", ["understand"], "V"),
    ("berpikir", ["think"], "V"), ("membutuhkan", ["need"], "V"), ("menjadi", ["become"], "V"),
    ("terjadi", ["happen"], "V"), ("terletak", ["be located"], "V"), ("tiba", ["arrive"], "V"),
    ("berangkat", ["leave"], "V"), ("naik", ["go up", "ride"], "V"), ("turun", ["go down"], "V"),
    ("tinggal", ["live", "stay"], "V"), ("bangun", ["wake up"], "V"), ("mandi", ["take a bath"], "V"),
    ("berkata", ["say"], "V"), ("bertanya", ["ask"], "V"), ("menjawab", ["answer"], "V"),
    ("tahu", ["know"], "V"), ("suka", ["like"], "V"), ("ada", ["be"], "V"),
]


def dictionary_rows():
    """Baris kamus (kata, [arti], kelas): leksikon + fungsi + tambahan + bentuk pasif."""
    rows = []
    for i, sg, pl in [(a, b, c) for a, b, c in NOUNS]:
        rows.append((i, [sg], "N"))
    for i, en, pos in MWE:
        rows.append((i, [en], pos))
    for i, base, *_ in VERBS:
        rows.append((i, [base], "V"))
    for pas, act in PASSIVES.items():
        base = next(v[1] for v in VERBS if v[0] == act)
        rows.append((pas, [base], "V"))
    for i, en in ADJS:
        rows.append((i, [en], "ADJ"))
    for n in NAMES:
        rows.append((n.lower(), [n], "NAME"))
    for n in PLACES_PROP:
        rows.append((n.lower(), [n], "NAME"))
    rows.append(("inggris", ["English", "England"], "NAME"))
    rows += [(a, b, c) for a, b, c in FUNCTION]
    rows += [(a, b, c) for a, b, c in EXTRA]
    # senses tambahan agar IBM Model 1 punya pilihan (kata ambigu)
    rows += [("baik", ["kind"], "ADJ"), ("lama", ["long"], "ADJ"), ("jam", ["hour", "watch"], "N"),
             ("jalan", ["street", "way"], "N"), ("bola", ["ball"], "N"), ("hari", ["date"], "N")]
    return rows


def write_dictionary(path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Kamus ID->EN pengganti gkamus-id-en (format: kata<TAB>arti1|arti2<TAB>KELAS)\n")
        for w, ens, pos in dictionary_rows():
            f.write("%s\t%s\t%s\n" % (w, "|".join(ens), pos))


# ----------------------------------------------------------------------------
# GRAMATIKA TEMPLAT
# ----------------------------------------------------------------------------
NV = {v[0]: v for v in VERBS}
NOUN = {n[0]: n for n in NOUNS}
ADJ = dict(ADJS)

PEOPLE = ["anak", "guru", "siswa", "dokter", "petani", "nelayan", "pedagang", "sopir", "teman",
          "tetangga", "kucing", "anjing", "burung", "kuda", "sapi"]
KIN = ["ibu", "ayah", "nenek", "kakek", "paman", "bibi"]
THINGS = ["buku", "pensil", "meja", "kursi", "rumah", "mobil", "sepeda", "tas", "topi", "telepon",
          "komputer", "lampu", "pintu", "jendela", "baju", "sepatu", "kue", "jam"]
PLACES = {"rumah": "in", "kamar": "in", "dapur": "in", "kota": "in", "desa": "in", "taman": "in",
          "perpustakaan": "in", "sekolah": "at", "kantor": "at", "pasar": "at", "toko": "at", "pantai": "at"}
OBJECTS = {
    "membeli": ["baju", "sepatu", "tas", "topi", "buku", "apel", "jeruk", "pisang", "roti", "telepon",
                "komputer", "lampu", "mobil", "sepeda", "bunga", "kue", "telur", "pensil"],
    "makan": ["nasi", "roti", "apel", "pisang", "kue", "telur", "jeruk", "ikan", "ayam"],
    "minum": ["air", "susu", "kopi", "teh"],
    "membaca": ["buku", "koran", "majalah", "surat", "cerita"],
    "menulis": ["surat", "cerita", "buku", "lagu"],
    "melihat": ["kucing", "anjing", "burung", "kuda", "sapi", "pohon", "bunga", "gunung", "pantai"],
    "mendengar": ["lagu", "musik", "cerita"],
    "menonton": ["film"],
    "mencuci": ["baju", "sepatu", "topi", "mobil", "sepeda"],
    "memasak": ["nasi", "ikan", "ayam", "telur"],
    "membawa": ["buku", "tas", "payung" if False else "topi", "telepon", "kue", "bunga"],
    "mengambil": ["buku", "tas", "topi", "pensil", "apel", "roti"],
    "memberi": ["hadiah", "uang", "buku", "bunga", "kue"],
    "menjual": ["mobil", "sepeda", "telepon", "komputer", "ikan", "ayam", "baju", "sepatu"],
    "membuka": ["pintu", "jendela", "buku", "tas"],
    "menutup": ["pintu", "jendela", "buku", "tas"],
    "memakai": ["baju", "sepatu", "topi"],
    "menggambar": ["bunga", "pohon", "rumah", "kucing", "burung"],
    "membantu": ["ibu", "ayah", "teman", "tetangga", "guru"],
    "mengunjungi": ["rumah", "sekolah", "pasar", "toko", "taman", "kota", "desa", "pantai", "perpustakaan"],
    "mengirim": ["surat", "hadiah", "buku", "uang"],
    "menerima": ["surat", "hadiah", "uang", "bunga"],
    "mencari": ["buku", "tas", "topi", "kucing", "anjing", "pekerjaan", "rumah", "teman"],
    "menemukan": ["buku", "tas", "uang", "kucing", "topi"],
    "mengajar": ["anak", "siswa"],
    "mencintai": ["ibu", "ayah", "nenek", "kakek", "teman", "anak"],
    "menyukai": ["kucing", "anjing", "musik", "film", "kopi", "teh", "kue", "bunga"],
    "memiliki": ["rumah", "mobil", "sepeda", "toko", "kucing", "anjing", "komputer", "telepon"],
    "mengendarai": ["mobil", "sepeda", "bus", "kuda"],
    "membersihkan": ["rumah", "kamar", "dapur", "meja", "jendela", "pintu"],
    "memperbaiki": ["mobil", "sepeda", "telepon", "komputer", "pintu", "jendela", "lampu", "kursi", "meja"],
    "menanam": ["pohon", "bunga", "pisang"],
    "memotong": ["kue", "roti", "apel", "ayam", "pohon", "ikan"],
    "menunggu": ["bus", "kereta", "pesawat", "teman", "ibu", "ayah"],
    "bertemu": ["teman", "guru", "dokter", "tetangga", "nenek", "kakek", "paman", "bibi"],
    "membangun": ["rumah", "sekolah", "toko", "kantor", "pasar"],
    "membuat": ["kue", "roti", "lampu", "meja", "kursi", "lagu", "cerita"],
    "menggunakan": ["komputer", "telepon", "sepeda", "mobil", "tas", "pensil"],
}
VERBS_INTR = [v[0] for v in VERBS if not v[6]]
VERBS_PASSIVE = ["dibeli", "dibaca", "ditulis", "dimakan", "diminum", "dibuat", "dibawa", "dibangun",
                 "dikirim", "dijual", "dicuci", "dimasak", "dilihat", "diperbaiki", "dibersihkan", "ditanam",
                 "dibuka", "ditutup"]
PASSIVE_OBJ = {"dibeli": THINGS, "dibaca": ["buku", "surat", "koran", "majalah", "cerita"],
               "ditulis": ["surat", "cerita", "buku", "lagu"], "dimakan": ["apel", "kue", "roti", "telur"],
               "diminum": [], "dibuat": ["kue", "meja", "kursi", "lampu", "lagu"],
               "dibawa": ["tas", "buku", "topi"], "dibangun": ["rumah", "sekolah", "toko", "kantor", "pasar"],
               "dikirim": ["surat", "hadiah", "buku"], "dijual": ["mobil", "sepeda", "rumah", "telepon", "komputer"],
               "dicuci": ["baju", "sepatu", "topi", "mobil"], "dimasak": ["ikan", "ayam", "telur"],
               "dilihat": ["kucing", "anjing", "burung", "pohon"], "diperbaiki": ["mobil", "sepeda", "pintu", "jendela", "lampu", "kursi", "meja", "telepon", "komputer"],
               "dibersihkan": ["rumah", "kamar", "dapur", "meja", "jendela", "pintu"],
               "ditanam": ["pohon", "bunga"], "dibuka": ["pintu", "jendela", "buku", "tas"],
               "ditutup": ["pintu", "jendela", "buku", "tas"]}
NUMS = [("dua", "two"), ("tiga", "three"), ("empat", "four"), ("lima", "five")]
POSS_PRON = [("saya", "my", 1, False), ("kami", "our", 1, True), ("mereka", "their", 3, True), ("kamu", "your", 2, False)]


FOODS = {"nasi", "roti", "air", "susu", "kopi", "teh", "kue", "telur", "apel", "jeruk", "pisang", "ikan",
         "ayam", "makanan", "minuman"}
ANIMALS = {"kucing", "anjing", "burung", "kuda", "sapi", "ikan", "ayam"}
PLACE_N = {"rumah", "sekolah", "kantor", "pasar", "toko", "taman", "kota", "desa", "pantai", "sungai",
           "gunung", "kamar", "dapur", "jalan", "perpustakaan"}
HUMANS = {"anak", "guru", "siswa", "dokter", "petani", "nelayan", "pedagang", "sopir", "teman", "tetangga",
          "ibu", "ayah", "nenek", "kakek", "paman", "bibi"}


def adj_pool(noun):
    if noun in HUMANS:
        return [a for a in ADJS if a[0] in HUMAN_ADJ]
    if noun in ANIMALS and noun not in FOODS:
        return [a for a in ADJS if a[0] in ANIMAL_ADJ]
    if noun in FOODS:
        return [a for a in ADJS if a[0] in FOOD_ADJ]
    if noun in PLACE_N:
        return [a for a in ADJS if a[0] in PLACE_ADJ]
    return [a for a in ADJS if a[0] in THING_ADJ]


def aan(word):
    w = word.lower()
    if w.startswith(("uni", "use", "one", "hour")):
        return "an" if w.startswith("hour") else "a"
    return "an" if w[0] in "aeiou" else "a"


def en_noun(i, plural):
    n = NOUN.get(i)
    if n:
        return n[2] if plural else n[1]
    return i


def np_parts(rnd, noun, role, allow_bare=True, adj_prob=0.35):
    """Bangun FN. Mengembalikan (token_id[(tok,tag)], en_str, plural?, person) atau None."""
    n = NOUN[noun]
    unc = n[2] is None
    pool = adj_pool(noun)
    adj = rnd.choice(pool) if (rnd.random() < adj_prob and pool) else None
    if unc:
        adj = None
    kinds = ["dem", "dem", "poss", "poss"]
    if allow_bare:
        kinds += ["bare", "bare", "bare"]
    if not unc:
        kinds += ["num", "quant", "redup"] if role == "obj" else ["num", "dem"]
    kind = rnd.choice(kinds)
    idt = [(noun, "NNO")]
    adj_id = [(adj[0], "ADJ")] if adj else []
    adj_en = [adj[1]] if adj else []
    if kind == "bare":
        if unc:
            return idt, n[1], False, 3
        first = adj_en[0] if adj_en else n[1]
        return idt + adj_id, " ".join([aan(first)] + adj_en + [n[1]]), False, 3
    if kind == "dem":
        d = rnd.choice([("itu", "that"), ("ini", "this")])
        return idt + adj_id + [(d[0], "ART")], " ".join([d[1]] + adj_en + [n[1]]), False, 3
    if kind == "poss":
        p = rnd.choice(POSS_PRON)
        return idt + adj_id + [(p[0], "PRN")], " ".join([p[1]] + adj_en + [n[1]]), False, 3
    if kind == "num":
        d = rnd.choice(NUMS)
        return [(d[0], "NUM")] + idt + adj_id, " ".join([d[1]] + adj_en + [n[2]]), True, 3
    if kind == "quant":
        q = rnd.choice([("banyak", "many"), ("beberapa", "some"), ("semua", "all")])
        return [(q[0], "KUA")] + idt + adj_id, " ".join([q[1]] + adj_en + [n[2]]), True, 3
    if kind == "redup":
        return [(noun + "-" + noun, "NNO")] + adj_id, " ".join(adj_en + [n[2]]), True, 3
    return None


def subject(rnd, kind=None):
    """Subjek: (token_id, en, orang, jamak)."""
    kind = kind or rnd.choice(["pron", "pron", "name", "name", "np", "np", "kin"])
    if kind == "pron":
        p = rnd.choice([("saya", "I", 1, False), ("kami", "we", 1, True), ("mereka", "they", 3, True),
                        ("kamu", "you", 2, False), ("dia", "he", 3, False)])
        return [(p[0], "PRN")], p[1], p[2], p[3]
    if kind == "name":
        n = rnd.choice(NAMES)
        return [(n, "NNP")], n, 3, False
    if kind == "kin":
        k = rnd.choice(KIN)
        p = rnd.choice(POSS_PRON[:2])
        return [(k, "NNO"), (p[0], "PRN")], "%s %s" % (p[1], NOUN[k][1]), 3, p[3] if False else False
    noun = rnd.choice(PEOPLE)
    r = np_parts(rnd, noun, "subj", allow_bare=False)
    ids, en, plural, _ = r
    return ids, en, 3, plural


def cap(s):
    return s[:1].upper() + s[1:]


def be_en(tense, person, plural):
    if tense == "past":
        return "were" if plural or person == 2 else "was"
    if person == 1 and not plural:
        return "am"
    return "are" if plural or person == 2 else "is"


def verb_en(v, tense, prog, neg, person, plural):
    """Rangkaian kata kerja Inggris dari bentuk yang tertulis eksplisit pada leksikon."""
    _, base, s3, past, pp, ing, _ = NV[v] if isinstance(v, str) else v
    third = person == 3 and not plural
    if tense == "future":
        return ["will"] + (["not"] if neg else []) + [base]
    if prog:
        return [be_en(tense, person, plural)] + (["not"] if neg else []) + [ing]
    if tense == "past":
        return ["did", "not", base] if neg else [past]
    if neg:
        return ["does" if third else "do", "not", base]
    return [s3 if third else base]


def tense_markers(rnd, tense, neg):
    """Penanda kala: (front_id, front_en, tame_id, end_id, end_en, prog)."""
    if tense == "present":
        c = rnd.choice(["none", "none", "end", "adv"] if not neg else ["none", "none", "end"])
        if c == "end":
            return dict(end=[("setiap", "KUA"), ("hari", "NNO")], end_en=["every", "day"])
        if c == "adv":
            a = rnd.choice([("selalu", "always"), ("sering", "often"), ("jarang", "rarely")])
            return dict(adv=[(a[0], "ADV")], adv_en=[a[1]])
        return {}
    if tense == "past":
        c = rnd.choice(["front", "front", "sudah", "telah"])
        if c == "front":
            return dict(front=[("kemarin", "ADV")], front_en=["yesterday"])
        return dict(tame=[(c, "TAME")])
    if tense == "future":
        c = rnd.choice(["akan", "akan", "front"])
        if c == "front":
            return dict(front=[("besok", "ADV")], front_en=["tomorrow"])
        return dict(tame=[("akan", "TAME")])
    if tense == "prog":
        c = rnd.choice(["none", "now"])
        return dict(tame=[("sedang", "TAME")], end=[("sekarang", "ADV")] if c == "now" else [],
                    end_en=["now"] if c == "now" else [])
    return {}


def build_svo(rnd):
    tense = rnd.choice(["present", "present", "past", "past", "future", "future", "prog"])
    neg = rnd.random() < 0.25
    intr = rnd.random() < 0.22
    v = rnd.choice(VERBS_INTR) if intr else rnd.choice(list(OBJECTS))
    sid, sen, person, plural = subject(rnd)
    mk = tense_markers(rnd, tense, neg)
    if neg and tense == "past":
        mk = dict(front=[("kemarin", "ADV")], front_en=["yesterday"])
    t_en = "past" if tense == "past" else ("future" if tense == "future" else "present")
    prog = tense == "prog"
    ids, en = [], []
    if mk.get("front"):
        ids += mk["front"]
        en += mk["front_en"]
    ids += sid
    en.append(sen)
    # urutan ID: S [adv] [tame] [tidak] V
    ids += mk.get("adv", [])
    if neg:
        ids.append(("tidak", "NEG"))
    ids += mk.get("tame", [])
    ids.append((v, "VBI" if intr else "VBT"))
    chain = verb_en(v, t_en, prog, neg, person, plural)
    if mk.get("adv_en"):
        # adverbia frekuensi: setelah auxiliary pertama bila ada, atau sebelum verba utama
        chain = chain[:-1] + mk["adv_en"] + chain[-1:] if len(chain) == 1 else \
            [chain[0]] + chain[1:-1] + mk["adv_en"] + chain[-1:] if False else mk["adv_en"] + chain
        if len(chain) > 1:
            chain = chain  # S always V
    en += chain
    if not intr:
        o = rnd.choice(OBJECTS[v])
        if o in NOUN:
            r = np_parts(rnd, o, "obj")
            oid, oen = r[0], r[1]
        else:
            oid, oen = [(o, "NNO")], o
        ids += oid
        en.append(oen)
    if rnd.random() < 0.3:
        pl = rnd.choice(list(PLACES))
        d = rnd.choice([("itu", "that"), ("ini", "this"), ("saya", "my")])
        ids += [("di", "PPO"), (pl, "NNO"), (d[0], "ART" if d[0] in ("itu", "ini") else "PRN")]
        en += [PLACES[pl], d[1], NOUN[pl][1]]
    ids += mk.get("end", [])
    en += mk.get("end_en", [])
    return ids, en, "SVO-" + tense + ("-neg" if neg else "")


def build_cop_adj(rnd):
    tense = rnd.choice(["present", "present", "past", "future"])
    neg = rnd.random() < 0.2
    sid, sen, person, plural = subject(rnd) if rnd.random() < 0.4 else (None, None, None, None)
    if sid is None:
        noun = rnd.choice(THINGS)
        n = NOUN[noun]
        d = rnd.choice([("itu", "that"), ("ini", "this")])
        poss = rnd.random() < 0.4
        if poss:
            p = rnd.choice(POSS_PRON)
            sid, sen = [(noun, "NNO"), (p[0], "PRN")], "%s %s" % (p[1], n[1])
        else:
            sid, sen = [(noun, "NNO"), (d[0], "ART")], "%s %s" % (d[1], n[1])
        person, plural = 3, False
    head = sid[0][0]
    if sid[0][1] == "NNP" or sid[0][1] == "PRN":
        pool = [a for a in ADJS if a[0] in HUMAN_ADJ]
    elif head in HUMANS or head in ANIMALS:
        pool = adj_pool(head)
    else:
        pool = adj_pool(head)
    adj = rnd.choice(pool)
    very = rnd.random() < 0.3
    mk = tense_markers(rnd, "future" if tense == "future" else tense, neg) if tense != "present" else {}
    if neg and tense == "past":
        mk = dict(front=[("kemarin", "ADV")], front_en=["yesterday"])
    ids, en = [], []
    if mk.get("front"):
        ids += mk["front"]; en += mk["front_en"]
    ids += sid; en.append(sen)
    if neg:
        ids.append(("tidak", "NEG"))
    ids += mk.get("tame", [])
    if very:
        ids.append(("sangat", "ADV"))
    ids.append((adj[0], "ADJ"))
    be = be_en(tense if tense != "future" else "present", person, plural)
    if tense == "future":
        en += ["will"] + (["not"] if neg else []) + ["be"]
    else:
        en += [be_en(tense, person, plural)] + (["not"] if neg else [])
    if very:
        en.append("very")
    en.append(adj[1])
    return ids, en, "COP-ADJ-" + tense + ("-neg" if neg else "")


def build_cop_np(rnd):
    sid, sen, person, plural = subject(rnd, rnd.choice(["pron", "name", "kin"]))
    if plural:
        sid, sen, person, plural = [("dia", "PRN")], "he", 3, False
    job = rnd.choice(["guru", "siswa", "dokter", "petani", "nelayan", "pedagang", "sopir", "tetangga", "teman"])
    n = NOUN[job]
    tense = rnd.choice(["present", "present", "past"])
    ids, en = [], []
    if tense == "past":
        ids += [("dulu", "ADV")]
        en += ["formerly"]
    ids += sid; en.append(sen)
    neg = rnd.random() < 0.15
    if neg:
        ids.append(("bukan", "NEG"))
    else:
        ids.append(("adalah", "VBL"))
    en += [be_en(tense, person, plural)] + (["not"] if neg else [])
    if rnd.random() < 0.5 and not neg:
        ids.append(("seorang", "NUM"))
    ids.append((job, "NNO"))
    en += [aan(n[1]), n[1]]
    return ids, en, "COP-NP"


def build_passive(rnd):
    pas = rnd.choice(VERBS_PASSIVE)
    objs = PASSIVE_OBJ[pas]
    if not objs:
        pas, objs = "dibeli", PASSIVE_OBJ["dibeli"]
    o = rnd.choice(objs)
    n = NOUN[o]
    d = rnd.choice([("itu", "that"), ("ini", "this")])
    act = NV[PASSIVES[pas]]
    tense = rnd.choice(["past", "past", "future"])
    ag = rnd.choice([([("ibu", "NNO"), ("saya", "PRN")], "my mother"), ([("ayah", "NNO"), ("saya", "PRN")], "my father"),
                     ([("guru", "NNO"), ("itu", "ART")], "that teacher"), ([("Budi", "NNP")], "Budi"),
                     ([("Siti", "NNP")], "Siti"), ([("mereka", "PRN")], "them")])
    ids, en = [], []
    if tense == "past":
        ids += [("kemarin", "ADV")]; en += ["yesterday"]
    ids += [(o, "NNO"), (d[0], "ART")]
    en += [d[1], n[1]]
    if tense == "future":
        ids.append(("akan", "TAME"))
        en += ["will", "be", act[4]]
    else:
        en += ["was", act[4]]
    ids.append((pas, "VBP"))
    if rnd.random() < 0.8:
        ids.append(("oleh", "PPO"))
    ids += ag[0]
    en += ["by", ag[1]]
    return ids, en, "PASIF-" + tense


def build_modal(rnd):
    sid, sen, person, plural = subject(rnd, rnd.choice(["pron", "pron", "name"]))
    modal = rnd.choice([("bisa", "can"), ("harus", "must"), ("ingin", "want to"), ("tidak bisa", "cannot")])
    third = person == 3 and not plural
    if modal[0] == "tidak bisa":
        mid, men = [("tidak", "NEG"), ("bisa", "TAME")], ["cannot"]
    elif modal[0] == "ingin":
        mid, men = [("ingin", "TAME")], ["wants to" if third else "want to"]
    else:
        mid, men = [(modal[0], "TAME")], [modal[1]]
    intr = rnd.random() < 0.5
    v = rnd.choice(VERBS_INTR) if intr else rnd.choice(list(OBJECTS))
    ids = sid + mid + [(v, "VBI" if intr else "VBT")]
    en = [sen] + men + [NV[v][1]]
    if not intr:
        o = rnd.choice(OBJECTS[v])
        if o in NOUN:
            r = np_parts(rnd, o, "obj")
            ids += r[0]; en.append(r[1])
        else:
            ids.append((o, "NNO")); en.append(o)
    return ids, en, "MODAL"


def build_coord(rnd):
    sid, sen, person, plural = subject(rnd, rnd.choice(["pron", "name"]))
    v = rnd.choice(["membeli", "makan", "menjual", "membawa", "mengambil", "menanam"])
    objs = [o for o in OBJECTS[v] if NOUN[o][2] is not None]
    if len(objs) < 2:
        return build_svo(rnd)
    a, b = rnd.sample(objs, 2)
    tense = rnd.choice(["present", "past"])
    mk = tense_markers(rnd, tense, False)
    ids, en = [], []
    if mk.get("front"):
        ids += mk["front"]; en += mk["front_en"]
    ids += sid + mk.get("tame", []) + [(v, "VBT"), (a, "NNO"), ("dan", "CCN"), (b, "NNO")]
    en += [sen] + verb_en(v, tense, False, False, person, plural) + [aan(NOUN[a][1]), NOUN[a][1], "and", aan(NOUN[b][1]), NOUN[b][1]]
    return ids, en, "KOORDINASI"


def build_clitic(rnd):
    """Klitika -ku/-mu/-nya menempel pada nomina (ditulis menyatu)."""
    noun = rnd.choice(THINGS)
    n = NOUN[noun]
    cl = rnd.choice([("ku", "my", 1), ("mu", "your", 2), ("nya", "his", 3)])
    adj = rnd.choice(ADJS)
    tense = rnd.choice(["present", "present", "past"])
    pool = adj_pool(noun)
    adj = rnd.choice(pool)
    ids = [(noun + cl[0], "NNO PRK"), (adj[0], "ADJ")]
    en = [cl[1], n[1], be_en(tense, 3, False), adj[1]]
    if tense == "past":
        ids.insert(0, ("kemarin", "ADV")); en.insert(0, "yesterday")
    return ids, en, "KLITIKA"


TEMPLATES = [(build_svo, 0.50), (build_cop_adj, 0.15), (build_cop_np, 0.07), (build_passive, 0.08),
             (build_modal, 0.10), (build_coord, 0.04), (build_clitic, 0.06)]


def render(ids, en, tag):
    toks = [t for t, _ in ids]
    first = toks[0]
    toks[0] = cap(first)
    idtxt = " ".join(toks) + "."
    entxt = cap(" ".join(en)) + "."
    entxt = entxt.replace(" i ", " I ").replace("I'M", "I'm")
    if entxt.startswith("i "):
        entxt = "I " + entxt[2:]
    tags = " ".join(t for _, t in ids).split() + ["PUN"]
    return idtxt, entxt, tags, tag


def gen_pairs(n, rnd, exclude=None):
    exclude = exclude or set()
    out, seen = [], set()
    fns = [f for f, _ in TEMPLATES]
    wts = [w for _, w in TEMPLATES]
    guard = 0
    while len(out) < n and guard < n * 80:
        guard += 1
        f = rnd.choices(fns, wts)[0]
        try:
            ids, en, tag = f(rnd)
        except Exception:
            continue
        idtxt, entxt, tags, tg = render(ids, en, tag)
        if idtxt in seen or idtxt in exclude:
            continue
        if len(idtxt.split()) > 15:
            continue
        seen.add(idtxt)
        out.append((idtxt, entxt, tags, tg))
    return out


# ----------------------------------------------------------------------------
# SKENARIO UJI APLIKASI (BLACK BOX)
# ----------------------------------------------------------------------------
SCENARIOS = [
    # id, kategori, masukan, harapan(exact), jenis cek
    ("S01", "SVO dasar", "Saya membeli buku merah.", "I buy a red book.", "exact"),
    ("S02", "SVO dasar", "Mereka makan nasi.", "They eat rice.", "exact"),
    ("S03", "Urutan N+ADJ", "Dia membeli mobil baru.", "he buys a new car.", "contains_ci"),
    ("S04", "Posesif", "Buku saya merah.", "My book is red.", "exact"),
    ("S05", "Penunjuk", "Anak itu bermain bola.", "That child plays", "startswith"),
    ("S06", "Numeral + jamak", "Saya membeli dua buku.", "I buy two books.", "exact"),
    ("S07", "Kala lampau", "Kemarin kami menonton film.", "Yesterday we watched", "startswith"),
    ("S08", "Kala depan", "Saya akan membaca buku itu.", "I will read that book.", "exact"),
    ("S09", "Kala sedang", "Budi sedang makan roti.", "Budi is eating", "startswith"),
    ("S10", "Negasi sekarang", "Saya tidak minum kopi.", "I do not drink coffee.", "exact"),
    ("S11", "Negasi lampau", "Kemarin Siti tidak membeli buku.", "Yesterday Siti did not buy", "startswith"),
    ("S12", "Negasi depan", "Mereka tidak akan datang.", "They will not come.", "exact"),
    ("S13", "Kopula + adjektiva", "Rumah itu besar.", "That house is big.", "exact"),
    ("S14", "Kopula + sangat", "Buku ini sangat mahal.", "This book is very expensive.", "exact"),
    ("S15", "Kopula + nomina", "Dia adalah seorang guru.", "He is a teacher.", "exact"),
    ("S16", "Pasif", "Kemarin rumah itu dibangun oleh ayah saya.", "Yesterday that house was built by my father.", "exact"),
    ("S17", "Modal", "Saya bisa berenang.", "I can swim.", "exact"),
    ("S18", "Modal ingin", "Dia ingin membeli sepatu.", "wants to buy", "contains_ci"),
    ("S19", "Reduplikasi", "Anak-anak itu belajar.", "Those children study.", "exact"),
    ("S20", "Klitika", "Rumahku besar.", "My house is big.", "exact"),
    ("S21", "Koordinasi", "Saya membeli apel dan jeruk.", "I buy an apple and an orange.", "exact"),
    ("S22", "Frasa depan", "Mereka makan nasi di rumah saya.", "in my house", "contains_ci"),
    ("S23", "Kata tak dikenal", "Saya membeli xylofonia.", None, "warning:xylofonia"),
    ("S24", "Masukan kosong", "", None, "error_empty"),
    ("S25", "Hanya spasi", "     ", None, "error_empty"),
    ("S26", "Melebihi 15 kata", "Saya membeli buku merah di toko besar itu dan kemudian saya membaca buku itu di rumah saya sampai malam hari ini.", None, "warning:15 kata"),
    ("S27", "Huruf kapital semua", "SAYA MEMBELI BUKU.", "I buy a book.", "ignore_article"),
    ("S28", "Spasi berlebih", "  Saya   membeli    buku  merah . ", "red book", "contains_ci"),
    ("S29", "Tanpa tanda baca", "Dia makan nasi", "He eats rice", "startswith_ci"),
    ("S30", "Angka", "Saya membeli 3 buku.", "3 books", "contains_ci"),
    ("S31", "Nama tempat", "Saya pergi ke Makassar.", "Makassar", "contains_ci"),
    ("S32", "Ungkapan multikata", "Ibu pergi ke rumah sakit.", "hospital", "contains_ci"),
    ("S33", "Kalimat tak lazim", "Merah besar cepat dua ke.", None, "no_crash"),
    ("S34", "Hanya tanda baca", "...", None, "error_empty"),
    ("S35", "Kuantor", "Beberapa siswa membaca buku.", "Some students read", "startswith"),
]



# ----------------------------------------------------------------------------
# KALIMAT ALAMI BUATAN TANGAN (di luar templat; tidak dipakai menyetel aturan)
# ----------------------------------------------------------------------------
NATURAL = [
    ("Kemarin saya membaca koran di perpustakaan.", "Yesterday I read a newspaper in the library."),
    ("Ibu sedang memasak nasi di dapur.", "The mother is cooking rice in the kitchen."),
    ("Anak saya akan pergi ke sekolah besok.", "My child will go to school tomorrow."),
    ("Guru itu mengajar matematika.", "That teacher teaches mathematics."),
    ("Mereka tidak suka hujan.", "They do not like rain."),
    ("Dokter itu tinggal di kota besar.", "That doctor lives in a big city."),
    ("Presiden akan mengunjungi desa itu.", "The president will visit that village."),
    ("Anak-anak bermain bola di taman.", "The children play ball in the park."),
    ("Pemerintah membangun sekolah baru.", "The government builds a new school."),
    ("Saya tidak bisa berenang.", "I cannot swim."),
    ("Nenek saya sedang membaca surat.", "My grandmother is reading a letter."),
    ("Hari ini cuaca sangat panas.", "Today the weather is very hot."),
    ("Mahasiswa itu belajar bahasa inggris.", "That college student studies English."),
    ("Dia adalah dosen di universitas itu.", "He is a lecturer at that university."),
    ("Kami menonton film baru kemarin.", "We watched a new movie yesterday."),
    ("Ayah sudah pulang.", "The father went home."),
    ("Petani menanam pohon besar di desa.", "The farmer plants a big tree in the village."),
    ("Perawat itu membantu pasien.", "That nurse helps patients."),
    ("Saya ingin minum teh panas.", "I want to drink hot tea."),
    ("Kucing itu tidur di meja.", "That cat sleeps on the table."),
    ("Siswa rajin belajar setiap hari.", "Diligent students study every day."),
    ("Mereka akan datang nanti.", "They will come later."),
    ("Rumah itu tidak mahal.", "That house is not expensive."),
    ("Buku ini sangat penting.", "This book is very important."),
    ("Kami sedang menunggu bus.", "We are waiting for a bus."),
    ("Pedagang menjual ikan di pasar.", "The trader sells fish at the market."),
    ("Tetangga saya memiliki mobil merah.", "My neighbor has a red car."),
    ("Dokter itu sudah menulis surat.", "That doctor wrote a letter."),
    ("Orang itu tersenyum.", "That person smiles."),
    ("Kakek saya suka kopi.", "My grandfather likes coffee."),
    ("Besok kami akan bertemu guru.", "Tomorrow we will meet the teacher."),
    ("Dia tidak membawa tas.", "He does not bring a bag."),
    ("Tim itu hebat sekali.", "That team is very great."),
    ("Keluarga saya tinggal di Makassar.", "My family lives in Makassar."),
    ("Rapat itu penting.", "That meeting is important."),
    ("Siti dan Budi pergi ke pasar.", "Siti and Budi go to the market."),
    ("Saya sering membeli buku baru.", "I often buy new books."),
    ("Pasien itu sedang tidur.", "That patient is sleeping."),
    ("Mereka mendengar lagu itu.", "They hear that song."),
    ("Anak itu tidak lapar.", "That child is not hungry."),
    ("Kami tiba di Jakarta kemarin.", "We arrived in Jakarta yesterday."),
    ("Hasil ujian itu baik.", "That exam result is good."),
    ("Pemerintah akan membuka sekolah.", "The government will open schools."),
    ("Saya akan membeli sepatu baru besok.", "I will buy new shoes tomorrow."),
    ("Mereka sedang makan roti.", "They are eating bread."),
]

def build_all(outdir, seed=2026, n_train=3000, n_test=200):
    os.makedirs(outdir, exist_ok=True)
    rnd = random.Random(seed)
    write_dictionary(os.path.join(outdir, "kamus_id_en.tsv"))
    test = gen_pairs(n_test, rnd)
    test_ids = {t[0] for t in test}
    train = gen_pairs(n_train, rnd, exclude=test_ids)
    with open(os.path.join(outdir, "korpus_paralel_latih.tsv"), "w", encoding="utf-8") as f:
        for idt, ent, _, _ in train:
            f.write("%s\t%s\n" % (idt, ent))
    with open(os.path.join(outdir, "uji_terjemahan_200.tsv"), "w", encoding="utf-8") as f:
        f.write("id\tindonesia\tacuan_inggris\ttag_acuan\ttemplat\n")
        for i, (idt, ent, tags, tg) in enumerate(test, 1):
            f.write("T%03d\t%s\t%s\t%s\t%s\n" % (i, idt, ent, " ".join(tags), tg))
    with open(os.path.join(outdir, "uji_natural_45.tsv"), "w", encoding="utf-8") as f:
        f.write("id\tindonesia\tacuan_inggris\n")
        for i, (a, b) in enumerate(NATURAL, 1):
            f.write("N%02d\t%s\t%s\n" % (i, a, b))
    with open(os.path.join(outdir, "uji_aplikasi_masukan.txt"), "w", encoding="utf-8") as f:
        for a, b, c, dd, e in SCENARIOS:          # satu kalimat per baris, untuk uji manual / batch
            if c.strip():
                f.write(c.strip() + "\n")
    rnd2 = random.Random(seed + 777)
    blind = gen_pairs(300, rnd2, exclude=test_ids | {t[0] for t in train})
    with open(os.path.join(outdir, "uji_buta_300.tsv"), "w", encoding="utf-8") as f:
        f.write("id\tindonesia\tacuan_inggris\ttag_acuan\ttemplat\n")
        for i, (idt, ent, tags, tg) in enumerate(blind, 1):
            f.write("B%03d\t%s\t%s\t%s\t%s\n" % (i, idt, ent, " ".join(tags), tg))
    with open(os.path.join(outdir, "uji_aplikasi_skenario.json"), "w", encoding="utf-8") as f:
        json.dump([{"id": a, "kategori": b, "masukan": c, "harapan": d, "cek": e}
                   for a, b, c, d, e in SCENARIOS], f, ensure_ascii=False, indent=2)
    members = ["Anggota 1", "Anggota 2", "Anggota 3", "Anggota 4", "Anggota 5",
               "Anggota 6", "Anggota 7", "Anggota 8", "Anggota 9", "Anggota 10"]
    with open(os.path.join(outdir, "pembagian_verifikasi.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["anggota", "id_uji", "indonesia", "acuan_inggris", "acuan_benar(ya/tidak)", "catatan_koreksi"])
        for k, m in enumerate(members):
            for j in range(20):
                idx = k * 20 + j
                w.writerow([m, "T%03d" % (idx + 1), test[idx][0], test[idx][1], "", ""])
    return len(train), len(test)


if __name__ == "__main__":
    import sys
    print(build_all(sys.argv[1] if len(sys.argv) > 1 else "data"))
