# Catatan Perbaikan Model Penerjemah Indonesia → Inggris

Tanggal: 27 Desember 2026.

Ada tiga putaran perbaikan:

- **Putaran 1** (bagian 1–8): aturan, kamus, tagger, dan parser. Versi sebelumnya ada di `arsip/versi_lama/`.
- **Putaran 2** (bagian A–G): fokus menaikkan BLEU. Hasil putaran 1 ada di `arsip/versi_2/`.
- **Putaran 3** (bagian P1–P6): lima prioritas perbaikan dari `KEMAMPUAN_MODEL.md`. Hasil putaran 2 ada di `arsip/versi_3/`. **Ini versi yang terpasang sekarang.**

> **Struktur folder dirapikan setelah putaran 3.** Nama berkas di dokumen ini memakai lokasi lama. Sekarang `mt_*.py` ada di `src/`, skrip data dan `setel_bobot.py` di `skrip/`, lembar penilaian di `penilaian/`, `hasil_batch.tsv` di `hasil/`, dan folder `versi_*` di `arsip/`. Pada saat yang sama ditambahkan arah Inggris → Indonesia; lihat `HANDOFF.md`.

# Putaran 3: prioritas perbaikan

## P1. Hasil

| Pengukuran (BLEU) | Putaran 2 | Putaran 3 | Rentang selisih 95% |
|---|---:|---:|---|
| **Berita ALT, 400 kalimat (sumbernya tidak pernah dilatih)** | 11,3 | **21,6** | +8,7 sampai +11,9 |
| Berita GlobalVoices, 305 kalimat | 11,5 | **17,4** | +4,3 sampai +8,0 |
| Wikipedia, 500 kalimat | 11,6 | **21,2** | +8,0 sampai +11,1 |
| Tatoeba uji baru, 1.000 kalimat | 42,3 | **45,1** | +1,3 sampai +4,1 |
| Tatoeba uji lama, 500 kalimat | 31,4 | **34,2** | +1,1 sampai +4,7 |
| Uji buta templat, 300 kalimat | 97,5 | 97,7 | 0,0 sampai +0,3 |
| Templat, 200 kalimat | 99,0 | 99,0 | tetap |
| Alami buatan tangan, 45 kalimat | **73,2** | 70,0 | −10,9 sampai +2,4 |
| Skenario aplikasi | 33/35 | 33/35 | tetap |
| Ukuran model | 71 MB | 119 MB | |

## P2. Status tiap prioritas

| Prioritas | Status | Hasil |
|---|---|---|
| 1. Kata isi hilang | **Sebagian** | *"Mereka tidak suka hujan"* sekarang benar, tetapi secara umum tidak ada penurunan yang terukur |
| 2. Kesesuaian subjek dan verba | **Membaik** | *"My brother works in a hospital."*, *"Why is he crying?"* |
| 3. Kosakata berita dan data di luar Tatoeba | **Berhasil** | BLEU berita ALT hampir dua kali lipat |
| 4. Verba dua objek | **Berhasil untuk pola umum** | *"The mother buys a younger brother a new bicycle."* |
| 5. Lembar penilaian manusia | **Selesai dibuat, belum diisi** | Dua lembar, masing-masing 50 kalimat |

## P3. Yang diganti

| Apa | Penjelasan |
|---|---|
| Data latih formal | 7.068 pasang berita GlobalVoices dan 52.501 pasang Wikipedia, disaring dari korpus OPUS, dengan bobot 0,5 |
| Model bahasa | Ditambah 113.889 kalimat Inggris berita dan Wikipedia |
| Penjaga kata isi | Dua fitur baru di *decoder*: hukuman untuk kata isi yang hilang dan kata isi yang muncul tanpa sumber |
| `VerbRepair` | Memperbaiki kesesuaian subjek-verba, bentuk sesudah *do/does/did/can*, dan *is/are* yang hilang sebelum adjektiva |
| `split_recipient` | Memisahkan penerima dari bendanya: *membelikan [adik] [sepeda baru]* |
| Pemilih jalur | Kalimat dengan kata tak dikenal tidak lagi lewat jalur parsing saja, dan kosakata kedua model disamakan |
| Bobot | Disetel ulang pada 1.600 kalimat dev: 1.000 Tatoeba, 300 berita, 300 Wikipedia |
| Stemmer | Pencarian kata memakai tabel hash. 1.577 kata selesai dalam 0,1 detik, sebelumnya 43,7 detik, dengan hasil yang sama |

## P4. Sumbangan di data dev

| Sistem | Tatoeba dev | Tatoeba dev2 | Berita dev | Wiki dev |
|---|---:|---:|---:|---:|
| Putaran 2 | 36,7 | 44,9 | 11,3 | 9,0 |
| Putaran 3 tanpa `VerbRepair` | 37,5 | 47,8 | 14,7 | 21,6 |
| **Putaran 3 lengkap** | **37,8** | **47,9** | **14,7** | **21,6** |

**Kenaikan BLEU terutama datang dari data baru dan penyetelan ulang.** `VerbRepair` jarang aktif, sehingga pengaruhnya ke BLEU kecil, tetapi memperbaiki kesalahan yang mencolok. Pada 1.581 kalimat Inggris acuan, ia mengubah 2 kalimat, dan keduanya memang salah di sumbernya.

### Dicoba tetapi tidak dipakai

- **Membuang pasangan frasa yang menghilangkan kata:** BLEU dev turun 0,5–1 poin dan kata yang hilang tidak berkurang.
- **Menghukum keluaran tanpa verba:** dev hampir tetap, Wikipedia turun 0,7.
- **Selalu mengutamakan parsing pada verba dua objek:** lebih buruk bila penerimanya kata ganti atau nama. Sekarang hanya untuk nomina orang.

## P5. Yang belum beres

- **Kata isi hilang belum terbukti berkurang.** Pada uji tekan 600 kalimat pendek, 8 kalimat (1,3%) ditandai di versi lama maupun baru, dan separuhnya sebenarnya terjemahan yang benar. Masalahnya memang jarang, tetapi masih ada: *"Saya melihat tanda di sana"* → *"I saw the there"*.
- **Kalimat alami 45 turun lagi** (73,2 → 70,0). Rentangnya mencakup nol, tetapi ada kesalahan baru yang nyata: *"Tim itu hebat sekali"* → *"That team great once"* dan *"Dokter itu tinggal di kota besar"* → *"The doctor that live in large cities"*. Untuk set ini, parsing saja (78,7) tetap lebih baik.
- **Ragam berita masih lemah.** BLEU 17–22 berarti maksud umumnya sering tertangkap, tetapi kalimatnya belum rapi.
- **Kosakata:** 106 dari 400 kalimat ALT masih mengandung kata tak dikenal, turun dari 274.

## P6. Penjagaan data

- Data uji berita dan Wikipedia diambil dari blok akhir korpus, sehingga satu artikel tidak terbagi ke latih dan uji. ALT hanya dipakai untuk uji.
- Penyaring pasangan berita dan Wikipedia membuang pasangan yang tampak tidak sepadan, juga di data ujinya. Skor kedua set itu bisa sedikit lebih tinggi daripada tanpa penyaringan. ALT tidak disaring dengan cara ini.
- Set uji dinilai dua kali. Sesudah penilaian pertama saya memperbaiki verba dua objek dan *is/are*, berdasarkan contoh buatan dan data dev. Skor semua set uji tidak berubah.
- Saat notebook dijalankan, pemeriksaannya menemukan 4 kemunculan kalimat umum yang sama dengan acuan uji (misalnya *"What is it about?"*) di data latih. Kalimat itu dibuang, model dilatih ulang, dan skornya tetap sama setelah dibulatkan.
- Prioritas 1 berasal dari kesalahan pada set alami 45, jadi set itu tidak lagi sepenuhnya "belum terlihat".

### Berkas putaran 3

| Berkas | Status |
|---|---|
| `siapkan_formal.py` | Baru: mengunduh, menyaring, dan membagi data formal |
| `data/asli/formal_latih.tsv.gz`, `data/asli/formal_en_lm.txt.gz` | Baru |
| `data/uji_alt_400.tsv`, `data/uji_berita_305.tsv`, `data/uji_wiki_500.tsv` | Baru: data uji |
| `data/dev_berita_300.tsv`, `data/dev_wiki_300.tsv` | Baru: data dev |
| `mt_frasa.py`, `mt_transfer.py`, `setel_bobot.py`, `data/bobot_frasa.json` | Diubah |
| Notebook, `model/model_penerjemah.pkl`, `hasil_batch.tsv` | Diperbarui; 50 sel kode dijalankan tanpa error |
| `penilaian_manusia_50.csv` | Dibuat ulang dengan model sekarang (kalimat templat, sesuai proposal) |
| `penilaian_manusia_nyata_50.csv` | Baru: 30 kalimat Tatoeba dan 20 kalimat berita |
| `versi_3/` | Baru: arsip hasil putaran 2 |

Sumber: GlobalVoices v2018q4 dan wikimedia v20230407 (CC BY-SA 4.0) melalui OPUS (Tiedemann, 2012), serta Asian Language Treebank dari NICT (CC BY 4.0).

---

# Putaran 2: fokus BLEU

Angka "Putaran 2" di bagian ini bukan versi yang terpasang sekarang.

## A. Hasil

| Pengukuran | Awal | Putaran 1 | Putaran 2 |
|---|---:|---:|---:|
| **Tatoeba, 1.000 kalimat uji baru: BLEU** | 8,6 | 21,1 | **42,3** |
| Tatoeba uji baru: chrF | 33,3 | 53,2 | **66,9** |
| Tatoeba uji baru: F1 kata | 0,358 | 0,534 | **0,672** |
| Tatoeba uji baru: sama persis dengan acuan | 1,9% | 8,1% | **24,1%** |
| **Tatoeba, 500 kalimat uji lama: BLEU** | 4,9 | 16,0 | **31,4** |
| BLEU templat, 200 kalimat | 99,0 | **99,8** | 99,0 |
| BLEU uji buta templat, 300 kalimat | **99,1** | 98,4 | 97,5 |
| BLEU kalimat alami buatan tangan, 45 kalimat | **81,2** | 78,6 | 73,2 |
| Skenario aplikasi | **35/35** | **35/35** | 33/35 |
| Uji antarmuka | 8/8 | 8/8 | 8/8 |
| Waktu proses paling lama | di bawah 0,5 detik | di bawah 0,5 detik | di bawah 0,5 detik |
| Ukuran model | 3,0 MB | 6,9 MB | 70,8 MB |

- **BLEU pada kalimat nyata naik sekitar dua kali lipat.** Rentang kenaikan 95% (bootstrap) terhadap putaran 1 adalah +19,2 sampai +23,0 pada uji baru dan +12,6 sampai +17,9 pada uji lama.
- **Skor pada data buatan sendiri turun.** Lihat bagian D sebelum memakai angka-angka ini di laporan.

## B. Yang diganti

| Apa | Penjelasan |
|---|---|
| Data latih Tatoeba | 9.155 → **22.524 pasang**, ditambah ekspor langsung dari tatoeba.org |
| Tabel frasa A | Belajar pasangan *frasa Indonesia → frasa Inggris* dari data latih (Koehn dkk., 2003) |
| Tabel frasa B | Belajar memperbaiki *keluaran sistem parsing → bahasa Inggris acuan* (*statistical post-editing*, Simard dkk., 2007) |
| Model bahasa | Trigram Kneser-Ney dari 500.000 kalimat Inggris Tatoeba. Bigram lama tetap dipakai di dalam sistem parsing |
| Penggabungan | *Minimum Bayes Risk*: dari hasil A, B, dan parsing, dipilih kalimat yang paling mirip dengan kandidat lain |
| Pemilih jalur | Kalimat berpola inti (mirip korpus templat) langsung memakai hasil parsing |
| Bobot | Disetel pada 1.000 kalimat dev, disimpan di `data/bobot_frasa.json` |
| Aplikasi | Menampilkan jalur yang dipakai dan hasil parsing saja sebagai pembanding |

Semuanya metode statistik, tanpa *deep learning*. Kode barunya ada di `mt_frasa.py`.

### Contoh dari data uji lama

| Masukan | Putaran 1 | Putaran 2 | Acuan |
|---|---|---|---|
| Tadi itu pesta yang menyenangkan. | Earlier that party was that fun. | It was a fun party. | It was a nice party. |
| Saya baik-baik saja, terima kasih. | I good just, thank you. | I'm fine, thank you. | I'm fine, thank you. |
| Apakah semuanya oke di sini? | Is an everything oke here? | Is everything OK here? | Is everything OK here? |
| Dia masih marah. | He is still angry. | He still angry. *(lebih buruk)* | He is still angry. |
| Tom menyeberangi jalan itu. | Tom crosses that way. | Tom across the street. *(masih salah)* | Tom crossed the street. |

## C. Sumbangan tiap bagian

Diukur pada 1.000 kalimat **dev**.

| Sistem | BLEU | chrF |
|---|---:|---:|
| Putaran 1 | 21,2 | 52,2 |
| Parsing saja, dilatih ulang dengan data baru | 22,1 | 53,2 |
| Tabel frasa A saja (tanpa parsing) | 40,4 | 64,3 |
| Tabel frasa B saja (parsing lalu dikoreksi) | 39,2 | 63,6 |
| **A + B + parsing digabung** | **41,4** | **65,2** |
| Gabungan + pemilih jalur (terpasang) | 40,6 | 64,6 |

**Kenaikan terbesar datang dari tabel frasa, bukan dari parsing.** Tabel frasa A tanpa parsing sudah mencapai 40,4, dan menggabungkannya dengan jalur parsing hanya menambah sekitar 1 poin. Karena judul proyek ini *probabilistic parsing*, hal ini perlu ditulis terbuka di laporan. Hasil parsing saja tetap dilaporkan terpisah di notebook bagian 9: BLEU 21,9 pada uji baru dan 16,4 pada uji lama.

Pemilih jalur mengorbankan 0,8 BLEU dev. Tanpa pemilih jalur, hanya 24 dari 35 skenario yang lulus.

Dicoba tetapi tidak dipakai: model bahasa dari hampir 2 juta kalimat Inggris. BLEU dev tabel frasa A tetap 44,2 (dihitung per token), sedangkan ukuran model bahasanya dua kali lipat.

## D. Yang turun

| Set | BLEU putaran 1 → 2 | Rentang selisih 95% | Sama persis |
|---|---|---|---|
| Uji buta templat, 300 kalimat | 98,4 → 97,5 | **−1,7 sampai −0,3** | 293 → 287 |
| Alami, 45 kalimat | 78,6 → 73,2 | −13,4 sampai +1,7 | 30 → 25 |
| Templat, 200 kalimat | 99,8 → 99,0 | −1,8 sampai 0,0 | 199 → 196 |

Penurunan pada uji buta memang nyata, walau kecil. Pada set alami, 12 dari 45 kalimat berubah:

- **Kesalahan baru.** *"Mereka tidak suka hujan"* menjadi *"They don't like it"*, sehingga kata "hujan" hilang. *"Hasil ujian itu baik"* menjadi *"The exam results that well"*.
- **Benar, tetapi beda kata dengan acuan.** *"That meeting"* → *"The meeting"*, *"movie"* → *"film"*, *"do not"* → *"don't"*.
- **Lebih baik.** *"sleeps in the table"* → *"slept on the table"*.

Dua skenario yang gagal: *"Dia membeli mobil baru."* → *"He bought a new car."* dan *"Anak itu bermain bola."* → *"The boy is playing soccer."* Keduanya terjemahan yang wajar, tetapi berbeda dari jawaban harapan. Jawaban harapan **tidak** saya ubah supaya lulus.

## E. Cara membaca angka BLEU 42

- **Berlaku untuk kalimat pendek bergaya Tatoeba.** Data latih dan data uji berasal dari sumber yang sama. Teks berita atau dokumen kemungkinan jauh lebih rendah.
- **Kemiripan dengan data latih berpengaruh.** Pada uji baru, kalimat yang paling tidak mirip dengan data latih (kemiripan kata di bawah 0,5; 314 kalimat) mendapat BLEU 31,6. Yang kemiripannya 0,5–0,75 mendapat 49,3. Pada kelompok tidak mirip, putaran 1 mendapat 15,3.
- **Uji lama dan uji baru berbeda tingkat kesulitan.** Semua versi mendapat skor lebih tinggi pada uji baru, jadi bandingkan hanya antarversi pada set yang sama.
- **Untuk laporan, sebutkan keduanya:** 42,3 (uji baru, 1.000 kalimat) dan 31,4 (uji lama, 500 kalimat).

Penjagaan data:

- Data uji baru dikunci sebelum pengembangan dan baru dinilai setelah sistem dibekukan.
- Tidak ada kalimat uji di data latih, dan tidak ada kalimat acuan dev/uji di data model bahasa. Notebook memeriksa data uji untuk keduanya.
- Penyetelan hanya memakai dev, templat 200, templat baru, dan skenario aplikasi.

## F. Keterbatasan yang tersisa

- Tabel frasa kadang menghilangkan kata atau memilih makna yang salah. Hasilnya terdengar lancar tetapi keliru, sehingga lebih sulit dikenali daripada kesalahan sistem parsing.
- 126 dari 1.000 kalimat uji baru masih mengandung kata tak dikenal.
- *He/she*, *a/the*, dan kala lampau yang tidak ditandai tetap sering tidak bisa ditentukan.

## G. Berkas putaran 2

| Berkas | Status |
|---|---|
| `mt_frasa.py` | Baru: tabel frasa, trigram, *decoder*, penggabungan |
| `setel_bobot.py`, `data/bobot_frasa.json` | Baru: penyetelan bobot dan hasilnya |
| `siapkan_tatoeba_lengkap.py` | Baru: mengunduh dan membagi data lengkap |
| `data/uji_tatoeba_baru_1000.tsv`, `data/dev2_tatoeba_500.tsv` | Baru |
| `data/asli/tatoeba_en_lm.txt.gz`, `data/asli/kapital_en.json` | Baru |
| `data/asli/tatoeba_latih.tsv` | Diganti dengan data lebih besar; data lama menjadi `tatoeba_latih_opus.tsv` |
| `app_penerjemah.py` | Diubah: menampilkan jalur dan hasil parsing |
| Notebook, `model/model_penerjemah.pkl`, `hasil_batch.tsv` | Diperbarui; notebook dijalankan penuh tanpa error |
| `versi_2/` | Baru: arsip hasil putaran 1 |

Sumber tambahan: ekspor tatoeba.org, lisensi CC BY 2.0 FR.

---

# Putaran 1: aturan, kamus, tagger, dan parser

Angka "sesudah" di bagian ini adalah hasil putaran 1, bukan versi yang terpasang sekarang.

## 1. Hasil

| Pengukuran | Sebelum | Sesudah | Perubahan |
|---|---:|---:|---:|
| **Tatoeba asli, 500 kalimat uji: BLEU** | 4,9 | **16,0** | **+11,1** |
| Tatoeba asli: chrF | 28,8 | **48,0** | +19,2 |
| Tatoeba asli: F1 kata | 0,299 | **0,473** | +0,174 |
| Tatoeba asli: kalimat dengan kata tak dikenal | 460 | **113** | −347 |
| Akurasi POS tagger (ICON test) | 92,05% | **93,29%** | +1,24 |
| F1 parser, label dari tagger | 76,3% | **78,8%** | +2,5 |
| F1 parser, label asli | 80,9% | **82,5%** | +1,6 |
| BLEU templat, 200 kalimat | 99,0 | **99,8** | +0,8 |
| BLEU uji buta templat, 300 kalimat | 99,1 | 98,4 | −0,7 |
| BLEU kalimat alami, 45 kalimat | 81,2 | 78,6 | −2,6 |
| Skenario aplikasi | 35/35 | 35/35 | tetap |
| Waktu proses paling lama | di bawah 0,2 detik | di bawah 0,2 detik | tetap |

- **Perbaikan terbesar ada pada kalimat nyata.** Sebelumnya model tampak hampir sempurna (BLEU 99), tetapi hanya pada kalimat templat. Pada Tatoeba, BLEU-nya hanya 4,9.
- **Dua set kecil sedikit turun.** Penurunannya dibahas di bagian 5.
- **BLEU 16 masih rendah.** Model membaik, tetapi belum menjadi penerjemah umum.

### Contoh

| Masukan | Sebelum | Sesudah |
|---|---|---|
| Saya suka kamu. | I am like you. | I like you. |
| Siapa nama kamu? | Siapa your nama is? | What is your name? |
| Apakah kamu sudah makan? | Apakah you ate? | Did you eat? |
| Kucing hitam itu tidur di atas meja. | That black cat sleeps in the table atas. | That black cat sleeps on the table. |
| Ibu memasak nasi goreng di dapur. | The mother cooks goreng rice in the kitchen. | The mother cooks fried rice in the kitchen. |
| Selamat pagi. | The morning Selamat is. | Good morning. |

## 2. Yang diganti

### Data

| Apa | Sebelum | Sesudah |
|---|---|---|
| Korpus paralel latih | 3.000 pasang dari templat | ditambah **9.155 pasang Tatoeba asli** |
| Kamus | 387 kata kunci | **1.958 kata kunci**, lewat `data/kamus_tambahan.tsv` |
| Data uji | templat dan 45 kalimat buatan | ditambah **500 kalimat uji** dan 500 kalimat dev dari Tatoeba |

Kata tambahan dipilih dari kata yang sering muncul di Tatoeba **bagian latih** ditambah kosakata umum. Artinya ditulis manual oleh Claude, jadi sebaiknya diperiksa anggota kelompok.

### POS tagger (`mt_core.py`, kelas baru `TrigramTagger`)

1. Transisi memakai dua label sebelumnya (trigram), bukan satu.
2. Huruf kapital ikut dihitung, untuk membedakan nama diri dari nomina.
3. Kata tak dikenal ditebak dari akhiran dan awalannya.

### Parser

1. Label diberi anotasi induk (`NP^S`, `NP^VP`), sehingga subjek dan objek punya peluang berbeda.
2. Batas isi sel CYK dinaikkan dari 60 menjadi 150. Waktu parsing rata-rata naik dari sekitar 14 ms menjadi 37 ms.

### Transfer dan pembangkitan (`mt_transfer.py`)

| Masalah | Perbaikan |
|---|---|
| Kalimat tanya tidak ditangani | Pola *apa, siapa, di mana, kapan, kenapa, bagaimana, berapa, -kah*, dengan bantuan *do/does/did* |
| Kalimat perintah dan ajakan | *jangan* → *do not*, *tolong* → *please*, *mari/ayo* → *let's* |
| Sapaan diterjemahkan kata per kata | Daftar ungkapan tetap, misalnya *selamat pagi* → *good morning* |
| "suka" dianggap adverbia | Label kata dikenal dibatasi oleh kelas kata di kamus |
| "beli", "dibeli", "belikan" tidak ditemukan | Indeks akar kata kerja menuju "membeli" |
| "melihatnya" → *see his* | Klitika sesudah verba atau preposisi menjadi objek (*him/her/it*) |
| "kulakukan", "bisakah", "cobalah" | Awalan *ku-* dan partikel *-kah/-lah* dipisah |
| "ada buku" | *there is / there are* |
| "untuk membeli" → *for buys* | *to buy* |
| "lebih besar", "paling besar" | *bigger*, *the biggest* |
| "rumah baru mereka" → *a new house them* | Pemilik yang terlepas dikembalikan ke frasa nominanya |
| "keluarga yang miskin" | *poor family* |
| "tiga puluh" → *three ten* | Bilangan majemuk, *thirty* |
| "seharusnya", "tidak harus", "harus diperbaiki" | *should*, *do not have to*, *must be repaired* |

## 3. Sumbangan tiap perbaikan

Diukur bertahap pada 500 kalimat **dev** Tatoeba. Setiap baris menambahkan satu perbaikan pada baris sebelumnya.

| Tahap | BLEU | chrF | F1 kata |
|---|---:|---:|---:|
| Model awal | 6,2 | 29,1 | 0,314 |
| + aturan transfer baru | 9,2 | 33,9 | 0,380 |
| + kamus tambahan | 19,4 | 49,2 | 0,517 |
| + Tatoeba untuk IBM Model 1 dan bigram | 20,3 | 50,0 | 0,525 |
| + tagger trigram | 20,5 | 50,1 | 0,527 |
| + parser beranotasi induk | **20,6** | **50,2** | **0,527** |

**Kosakata memberi kenaikan terbesar.** Tagger dan parser membaik pada ukurannya sendiri, tetapi pengaruhnya ke terjemahan kecil.

### Dicoba tetapi tidak dipakai

- **Bigram dengan interpolasi:** BLEU dev 19,32, hampir sama dengan Laplace (19,30), sedangkan skor templat 200 turun dari 99,4 ke 98,6. Laplace dipertahankan sesuai proposal.
- **Mengubah bobot IBM Model 1 dan bigram:** selisih BLEU dev paling besar sekitar 0,1, jadi bobot awal dipertahankan.

## 4. Confusion matrix POS tagger setelah perbaikan

ICON test, 1.000 kalimat. Baris adalah label acuan, kolom adalah label tebakan, dan `·` berarti nol.

| Acuan ↓ / Tebakan → | NNO | PUN | NNP | PPO | VBI | ADV | ADJ | VBT | NUM | CCN | ART | VBP | PRR | TAME | CSN | PRN | PRK | KUA | NEG | VBL | SYM | PAR | PRI | INT | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NNO** | **3963** | · | 236 | 24 | 22 | 15 | 42 | 1 | 4 | 2 | 1 | 1 | 1 | 1 | 3 | 2 | · | 3 | · | · | 3 | · | 6 | · | 4330 |
| **PUN** | · | **2786** | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | 2786 |
| **NNP** | 111 | · | **2580** | · | 1 | 1 | 12 | 1 | 28 | 3 | 1 | · | · | · | · | 1 | · | · | 1 | · | · | · | · | · | 2740 |
| **PPO** | 4 | · | 1 | **1349** | 3 | · | 3 | · | · | 1 | · | 1 | · | 1 | 31 | · | · | · | · | · | · | 1 | · | · | 1395 |
| **VBI** | 25 | · | 2 | 5 | **759** | 7 | 6 | 57 | · | · | · | 13 | · | 4 | 1 | 1 | · | 1 | · | · | · | · | · | 1 | 882 |
| **ADV** | 11 | · | 3 | 2 | 5 | **625** | 40 | · | · | 6 | · | 1 | · | 1 | 9 | 3 | · | 3 | · | · | · | · | 1 | · | 710 |
| **ADJ** | 57 | · | 10 | 11 | 14 | 25 | **503** | 2 | 9 | 1 | 2 | 1 | 1 | · | 2 | · | · | 11 | 1 | · | · | 2 | · | · | 652 |
| **VBT** | 10 | · | · | 1 | 36 | · | 1 | **587** | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | 635 |
| **NUM** | 1 | · | 4 | · | · | 1 | 5 | · | **520** | · | · | · | · | · | · | · | · | 13 | · | · | · | · | · | · | 544 |
| **CCN** | 1 | · | 2 | 7 | · | 8 | 1 | · | · | **487** | 5 | · | · | · | 15 | 6 | · | · | 3 | · | · | · | · | · | 535 |
| **ART** | · | · | 2 | · | · | · | 2 | · | · | 1 | **430** | · | · | · | · | 1 | 54 | · | · | · | · | · | · | · | 490 |
| **VBP** | 2 | · | · | 2 | · | 1 | 4 | · | · | · | · | **465** | · | · | · | · | · | · | · | · | · | · | · | 1 | 475 |
| **PRR** | 3 | · | · | · | · | · | · | · | · | · | · | · | **373** | · | · | · | · | · | · | · | · | · | · | · | 376 |
| **TAME** | 1 | · | · | · | · | 4 | 1 | 1 | · | · | · | · | · | **301** | · | · | · | · | · | · | · | · | · | · | 308 |
| **CSN** | 2 | · | · | 28 | · | 4 | · | · | · | 3 | · | · | · | · | **260** | 2 | · | · | · | · | · | · | · | · | 299 |
| **PRN** | · | · | · | · | · | · | · | · | · | · | 11 | · | · | · | · | **200** | · | · | · | · | · | · | · | · | 211 |
| **PRK** | · | · | · | · | · | · | · | · | · | · | 13 | · | · | · | · | · | **155** | · | · | · | · | · | · | · | 168 |
| **KUA** | · | · | · | · | · | 3 | 2 | · | · | · | · | · | · | · | · | · | · | **152** | · | · | · | · | · | · | 157 |
| **NEG** | · | · | · | · | · | · | · | · | · | 1 | · | · | · | 1 | · | · | · | · | **151** | · | · | · | · | · | 153 |
| **VBL** | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | **80** | · | · | · | · | 80 |
| **SYM** | · | 1 | 2 | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | **44** | · | · | · | 47 |
| **PAR** | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | **28** | · | · | 28 |
| **PRI** | 1 | · | · | 1 | · | 1 | · | · | · | · | · | · | · | · | · | 1 | · | · | · | · | · | · | **17** | · | 21 |
| **INT** | · | · | 2 | · | 1 | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | **5** | 8 |
| **Total tebakan** | 4192 | 2787 | 2844 | 1430 | 841 | 695 | 622 | 649 | 561 | 505 | 463 | 482 | 375 | 309 | 321 | 217 | 209 | 183 | 156 | 80 | 47 | 31 | 24 | 7 | 18030 |

**Akurasi = 16.820 / 18.030 = 93,29%.** Token salah turun dari 1.433 menjadi 1.210.

| Pasangan label yang tertukar | Sebelum | Sesudah |
|---|---:|---:|
| Nomina ↔ nama diri | 471 | 347 |
| Adjektiva ↔ nomina | 94 | 99 |
| Verba transitif ↔ intransitif | 88 | 93 |
| Artikel ↔ klitika | 87 | 67 |
| Preposisi ↔ konjungsi subordinatif | 66 | 59 |

Tertukarnya nomina dan nama diri berkurang paling banyak. Akurasi kata baru naik dari 80,4% ke 82,9%, dan kata yang sudah dikenal dari 92,7% ke 93,8%.

<details>
<summary>Precision, recall, dan F1 per label</summary>

| Label | Jumlah | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NNO | 4330 | 3963 | 229 | 367 | 0,945 | 0,915 | 0,930 |
| PUN | 2786 | 2786 | 1 | 0 | 1,000 | 1,000 | 1,000 |
| NNP | 2740 | 2580 | 264 | 160 | 0,907 | 0,942 | 0,924 |
| PPO | 1395 | 1349 | 81 | 46 | 0,943 | 0,967 | 0,955 |
| VBI | 882 | 759 | 82 | 123 | 0,902 | 0,861 | 0,881 |
| ADV | 710 | 625 | 70 | 85 | 0,899 | 0,880 | 0,890 |
| ADJ | 652 | 503 | 119 | 149 | 0,809 | 0,771 | 0,790 |
| VBT | 635 | 587 | 62 | 48 | 0,904 | 0,924 | 0,914 |
| NUM | 544 | 520 | 41 | 24 | 0,927 | 0,956 | 0,941 |
| CCN | 535 | 487 | 18 | 48 | 0,964 | 0,910 | 0,937 |
| ART | 490 | 430 | 33 | 60 | 0,929 | 0,878 | 0,902 |
| VBP | 475 | 465 | 17 | 10 | 0,965 | 0,979 | 0,972 |
| PRR | 376 | 373 | 2 | 3 | 0,995 | 0,992 | 0,993 |
| TAME | 308 | 301 | 8 | 7 | 0,974 | 0,977 | 0,976 |
| CSN | 299 | 260 | 61 | 39 | 0,810 | 0,870 | 0,839 |
| PRN | 211 | 200 | 17 | 11 | 0,922 | 0,948 | 0,935 |
| PRK | 168 | 155 | 54 | 13 | 0,742 | 0,923 | 0,822 |
| KUA | 157 | 152 | 31 | 5 | 0,831 | 0,968 | 0,894 |
| NEG | 153 | 151 | 5 | 2 | 0,968 | 0,987 | 0,977 |
| VBL | 80 | 80 | 0 | 0 | 1,000 | 1,000 | 1,000 |
| SYM | 47 | 44 | 3 | 3 | 0,936 | 0,936 | 0,936 |
| PAR | 28 | 28 | 3 | 0 | 0,903 | 1,000 | 0,949 |
| PRI | 21 | 17 | 7 | 4 | 0,708 | 0,810 | 0,756 |
| INT | 8 | 5 | 2 | 3 | 0,714 | 0,625 | 0,667 |

</details>

## 5. Yang turun

| Set | BLEU | Rentang selisih 95% (bootstrap) | Sama persis dengan acuan |
|---|---|---|---|
| Alami, 45 kalimat | 81,2 → 78,6 | −9,1 sampai +3,2 | 31 → 30 |
| Uji buta templat, 300 kalimat | 99,1 → 98,4 | −1,8 sampai +0,4 | 295 → 293 |
| Tatoeba, 500 kalimat | 4,9 → 16,0 | **+9,6 sampai +13,1** | 4 → 22 |

Rentang dua set pertama mencakup nol, jadi penurunannya belum tentu nyata. Pada set alami, 9 dari 45 terjemahan berubah, terutama pada pilihan artikel:

- Lebih baik: *"in village"* → *"in the village"*, *"The student diligent"* → *"The diligent student"*.
- Menjauh dari acuan: *"a newspaper"* → *"the newspaper"*, *"a bus"* → *"the bus"*.

Kemungkinan penyebabnya adalah bigram yang kini juga belajar dari Tatoeba. Model tidak disetel ulang untuk mengejar angka ini, karena set tersebut khusus untuk pengujian.

## 6. Cara menjaga hasil tetap jujur

- Aturan dan bobot hanya disetel dengan data **dev** (ICON dev dan Tatoeba dev), 200 kalimat templat, kalimat templat baru, dan skenario aplikasi.
- Kalimat Tatoeba yang sama, di sisi Indonesia maupun Inggris, selalu berada di bagian data yang sama. Notebook memeriksa ulang bahwa tidak ada kalimat uji di data latih.
- Skor model baru pada data uji Tatoeba baru dihitung setelah sistem dibekukan.
- BLEU dev (20,6) lebih tinggi daripada BLEU uji (16,0). Salah satu sebabnya, aturan dibuat sambil melihat kesalahan di dev. **Angka yang dipakai untuk putaran 1 sebaiknya 16,0.**

## 7. Keterbatasan yang tersisa

- **Kala lampau:** bahasa Indonesia sering tidak menandainya, jadi *"Dia pergi"* menjadi *"He goes"* walau acuannya *"She went"*.
- **He/she** dan **a/the** sering tidak bisa ditentukan dari satu kalimat.
- **Kalimat majemuk dan idiom** masih sering salah struktur.
- **Kosakata:** 113 dari 500 kalimat uji masih mengandung kata tak dikenal.
- **Acuan tunggal:** Tatoeba hanya memberi satu acuan per kalimat, sehingga terjemahan yang benar dengan kata lain tetap dinilai salah.

Langkah berikutnya yang paling menjanjikan adalah memperbesar kamus, misalnya dengan gkamus asli, karena kosakata terbukti paling berpengaruh.

## 8. Berkas yang berubah

| Berkas | Status |
|---|---|
| `mt_core.py` | Diubah: `TrigramTagger` |
| `mt_transfer.py` | Diubah: aturan baru, kamus, analisis bentuk kalimat |
| `Penerjemah_ID_EN_Probabilistic_Parsing.ipynb` | Diubah dan dijalankan ulang penuh tanpa error |
| `model/model_penerjemah.pkl` | Dilatih ulang |
| `hasil_batch.tsv` | Dibuat ulang |
| `siapkan_tatoeba.py` | Baru: mengunduh dan membagi Tatoeba |
| `data/kamus_tambahan.tsv` | Baru |
| `data/asli/tatoeba_latih.tsv`, `data/dev_tatoeba_500.tsv`, `data/uji_tatoeba_500.tsv` | Baru |
| `versi_lama/` | Baru: kode, notebook, dan model sebelum perbaikan |

Sumber data: Tatoeba melalui OPUS v2023-04-12, lisensi CC BY 2.0 FR. OPUS meminta sitasi J. Tiedemann (2012), *Parallel Data, Tools and Interfaces in OPUS*, LREC 2012.
