# Panduan Bab IV: Hasil dan Pembahasan

Untuk anggota kelompok yang menulis Bab IV laporan akhir. Isinya: siapa menulis apa, angka yang dipakai, dan hal yang wajib ditulis jujur. Model yang dilaporkan adalah **putaran 5**, per 27 Desember 2026.

## 1. Aturan bersama

1. **Pakai angka dari dokumen ini.** Kalau berbeda dengan catatan lain, tanyakan dulu ke penanggung jawab evaluasi (tugas no. 10).
2. **Angka utama terjemahan: BLEU 46,0** pada 200 pasang Tatoeba, arah Indonesia → Inggris.
3. Tulis angka dengan koma desimal, dan selalu sebut data uji serta jumlah kalimatnya.
4. Setiap tabel atau gambar diikuti penjelasan: apa artinya, mengapa begitu, dan contohnya.
5. Jangan menjalankan ulang notebook hanya untuk menyalin angka atau gambar. Hasil terakhirnya sudah tersimpan di `Penerjemah_ID_EN_Probabilistic_Parsing.ipynb`.
6. Tulis dengan kalimat sendiri. Setiap anggota harus bisa menjelaskan bagiannya saat presentasi.

## 2. Susunan subbab dan pembagiannya

Nomor tugas mengikuti **Tabel 3.4 proposal**. Nomor ini **tidak sama** dengan "Anggota 1–10" di lembar verifikasi, yang mengikuti urutan sampul.

| Subbab | Isi | No. tugas | Data | Bagian notebook |
|---|---|---:|---|---|
| 4.1 Hasil pengumpulan data | Sumber, jumlah, kamus, bigram | 2 | 3.1 | 2, 4.5, 9.6 |
| 4.2 Hasil pengolahan data | Pembersihan, tokenisasi, karakter dataset | 3 | 3.2 | 3, 3.1 |
| 4.3 POS tagger | HMM, Viterbi, akurasi, confusion matrix | 4 | 3.3 | 4.1, 7 |
| 4.4 PCFG | Ekstraksi aturan, CNF, peluang | 5 | 3.4 | 4.2, 4.3, 10.3 |
| 4.5 Parser CYK | PARSEVAL, contoh pohon, waktu | 6 | 3.5 | 6, 8 |
| 4.6 Transfer struktur dan morfologi | Aturan transfer dan contohnya | 7 | 3.6 | 5 |
| 4.7 Transfer kata dan IBM Model 1 | Peluang kata, kamus, tabel frasa | 8 | 3.7 | 4.4, 4.7 |
| 4.8 Aplikasi | Tangkapan layar, uji fungsi, waktu | 9 | 3.8 | 9.5, 11 |
| 4.9 Evaluasi terjemahan | Data uji, metrik, kesalahan, penilaian manusia | 10 | 3.9 | 9 |
| 4.10 Eksperimen tambahan | Tiga eksperimen proposal 3.8 | 10 | 3.10 | 10 |
| 4.11 Pembahasan dan keterbatasan | Menjawab rumusan masalah | 10, dibantu semua | 4 | 12 |

Penyatuan laporan dan Bab V dipegang tugas no. 1. Pembagian penulis 4.9–4.11 boleh diubah sesuai kesepakatan kelompok.

**Pola tiap subbab:** apa yang dibuat (1 paragraf, teorinya cukup dirujuk ke Bab II dan III) → tabel atau gambar hasil → pembahasan → contoh berhasil dan gagal → kesimpulan singkat.

## 3. Data per subbab

### 3.1 Pengumpulan data

| Data | Jumlah | Dipakai untuk |
|---|---:|---|
| ICON | 10.000 kalimat (8.000 latih, 1.000 validasi, 1.000 uji) | Tagger, PCFG, uji parser |
| Sampel Penn Treebank | 3.914 kalimat (3.131 / 391 / 392) | PCFG Inggris, bigram |
| Korpus templat | 3.000 pasang | IBM Model 1, bigram, tabel frasa |
| Tatoeba latih | 22.524 pasang | IBM Model 1, tabel frasa |
| Berita GlobalVoices latih | 7.068 pasang | Tabel frasa |
| Wikipedia latih | 52.501 pasang | Tabel frasa |
| gkamus-id-en | 30.450 baris → 20.025 kata dipakai setelah dibersihkan | Kamus |
| Kamus akhir | 21.746 kata kunci, termasuk 212 ungkapan multikata | Transfer kata |

Bigram Inggris: 14.010 kosakata dan 87.331 jenis bigram. Contoh bahwa bigram memilih urutan yang benar (log peluang, makin besar makin baik):

| Kalimat | log P |
|---|---:|
| i buy a red book . | −37,90 |
| i buy red a book . | −39,95 |

Menambahkan teks Penn Treebank ke bigram **tidak menaikkan** BLEU jalur parsing: 99,3 → 99,0 pada 200 kalimat templat, 98,2 → 97,8 pada 300 kalimat templat lain, dan tetap 78,7 pada 45 kalimat alami.

### 3.2 Pengolahan data

| Data latih | Pasang | Rata-rata kata ID | > 15 kata | Rasio EN/ID | Pasangan ganda | Ejaan tidak baku |
|---|---:|---:|---:|---:|---:|---:|
| Templat | 3.000 | 5,36 | 0% | 1,17 | 0% | 0% |
| Tatoeba | 22.524 | 4,92 | 0% | 1,23 | 0,97% | 0,77% |
| Berita | 7.068 | 12,61 | 32,57% | 1,14 | 0% | 2,22% |
| Wikipedia | 52.501 | 10,60 | 9,24% | 1,13 | 0,14% | 1,08% |

- Kosakata Indonesia data latih: 64.585 jenis dari 772.688 token. Sebanyak 55,3% jenis kata hanya muncul sekali, sedangkan 1.000 kata tersering sudah menutup 63,1% token.
- 12,05% kalimat Tatoeba punya lebih dari satu terjemahan. Ini salah satu alasan BLEU dengan satu acuan cenderung rendah.
- Tumpang tindih data uji dan data latih: **0 kalimat**.
- Pembakuan ejaan memakai 107 pasangan, misalnya *udah* → *sudah* dan *didepan* → *di depan*.
- Gambar: panjang kalimat, rasio panjang, dan sebaran Zipf ada di bagian 3.1 notebook.

### 3.3 POS tagger

Data uji: 1.000 kalimat ICON (18.030 token, 24 label).

| Ukuran | Precision | Recall | F1 |
|---|---:|---:|---:|
| Rata-rata makro | 0,900 | 0,917 | 0,907 |
| Rata-rata berbobot | 0,934 | 0,933 | 0,933 |

| Model | Akurasi |
|---|---:|
| HMM bigram (sesuai proposal) | 92,05% |
| **HMM trigram (dipakai)** | **93,29%** (16.820 dari 18.030) |

- Kata yang ada di data latih 93,8%, kata baru 82,9%. Semua token benar pada 383 dari 1.000 kalimat.
- Kesalahan terbanyak: nomina ↔ nama diri 347 (28,7% dari semua kesalahan), adjektiva ↔ nomina 99 (8,2%), verba transitif ↔ intransitif 93 (7,7%).
- Label terlemah: INT (F1 0,667), PRI (0,756), ADJ (0,790). INT dan PRI hanya punya 8 dan 21 contoh, jadi skornya kurang stabil.
- **Tabel per label dan confusion matrix lengkap:** `KEMAMPUAN_MODEL.md` bagian 4.

### 3.4 PCFG

| Tata bahasa | Aturan asli | Aturan CNF | Aturan unar |
|---|---:|---:|---:|
| Indonesia, PCFG biasa | 4.778 | 8.464 | 40 |
| **Indonesia, beranotasi induk (dipakai)** | 7.913 | 12.275 | 164 |
| Inggris (Penn Treebank) | 3.342 | 5.800 | 108 |

Jumlah peluang aturan untuk setiap simbol sudah diperiksa sama dengan 1 (selisih terbesar 1,9 × 10⁻¹⁴).

Perbandingan urutan kata kedua bahasa, yang menjadi dasar aturan transfer:

| Pola | Aturan Indonesia | P | Aturan Inggris | P |
|---|---|---:|---|---:|
| Nomina + adjektiva | NP → NNO ADJ | 0,0220 | NP → JJ NN | 0,0159 |
| Nomina + penunjuk | NP → NNO ART | 0,0349 | NP → DT NN | 0,0926 |
| Nomina + pemilik | NP → NNO PRN | 0,0018 | NP → PRP$ NN | 0,0075 |
| Nomina majemuk | NP → NNO NNO | 0,0718 | NP → NN NN | 0,0089 |

### 3.5 Parser CYK

Label dari tagger adalah kondisi nyata. Label asli menunjukkan kemampuan parser kalau tagger tidak pernah salah.

| Kalimat ICON | Label | Precision | Recall | F1 | Dapat pohon | Pohon sama persis |
|---|---|---:|---:|---:|---:|---:|
| **≤ 15 kata (608)** | **tagger** | 0,788 | 0,788 | **0,788** | 100% | 30,1% |
| ≤ 15 kata (608) | asli | 0,827 | 0,822 | 0,825 | 100% | 36,5% |
| > 15 kata (392) | tagger | 0,658 | 0,658 | 0,658 | 100% | 2,8% |
| > 15 kata (392) | asli | 0,701 | 0,692 | 0,696 | 100% | 3,8% |
| **Semua (1.000)** | **tagger** | 0,714 | 0,714 | **0,714** | 100% | 19,4% |
| Semua (1.000) | asli | 0,756 | 0,748 | 0,752 | 100% | 23,7% |

- Angka > 15 kata dan 1.000 kalimat berasal dari `skrip/evaluasi_parser.py`, bukan dari notebook. Skrip sudah dijalankan dua kali dengan skor yang sama.
- Pada kalimat panjang F1 turun 13 poin. Waktunya juga naik: rata-rata lebih dari 1 detik dan paling lama 23–28 detik, diukur dengan 6 proses bersamaan.
- "Dapat pohon 100%" tidak berarti pohonnya benar. Bandingkan dengan kolom terakhir.

Contoh hitungan untuk *Saya membeli buku merah.*, sebagai pengganti angka ilustratif di proposal 3.6:

| Aturan | Peluang |
|---|---:|
| (simbol awal) S | 0,8794 |
| S → NP^S VP^S PUN | 0,3851 |
| NP^S → PRN | 0,1336 |
| VP^S → VBT NP^VP | 0,0895 |
| NP^VP → NNO ADJ | 0,0246 |
| **Hasil kali** | **9,97 × 10⁻⁵** |

Mengalikan angka yang sudah dibulatkan bisa memberi selisih kecil. Gambar pohonnya ada di bagian 6 notebook.

### 3.6 Transfer struktur dan morfologi

| Aturan | Masukan | Keluaran |
|---|---|---|
| Nomina + adjektiva | Saya membeli buku merah. | I buy a red book. |
| Nomina + pemilik | Buku saya merah. | My book is red. |
| Nomina + klitika | Bukunya merah. | His book is red. |
| Nomina + penunjuk | Rumah itu besar. | That house is big. |
| *sedang* + verba | Budi sedang membaca buku. | Budi is reading a book. |
| *akan* + verba | Dia akan pergi. | He will go. |
| Lampau | Kemarin kami membeli sepatu. | Yesterday we bought a shoe. |
| Negasi | Saya tidak minum kopi. | I do not drink coffee. |
| Kopula | Dia adalah seorang guru. | He is a teacher. |
| Pasif | Rumah itu dibangun oleh ayah saya. | That house is built by my father. |
| Nomina majemuk | Saya membaca buku sejarah. | I read the history book. |
| Kata ulang | Anak-anak itu belajar. | Those children study. |
| Koordinasi | Saya membeli apel dan jeruk. | I buy an apple and an orange. |
| Modal | Saya harus belajar. | I must study. |
| Preposisi | Mereka makan di kantor. | They eat at the office. |

**Yang perlu dibahas:** *Bukunya* dan *Dia* tidak menunjukkan jenis kelamin, jadi *his/her* dan *he/she* harus ditebak. Kala yang tidak ditandai dan artikel *a/the* juga ditebak.

### 3.7 Transfer kata dan IBM Model 1

Peluang terjemahan hasil pelatihan EM:

| Kata | Terjemahan 1 | Terjemahan 2 |
|---|---|---|
| buku | book (0,81) | books (0,16) |
| membeli | buy (0,84) | a (0,16) |
| merah | red (0,94) | is (0,06) |
| rumah | house (0,59) | home (0,31) |
| kemarin | yesterday (0,82) | be (0,13) |

- Terjemahan seperti *a* untuk *membeli* adalah kelemahan IBM Model 1: model ini menjajarkan kata dari kemunculan bersama, tanpa melihat posisi.
- Tabel frasa: 254.813 frasa Indonesia → Inggris, ditambah 196.562 frasa perbaikan atas keluaran parsing. Model bahasa: 548.912 trigram.
- Kalimat berpola inti memakai hasil parsing langsung. Kalimat lain digabung dengan tabel frasa. Pada 1.000 kalimat Tatoeba, 21 kalimat lewat jalur parsing dan 979 lewat jalur gabungan.
- Tabel frasa **tidak ada di proposal**, jadi tulis sebagai pengembangan (lihat bagian 4).
- Gambar konvergensi EM ada di bagian 4.4 notebook.

### 3.8 Aplikasi

| Pengujian | Hasil |
|---|---|
| Skenario masukan (*black box*) | 34 dari 35 lulus |
| Pemeriksaan antarmuka | 11 dari 11 lulus |
| Waktu rata-rata, 200 kalimat uji | 42 ms |
| Waktu terlama, semua data uji terjemahan | 0,70 detik (target proposal: 2 detik) |

- Skenario yang gagal: *Dia membeli mobil baru.* menghasilkan *He bought a new car.*, sedangkan jawaban harapannya *He buys a new car.* Terjemahannya wajar, tetapi tetap dihitung gagal.
- Yang perlu ditampilkan: tangkapan layar kelima bagian antarmuka di proposal 3.7 (masukan, hasil, tabel label, pohon dan peluang, peringatan).
- Menjalankan aplikasi: `streamlit run app_penerjemah.py`.
- Arah Inggris → Indonesia cukup ditulis sebagai **fitur tambahan**. BLEU-nya 10,7 pada 500 kalimat Tatoeba uji lama. Jangan dibandingkan langsung dengan arah utama, karena bahasa keluarannya berbeda.

### 3.9 Evaluasi terjemahan

**Data uji.** 200 pasang diambil acak (seed 2026) dari 823 kalimat Tatoeba yang memenuhi syarat: paling banyak 15 kata, satu kalimat berakhir titik, tanpa ejaan tidak baku, dan tidak ganda.

**Verifikasi acuan.** 197 dari 200 (98,5%) dinilai benar. Tiga yang salah:

| ID | Masalah | Koreksi |
|---|---|---|
| P014 | *pernah bekerja* sudah selesai, acuannya *I've been working* | I worked here for three months. |
| P043 | Kalimat Indonesianya salah: *menetapkan janjimu* | Kamu harus menepati janjimu. |
| P105 | *Hari itu* diterjemahkan *This day* | That day started like any other. |

Angka utama memakai data asli. Kalau ketiganya dikoreksi, BLEU model akhir menjadi **46,6**. Tulis ini sebagai keterangan, bukan pengganti 46,0.

**Hasil utama, 200 pasang Tatoeba:**

| Metode | Precision | Recall | F1 kata | BLEU | chrF | Sama persis |
|---|---:|---:|---:|---:|---:|---:|
| Kata per kata (*baseline*) | 0,406 | 0,381 | 0,393 | 3,8 | 40,2 | 0% |
| *Probabilistic parsing* saja | 0,514 | 0,560 | 0,536 | 21,7 | 55,2 | 7,5% |
| **Gabungan (model akhir)** | 0,707 | 0,689 | **0,698** | **46,0** | **69,5** | 27,0% |

Proposal hanya meminta dua baris pertama. Baris ketiga adalah pengembangan. Grafiknya ada di bagian 9.1 notebook.

**Data uji lain (BLEU):**

| Data uji | Kalimat | Baseline | Parsing saja | Model akhir |
|---|---:|---:|---:|---:|
| Tatoeba uji baru* | 1.000 | 6,5 | 22,9 | 45,4 |
| Tatoeba uji lama | 500 | 6,0 | 16,5 | 34,6 |
| Berita ALT (sumbernya tidak pernah dilatih) | 400 | 6,0 | 10,4 | 21,6 |
| Berita GlobalVoices | 305 | 5,8 | 10,4 | 18,2 |
| Wikipedia | 500 | 8,7 | 10,7 | 19,6 |
| Kalimat alami buatan tangan | 45 | 19,3 | **78,7** | 72,3 |
| Templat | 200 | 10,1 | 99,0 | 99,0 |

\* 200 kalimat uji utama adalah bagian dari set ini, jadi keduanya bukan dua bukti terpisah.

**Kategori kesalahan, 200 kalimat uji utama:**

| Kategori | Jumlah |
|---|---:|
| Sama persis dengan acuan | 54 |
| Beda pilihan kata | 142 |
| Kata tidak dikenal | 4 |
| Salah struktur | 0 |
| Salah label | tidak dapat dihitung |

- **"Beda pilihan kata" belum tentu salah.** Kategori ini menampung semua hasil yang tidak masuk kategori lain.
- **"Salah struktur" 0 tidak berarti strukturnya selalu benar.** Program hanya menghitungnya bila semua katanya sama dan urutannya berbeda.
- "Salah label" butuh label kelas kata acuan, yang tidak ada di Tatoeba.

Contoh untuk pembahasan (pengelompokannya dari pembacaan Claude, silakan diperiksa):

| ID | Indonesia | Acuan | Model akhir | Catatan |
|---|---|---|---|---|
| P025 | Aku percaya pada takdir. | I believe in fate. | I believe in destiny. | Benar, beda kata |
| P016 | Tidak ada satupun yang memintaku untuk tinggal. | Nobody asked me to stay. | No one asked me to stay. | Benar, beda kata |
| P116 | Dia terlihat bahagia. | She looks happy. | He looks happy. | *Dia* tidak menunjukkan jenis kelamin |
| P089 | Aku pahlawan. | I'm a hero. | I hero. | Kata kerja *am* dan artikel hilang |
| P090 | Mari kita berdoa untuk jiwa bersalah Tom. | Let's pray for Tom's guilty soul. | Let's pray for the soul Tom guilty. | Struktur salah |
| P059 | Sekarang sudah pukul setengah sebelas. | It's now half past ten. | It's half past eleven. | Lancar, tetapi maknanya salah |
| P196 | Aku harus memperingatkan ibuku. | I need to warn my mom. | I must remember my mother. | Lancar, tetapi maknanya salah |
| P107 | Selamat Idulfitri. | Eid Mubarak. | Happy Idulfitri. | Kata tidak diterjemahkan |

**Penilaian manusia: SELESAI.** 50 kalimat dari data uji utama, tiga penilai, skala 1–5, di `penilaian/penilaian_manusia_50.csv`. Angka berikut dihitung setelah pengecekan ulang 28 Desember 2026:

| Ukuran | Penilai 1 | Penilai 2 | Penilai 3 | Rata-rata |
|---|---:|---:|---:|---:|
| *Adequacy* (makna tersampaikan) | 4,30 | 4,58 | 4,60 | **4,49** |
| *Fluency* (kewajaran bahasa Inggris) | 4,46 | 4,40 | 4,32 | **4,39** |

Kesepakatan antarpenilai (kappa berbobot kuadrat; 1 berarti sepakat penuh):

| Pasangan penilai | *Adequacy* awal | *Adequacy* akhir | *Fluency* awal | *Fluency* akhir |
|---|---:|---:|---:|---:|
| 1 dan 2 | −0,03 | **0,52** | 0,34 | **0,67** |
| 1 dan 3 | 0,12 | **0,65** | 0,46 | **0,80** |
| 2 dan 3 | 0,66 | **0,66** | 0,66 | **0,68** |

**Tulis revisinya di laporan.** Penilai 1 diminta membaca ulang 11 kalimat yang nilainya janggal, lalu mengubah 9 di antaranya. Tiga nilai di luar daftar itu juga berubah (P166 dan P169 dari Penilai 1, P192 dari Penilai 3). Kalimat yang dicek ulang dipilih karena nilainya berbeda jauh dari penilai lain, jadi kesepakatan akhir tidak sepenuhnya independen. Rata-rata sebelum revisi: *adequacy* 4,41 dan *fluency* 4,39.

**Penilaian tambahan (bukan pengganti tabel di atas).** Lembar `penilaian_manusia_nyata_50.csv` sudah terisi. Kalimatnya dari data uji lain, jadi jangan disalin ke tabel di atas. Angka ini masih sementara karena beberapa nilainya perlu dicek ulang penilainya:

| Ukuran | Penilai 1 | Penilai 2 | Penilai 3 | Rata-rata | Percakapan (30) | Berita (20) |
|---|---:|---:|---:|---:|---:|---:|
| *Adequacy* | 4,76 | 4,36 | 4,16 | **4,43** | 4,51 | 4,30 |
| *Fluency* | 4,80 | 4,42 | 3,72 | **4,31** | 4,48 | 4,07 |

Kesepakatan antarpenilai rendah (kappa berbobot kuadrat paling tinggi 0,24), jadi kalau angka ini dipakai, tulis juga keterbatasan itu.

P043 ikut masuk 50 kalimat lembar wajib. Nilai *adequacy*-nya mengikuti kalimat Indonesia yang tertulis di lembar.

### 3.10 Eksperimen tambahan

**(1) Label hasil tagger lawan label asli, 608 kalimat ≤ 15 kata.** F1 parser 78,8% lawan 82,5%. Kesalahan tagger menurunkan F1 sebesar 3,7 poin. Sisa kesalahan lainnya berasal dari parser dan PCFG sendiri.

**(2) Jumlah data latih.** Akurasi tagger diukur pada 1.000 kalimat, F1 parser pada 608 kalimat ≤ 15 kata.

| Data latih | Kalimat | Aturan PCFG | Akurasi tagger | F1 parser | Dapat pohon |
|---:|---:|---:|---:|---:|---:|
| 25% | 2.000 | 3.536 | 91,0% | 73,4% | 98,5% |
| 50% | 4.000 | 5.496 | 92,4% | 76,0% | 99,5% |
| 75% | 6.000 | 6.707 | 93,1% | 78,5% | 99,7% |
| 100% | 8.000 | 7.913 | 93,3% | 78,8% | 100% |

Kenaikan dari 75% ke 100% kecil (0,3 poin F1), jadi menambah data sejenis kemungkinan tidak banyak membantu. Grafiknya ada di bagian 10.2 notebook.

**(3) PCFG biasa lawan beranotasi induk, 608 kalimat ≤ 15 kata, label tagger.**

| Model | Precision | Recall | F1 | Pohon sama persis | Rata-rata waktu |
|---|---:|---:|---:|---:|---:|
| PCFG biasa | 0,773 | 0,755 | 0,764 | 27,8% | 13 ms |
| **Beranotasi induk** | 0,788 | 0,788 | **0,788** | 30,1% | 41 ms |

F1 naik 2,4 poin, tetapi waktunya sekitar tiga kali lebih lama.

## 4. Yang wajib ditulis jujur

1. **Kenaikan BLEU terbesar datang dari tabel frasa, bukan parsing.** Parsing menaikkan BLEU dari 3,8 menjadi 21,7, lalu tabel frasa menaikkannya menjadi 46,0. Ini penting karena judul proyeknya *probabilistic parsing*.
2. Pada 45 kalimat alami, parsing saja justru lebih baik daripada model akhir (78,7 lawan 72,3).
3. **Jangan menonjolkan BLEU 97–99.** Angka itu berasal dari kalimat templat yang mirip data latih.
4. BLEU dihitung dengan satu acuan per kalimat, sehingga terjemahan yang benar dengan kata lain tetap mendapat skor rendah.
5. BLEU di sini dihitung dengan program sendiri (penghalusan add-1), jadi jangan dibandingkan langsung dengan BLEU di makalah lain.
6. Arti di `data/kamus_tambahan.tsv` ditulis oleh Claude dan belum diperiksa orang.
7. Kalimat perintah dan majemuk belum tersaring dari data uji, padahal proposal membatasinya.

**Perbedaan dengan proposal:**

| Proposal | Yang dikerjakan |
|---|---|
| HMM bigram | HMM trigram; bigram tetap diuji sebagai pembanding |
| Parsing dan bigram saja | Ditambah tabel frasa dan trigram Kneser-Ney |
| Tatoeba versi SEACrowd | Ekspor langsung dari Tatoeba |
| Korpus IDENTIC | Tidak dipakai; diganti Tatoeba, GlobalVoices, dan Wikipedia |
| scikit-learn | Tidak dipakai |
| Satu arah, Indonesia → Inggris | Ditambah arah Inggris → Indonesia |
| – | Ditambah pembakuan ejaan tidak baku |

**Jawaban rumusan masalah untuk subbab 4.11:**

| Rumusan masalah (proposal 1.2) | Bukti yang dipakai |
|---|---|
| 1. Merancang penerjemah dengan PCFG dan CYK | 3.4 sampai 3.7 |
| 2. Membangun aplikasinya | 3.8 |
| 3. Kinerja tagger, parser, dan terjemahan | F1 tagger 0,933 (berbobot); F1 parser 0,788 (≤ 15 kata) dan 0,714 (semua); F1 kata 0,698 dan BLEU 46,0 |
| 4. Lebih baik daripada kata per kata? | Ya. Dengan parsing saja, BLEU 3,8 → 21,7 dan F1 kata 0,393 → 0,536 |

Untuk nomor 4, pakai angka **parsing saja**, karena itu yang ditanyakan. Angka 46,0 sudah termasuk tabel frasa.

## 5. Periksa sebelum dikumpulkan

- [ ] Semua angka sama dengan dokumen ini dan menyebut data ujinya.
- [ ] Setiap tabel dan gambar bernomor, berjudul, dan dirujuk di teks.
- [ ] Penilaian manusia ditulis lengkap dengan kappa dan keterangan revisinya.
- [ ] Bagian 4 sudah masuk ke subbab pembahasan.
- [ ] Setiap rumusan masalah di Bab I terjawab.
- [ ] Sumber data dan lisensinya dicantumkan (`HANDOFF.md` bagian 9).
