# Kemampuan Model Penerjemah Indonesia → Inggris

> **Catatan:** dokumen ini mengukur versi sebelum perbaikan (`versi_lama/`). Hasil versi terbaru ada di `PERBAIKAN_MODEL.md`.

Model yang diuji: `versi_lama/model/model_penerjemah.pkl`. Tanggal pengujian: 27 Desember 2026.

## 1. Ringkasan

Model menerjemahkan **satu kalimat Indonesia sederhana (maksimal 15 kata)** ke bahasa Inggris. Hasilnya sangat baik untuk kalimat yang polanya mirip data latih, cukup baik untuk kalimat alami sederhana, dan lemah untuk kalimat tanya, sapaan, serta kata di luar kamus.

| Komponen | Data uji | Hasil utama |
|---|---|---|
| POS tagger (HMM + Viterbi) | ICON test, 1.000 kalimat | Akurasi **92,05%**, F1 makro 0,897 |
| Parser (PCFG + CYK), label dari tagger | ICON test, 608 kalimat ≤ 15 kata | F1 **76,3%**, cakupan 99,7% |
| Terjemahan, kalimat templat | 200 dan 300 kalimat | BLEU **99,0** dan **99,1** |
| Terjemahan, kalimat alami | 45 kalimat | BLEU **81,2**, 31 dari 45 sama persis dengan acuan |
| Uji fungsi aplikasi | 35 skenario | 35 lulus |

Skor 99 berasal dari kalimat uji yang dibuat dengan templat dan kamus yang sama dengan data latih. **BLEU 81,2 lebih mewakili kemampuan sebenarnya**, tetapi hanya dihitung dari 45 kalimat dengan acuan buatan pembuat notebook.

## 2. Yang sudah bisa dilakukan

| Kemampuan | Masukan | Keluaran |
|---|---|---|
| Urutan nomina + adjektiva | Saya membeli buku merah. | I buy a red book. |
| Kepemilikan | Buku saya merah. | My book is red. |
| Kala lampau | Kemarin kami menonton film. | Yesterday we watched a movie. |
| Kala depan dan negasi | Mereka tidak akan datang besok. | They will not come tomorrow. |
| Sedang berlangsung | Dia sedang membaca koran di perpustakaan. | He is reading the newspaper in the library. |
| Kalimat pasif | Kemarin rumah itu dibangun oleh ayah saya. | Yesterday that house was built by my father. |

Aplikasi juga menampilkan label kelas kata dan pohon sintaksis, serta memberi peringatan untuk masukan kosong, kata tidak dikenal, dan kalimat lebih dari 15 kata.

## 3. Confusion matrix POS tagger

Confusion matrix dibuat untuk POS tagger karena komponen ini melakukan klasifikasi (24 label). Terjemahan menghasilkan kalimat, bukan kelas, sehingga dinilai dengan BLEU, chrF, dan kategori kesalahan (bagian 5).

Baris adalah label acuan, kolom adalah label tebakan. Angka tebal di diagonal adalah tebakan benar, dan `·` berarti nol.

| Acuan ↓ / Tebakan → |      NNO |      PUN |      NNP |      PPO |     VBI |     ADV |     ADJ |     VBT |     NUM |     CCN |     ART |     VBP |     PRR |    TAME |     CSN |     PRN |     PRK |     KUA |     NEG |    VBL |    SYM |    PAR |    PRI |   INT | Total |
| ------------------- | -------: | -------: | -------: | -------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | ------: | -----: | -----: | -----: | -----: | ----: | ----: |
| **NNO**             | **3952** |        3 |      251 |       24 |      25 |      16 |      33 |       1 |       3 |       5 |       2 |       4 |       · |       · |       2 |       · |       · |       1 |       · |      · |      3 |      · |      5 |     · |  4330 |
| **PUN**             |        · | **2786** |        · |        · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |      · |      · |      · |      · |     · |  2786 |
| **NNP**             |      220 |       12 | **2458** |        1 |       3 |       3 |      13 |       1 |      24 |       · |       1 |       · |       2 |       · |       · |       1 |       · |       · |       1 |      · |      · |      · |      · |     · |  2740 |
| **PPO**             |        8 |        · |        · | **1334** |       3 |       1 |       6 |       · |       · |       3 |       · |       1 |       · |       · |      37 |       · |       · |       · |       · |      · |      · |      1 |      · |     1 |  1395 |
| **VBI**             |       24 |        5 |        4 |        6 | **766** |       6 |       6 |      44 |       · |       · |       · |      16 |       · |       3 |       · |       1 |       · |       · |       · |      · |      · |      · |      · |     1 |   882 |
| **ADV**             |       15 |        · |        3 |        3 |       6 | **626** |      32 |       · |       1 |      13 |       · |       1 |       · |       2 |       5 |       1 |       · |       · |       · |      · |      1 |      · |      1 |     · |   710 |
| **ADJ**             |       61 |        · |       18 |       10 |      12 |      26 | **499** |       1 |      10 |       1 |       2 |       3 |       · |       · |       · |       · |       · |       8 |       · |      · |      · |      1 |      · |     · |   652 |
| **VBT**             |        7 |        · |        · |        4 |      44 |       1 |       1 | **577** |       · |       · |       · |       1 |       · |       · |       · |       · |       · |       · |       · |      · |      · |      · |      · |     · |   635 |
| **NUM**             |        3 |        · |       16 |        · |       · |       1 |       3 |       · | **512** |       · |       · |       · |       · |       · |       · |       · |       · |       9 |       · |      · |      · |      · |      · |     · |   544 |
| **CCN**             |        2 |        · |        · |       16 |       2 |       8 |       2 |       · |       · | **462** |      16 |       · |       · |       · |      17 |       7 |       · |       · |       3 |      · |      · |      · |      · |     · |   535 |
| **ART**             |        · |        · |        2 |        · |       · |       · |       2 |       · |       · |       4 | **415** |       · |       · |       · |       · |       1 |      66 |       · |       · |      · |      · |      · |      · |     · |   490 |
| **VBP**             |        · |        2 |        · |        4 |       1 |       · |       4 |       · |       · |       1 |       · | **462** |       · |       · |       · |       · |       · |       · |       · |      · |      · |      · |      · |     1 |   475 |
| **PRR**             |        3 |        · |        · |        · |       · |       · |       · |       · |       · |       · |       · |       · | **373** |       · |       · |       · |       · |       · |       · |      · |      · |      · |      · |     · |   376 |
| **TAME**            |        · |        · |        · |        1 |       2 |       3 |       1 |       1 |       · |       · |       · |       · |       · | **300** |       · |       · |       · |       · |       · |      · |      · |      · |      · |     · |   308 |
| **CSN**             |        3 |        · |        · |       29 |       · |       1 |       · |       · |       · |       5 |       · |       · |       · |       · | **260** |       1 |       · |       · |       · |      · |      · |      · |      · |     · |   299 |
| **PRN**             |        · |        · |        1 |        · |       · |       · |       · |       · |       · |       · |      13 |       · |       · |       · |       · | **197** |       · |       · |       · |      · |      · |      · |      · |     · |   211 |
| **PRK**             |        · |        · |        · |        · |       · |       · |       · |       · |       · |       · |      21 |       · |       · |       · |       · |       · | **147** |       · |       · |      · |      · |      · |      · |     · |   168 |
| **KUA**             |        · |        · |        · |        · |       · |       4 |       3 |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · | **150** |       · |      · |      · |      · |      · |     · |   157 |
| **NEG**             |        · |        · |        · |        · |       · |       · |       · |       · |       · |       3 |       · |       · |       · |       1 |       · |       · |       · |       · | **149** |      · |      · |      · |      · |     · |   153 |
| **VBL**             |        · |        · |        · |        · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · | **80** |      · |      · |      · |     · |    80 |
| **SYM**             |        · |        1 |        · |        · |       · |       · |       · |       · |       2 |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |      · | **44** |      · |      · |     · |    47 |
| **PAR**             |        · |        · |        · |        · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |      · |      · | **28** |      · |     · |    28 |
| **PRI**             |        3 |        · |        · |        1 |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       2 |       · |       · |       · |      · |      · |      · | **15** |     · |    21 |
| **INT**             |        · |        · |        1 |        1 |       1 |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |       · |      · |      · |      · |      · | **5** |     8 |
| **Total tebakan**   |     4301 |     2809 |     2754 |     1434 |     865 |     696 |     605 |     625 |     552 |     497 |     470 |     488 |     375 |     306 |     321 |     211 |     213 |     168 |     153 |     80 |     48 |     30 |     21 |     8 | 18030 |

**Akurasi = 16.597 / 18.030 = 92,05%** (1.433 token salah).

### Kesalahan yang paling sering

| Pasangan label | Rincian | Jumlah | Bagian dari semua kesalahan |
|---|---|---:|---:|
| Nomina ↔ nama diri | NNO→NNP 251, NNP→NNO 220 | 471 | 32,9% |
| Adjektiva ↔ nomina | ADJ→NNO 61, NNO→ADJ 33 | 94 | 6,6% |
| Verba transitif ↔ intransitif | VBT→VBI 44, VBI→VBT 44 | 88 | 6,1% |
| Artikel ↔ klitika | ART→PRK 66, PRK→ART 21 | 87 | 6,1% |
| Preposisi ↔ konjungsi subordinatif | PPO→CSN 37, CSN→PPO 29 | 66 | 4,6% |

- Sepertiga kesalahan adalah tertukarnya nomina dan nama diri.
- Adjektiva termasuk lemah (recall 0,765). Bila adjektiva dianggap nomina, urutan kata bahasa Inggrisnya bisa ikut salah.
- Akurasi untuk kata yang ada di data latih 92,7%, sedangkan untuk kata baru 80,4% (711 dari 884).
- Semua token berlabel benar pada 352 dari 1.000 kalimat.

### Precision, recall, dan F1 per label

TP = benar, FP = salah ditebak sebagai label ini, FN = label ini yang terlewat.

| Label | Jumlah | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NNO | 4330 | 3952 | 349 | 378 | 0,919 | 0,913 | 0,916 |
| PUN | 2786 | 2786 | 23 | 0 | 0,992 | 1,000 | 0,996 |
| NNP | 2740 | 2458 | 296 | 282 | 0,893 | 0,897 | 0,895 |
| PPO | 1395 | 1334 | 100 | 61 | 0,930 | 0,956 | 0,943 |
| VBI | 882 | 766 | 99 | 116 | 0,886 | 0,868 | 0,877 |
| ADV | 710 | 626 | 70 | 84 | 0,899 | 0,882 | 0,890 |
| ADJ | 652 | 499 | 106 | 153 | 0,825 | 0,765 | 0,794 |
| VBT | 635 | 577 | 48 | 58 | 0,923 | 0,909 | 0,916 |
| NUM | 544 | 512 | 40 | 32 | 0,928 | 0,941 | 0,934 |
| CCN | 535 | 462 | 35 | 73 | 0,930 | 0,864 | 0,895 |
| ART | 490 | 415 | 55 | 75 | 0,883 | 0,847 | 0,865 |
| VBP | 475 | 462 | 26 | 13 | 0,947 | 0,973 | 0,960 |
| PRR | 376 | 373 | 2 | 3 | 0,995 | 0,992 | 0,993 |
| TAME | 308 | 300 | 6 | 8 | 0,980 | 0,974 | 0,977 |
| CSN | 299 | 260 | 61 | 39 | 0,810 | 0,870 | 0,839 |
| PRN | 211 | 197 | 14 | 14 | 0,934 | 0,934 | 0,934 |
| PRK | 168 | 147 | 66 | 21 | 0,690 | 0,875 | 0,772 |
| KUA | 157 | 150 | 18 | 7 | 0,893 | 0,955 | 0,923 |
| NEG | 153 | 149 | 4 | 4 | 0,974 | 0,974 | 0,974 |
| VBL | 80 | 80 | 0 | 0 | 1,000 | 1,000 | 1,000 |
| SYM | 47 | 44 | 4 | 3 | 0,917 | 0,936 | 0,926 |
| PAR | 28 | 28 | 2 | 0 | 0,933 | 1,000 | 0,966 |
| PRI | 21 | 15 | 6 | 6 | 0,714 | 0,714 | 0,714 |
| INT | 8 | 5 | 3 | 3 | 0,625 | 0,625 | 0,625 |
| **Rata-rata makro** | | | | | **0,892** | **0,903** | **0,897** |
| **Rata-rata berbobot** | 18030 | 16597 | 1433 | 1433 | **0,921** | **0,921** | **0,920** |

Skor PRI dan INT kurang stabil karena contohnya sedikit (21 dan 8 token).

<details>
<summary>Arti label</summary>

NNO nomina, PUN tanda baca, NNP nama diri, PPO preposisi, VBI verba intransitif, ADV adverbia, ADJ adjektiva, VBT verba transitif, NUM numeralia, CCN konjungsi koordinatif, ART artikel/penunjuk, VBP verba pasif, PRR pronomina relatif, TAME penanda kala/aspek/modal, CSN konjungsi subordinatif, PRN pronomina, PRK klitika, KUA kuantor, NEG negasi, VBL verba kopula, SYM simbol, PAR partikel, PRI pronomina interogatif, INT interjeksi.

</details>

## 4. Kemampuan parser

Pengujian memakai 608 kalimat ICON berisi maksimal 15 kata. TP, FP, dan FN dihitung per konstituen.

| Kondisi | TP | FP | FN | Precision | Recall | F1 | Dapat pohon | Pohon sama persis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Label kelas kata asli | 4197 | 904 | 1078 | 0,823 | 0,796 | 0,809 | 607 (99,8%) | 202 (33,2%) |
| Label dari tagger (kondisi nyata) | 3992 | 1191 | 1283 | 0,770 | 0,757 | 0,763 | 606 (99,7%) | 161 (26,5%) |

Kesalahan tagger menurunkan F1 parser sebesar 4,6 poin. Parser hampir selalu menemukan pohon, tetapi hanya sekitar seperempatnya yang sama persis dengan acuan.

## 5. Kemampuan terjemahan

*Baseline* adalah terjemahan kata per kata tanpa parsing.

| Data uji | Metode | F1 kata | BLEU | chrF | Sama persis |
|---|---|---:|---:|---:|---:|
| Templat, 200 kalimat | Baseline | 0,620 | 10,1 | 57,1 | 4,0% |
| | **Model** | **0,997** | **99,0** | **99,5** | **98,0%** |
| Uji buta (templat), 300 kalimat | Baseline | 0,637 | 9,3 | 58,2 | 4,7% |
| | **Model** | **0,998** | **99,1** | **99,7** | **98,3%** |
| Alami, 45 kalimat | Baseline | 0,645 | 19,3 | 59,9 | 2,2% |
| | **Model** | **0,933** | **81,2** | **93,8** | **68,9%** |

### Kategori kesalahan

| Kategori | Templat 200 | Uji buta 300 | Alami 45 |
|---|---:|---:|---:|
| Benar (sama persis) | 196 | 295 | 31 |
| Salah label kelas kata | 3 | 2 | tidak dapat dinilai* |
| Salah pilihan kata | 1 | 3 | 14 |

\* Data alami tidak memiliki label kelas kata acuan, sehingga kesalahan label pun tercatat sebagai salah pilihan kata.

Dari 14 kalimat alami yang berbeda dari acuan, masalah utamanya menurut pembacaan manual adalah artikel (7), jamak (4), preposisi (2), dan urutan kata (1). Sebagian tetap bisa dipahami, misalnya *"I often buy a new book"* untuk acuan *"I often buy new books"*.

## 6. Keterbatasan

Contoh berikut dicoba di luar data uji untuk mencari kelemahan, jadi bukan ukuran tingkat keberhasilan.

| Masukan | Keluaran model | Penyebab |
|---|---|---|
| Saya suka kamu. | I am like you. | "suka" diberi label adverbia, bukan verba |
| Siapa nama kamu? | Siapa your nama is? | "siapa" dan "nama" tidak dikenal |
| Apakah kamu sudah makan? | Apakah you ate? | "apakah" tidak dikenal |
| Kucing hitam itu tidur di atas meja. | That black cat sleeps in the table atas. | "atas" tidak dikenal |
| Dia pergi ke pasar karena ingin membeli sayur. | He goes to the market because wants to buy a sayur. | "sayur" tidak dikenal, subjek anak kalimat tidak ditambahkan |
| Selamat pagi. | The morning Selamat is. | "selamat" tidak dikenal, sapaan diperlakukan sebagai kalimat biasa |

- **Kosakata kecil:** kamus hanya berisi 387 kata kunci dan 9 ungkapan multikata.
- **Bergantung konteks:** "suka" benar pada *"Kakek saya suka kopi"* → *"My grandfather likes coffee"*, tetapi salah pada *"Saya suka kamu"*.
- **Data terjemahan buatan:** korpus paralel latih (3.000 pasang) dibangkitkan dari templat.
- **Penilaian manusia belum ada:** kolom nilai di `penilaian_manusia_50.csv` masih kosong.

## 7. Kesimpulan

Model layak dipakai sebagai demonstrasi penerjemahan berbasis *probabilistic parsing* untuk kalimat pernyataan yang sederhana. Pada ketiga data uji, hasilnya jauh lebih baik daripada terjemahan kata per kata. Model belum layak menjadi penerjemah umum karena kosakatanya kecil dan kalimat tanya belum tertangani.

Prioritas perbaikan:

1. Tambah kosakata umum dan kata tanya ke kamus.
2. Tangani pola kalimat tanya dan sapaan.
3. Perbaiki label kata seperti "suka", serta adjektiva yang tertukar dengan nomina.
4. Perbaiki pemilihan artikel dan bentuk jamak.
5. Uji dengan lebih banyak kalimat alami dan lengkapi penilaian manusia.
