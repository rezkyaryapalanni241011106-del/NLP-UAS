# Kemampuan Model Penerjemah Indonesia → Inggris

Model yang diuji: `model/model_penerjemah.pkl` (versi putaran 3, yang terpasang sekarang). Tanggal pengujian: 27 Desember 2026.

Dokumen untuk versi sebelumnya ada di `arsip/versi_lama/KEMAMPUAN_MODEL.md` (model awal) dan `arsip/versi_3/KEMAMPUAN_MODEL.md` (putaran 2). Riwayat perubahannya ada di `PERBAIKAN_MODEL.md`.

## 1. Ringkasan

Model menerjemahkan **satu kalimat Indonesia pendek (maksimal 15 kata)** ke bahasa Inggris. Hasilnya sering tepat untuk kalimat percakapan sehari-hari, termasuk pertanyaan, perintah, dan sapaan. Untuk kalimat berita dan ensiklopedia, maksudnya sering tertangkap tetapi susunannya masih berantakan. Bahasa gaul dan idiom belum bisa diandalkan.

| Komponen                                              | Data uji                         | Hasil utama                                |
| ----------------------------------------------------- | -------------------------------- | ------------------------------------------ |
| **Terjemahan, percakapan**                            | Tatoeba, 1.000 kalimat uji baru  | BLEU **45,1**, chrF 68,4                   |
| **Terjemahan, percakapan**                            | Tatoeba, 500 kalimat uji lama    | BLEU **34,2**, chrF 61,3                   |
| **Terjemahan, berita dari sumber yang tidak dilatih** | ALT, 400 kalimat                 | BLEU **21,6**, chrF 55,4                   |
| Terjemahan, berita                                    | GlobalVoices, 305 kalimat        | BLEU 17,4, chrF 50,3                       |
| Terjemahan, ensiklopedia                              | Wikipedia, 500 kalimat           | BLEU 21,2, chrF 55,7                       |
| Terjemahan, kalimat alami buatan tangan               | 45 kalimat                       | BLEU 70,0, 22 dari 45 sama persis          |
| Terjemahan, kalimat templat                           | 200 dan 300 kalimat              | BLEU 99,0 dan 97,7                         |
| POS tagger (HMM trigram + Viterbi)                    | ICON test, 1.000 kalimat         | Akurasi **93,29%**, F1 makro 0,907         |
| Parser (PCFG + CYK), label dari tagger                | ICON test, 608 kalimat ≤ 15 kata | F1 **78,8%**, semua kalimat mendapat pohon |
| Uji fungsi aplikasi                                   | 35 skenario                      | 33 lulus                                   |
| Uji antarmuka                                         | 11 pemeriksaan                    | 11 lulus                                   |

**Angka yang mewakili kemampuan model adalah baris Tatoeba dan ALT.** Skor 97–99 berasal dari kalimat uji yang dibuat dengan templat dan kamus yang sama dengan data latih.

## 2. Cara kerja singkat

1. Kalimat diberi label kelas kata oleh tagger, lalu diurai menjadi pohon sintaksis oleh parser.
2. Aturan transfer, kamus, IBM Model 1, dan bigram membentuk terjemahan dari pohon itu (**jalur parsing**).
3. Jika kalimat berpola inti (mirip korpus templat) dan semua katanya dikenal, hasil jalur parsing langsung dipakai.
4. Jika tidak, hasil parsing digabung dengan dua tabel frasa dan model bahasa trigram, lalu dipilih kandidat terbaik (**jalur gabungan**).
5. Bentuk kata kerja pada hasil jalur gabungan diperiksa dan diperbaiki.

| Data uji | Jalur parsing | Jalur gabungan |
|---|---:|---:|
| Tatoeba uji baru, 1.000 | 17 | 983 |
| Tatoeba uji lama, 500 | 6 | 494 |
| Berita ALT, 400 | 0 | 400 |
| Berita GlobalVoices, 305 | 1 | 304 |
| Wikipedia, 500 | 0 | 500 |
| Alami, 45 | 24 | 21 |
| Uji buta templat, 300 | 298 | 2 |
| Templat, 200 | 200 | 0 |

Kosakatanya: 1.958 kata kunci kamus (200 di antaranya ungkapan multikata), serta sekitar 240.000 frasa Indonesia. Frasa itu dipelajari dari 22.524 pasang Tatoeba, 7.068 pasang berita, 52.501 pasang Wikipedia, dan 3.000 pasang templat.

## 3. Yang sudah bisa dilakukan

| Kemampuan | Masukan | Keluaran |
|---|---|---|
| Urutan nomina + adjektiva | Saya membeli buku merah. | I buy a red book. |
| Kepemilikan | Buku saya merah. | My book is red. |
| Kala lampau | Kemarin kami menonton film. | Yesterday we watched a movie. |
| Kala depan dan negasi | Mereka tidak akan datang besok. | They will not come tomorrow. |
| Sedang berlangsung | Dia sedang membaca koran di perpustakaan. | He is reading a newspaper in the library. |
| Kalimat pasif | Kemarin rumah itu dibangun oleh ayah saya. | Yesterday that house was built by my father. |
| Pertanyaan | Di mana kamu tinggal? | Where do you live? |
| Perintah | Tolong buka jendelanya. | Please open the window. |
| Larangan | Jangan lupa membawa payung. | Don't forget to bring an umbrella. |
| Ajakan | Ayo kita makan malam bersama. | Let's have dinner together. |
| Sapaan | Selamat pagi. | Good morning. |
| Perbandingan | Rumah ini lebih besar daripada rumah saya. | This house is bigger than my house. |
| Keberadaan | Ada tiga kucing di dapur. | There are three cats in the kitchen. |
| Klausa relatif | Buku yang saya beli kemarin hilang. | The book I bought yesterday disappeared. |
| Verba dua objek | Ibu membelikan adik sepeda baru. | The mother buys a younger brother a new bicycle. |
| Kesesuaian subjek dan verba | Kakak saya bekerja di rumah sakit. | My brother works in a hospital. |
| Pertanyaan alasan | Mengapa dia menangis? | Why is he crying? |

Aplikasi juga menampilkan label kelas kata, pohon sintaksis, dan jalur yang dipakai. Ada peringatan untuk masukan kosong, kata tidak dikenal, dan kalimat lebih dari 15 kata.

Kalimat paling lama membutuhkan 0,84 detik saat delapan pengujian berjalan bersamaan. Target proposal adalah 2 detik.

## 4. Confusion matrix POS tagger

Confusion matrix dibuat untuk POS tagger karena komponen ini melakukan klasifikasi (24 label). Terjemahan menghasilkan kalimat, bukan kelas, sehingga dinilai dengan BLEU, chrF, dan kategori kesalahan (bagian 6).

Baris adalah label acuan, kolom adalah label tebakan. Angka tebal di diagonal adalah tebakan benar, dan `·` berarti nol.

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

**Akurasi = 16.820 / 18.030 = 93,29%** (1.210 token salah).

### Kesalahan yang paling sering

| Pasangan label | Rincian | Jumlah | Bagian dari semua kesalahan |
|---|---|---:|---:|
| Nomina ↔ nama diri | NNO→NNP 236, NNP→NNO 111 | 347 | 28,7% |
| Adjektiva ↔ nomina | ADJ→NNO 57, NNO→ADJ 42 | 99 | 8,2% |
| Verba transitif ↔ intransitif | VBI→VBT 57, VBT→VBI 36 | 93 | 7,7% |
| Artikel ↔ klitika | ART→PRK 54, PRK→ART 13 | 67 | 5,5% |
| Adjektiva ↔ adverbia | ADV→ADJ 40, ADJ→ADV 25 | 65 | 5,4% |
| Preposisi ↔ konjungsi subordinatif | PPO→CSN 31, CSN→PPO 28 | 59 | 4,9% |

- Tertukarnya nomina dan nama diri tetap menjadi kesalahan terbesar.
- Adjektiva termasuk lemah (recall 0,771). Bila adjektiva dianggap nomina, urutan kata di jalur parsing bisa ikut salah.
- Akurasi untuk kata yang ada di data latih 93,8%, sedangkan untuk kata baru 82,9% (733 dari 884).
- Semua token berlabel benar pada 383 dari 1.000 kalimat.

### Precision, recall, dan F1 per label

TP = benar, FP = salah ditebak sebagai label ini, FN = label ini yang terlewat.

| Label                  | Jumlah |    TP |   FP |   FN | Precision |    Recall |        F1 |
| ---------------------- | -----: | ----: | ---: | ---: | --------: | --------: | --------: |
| NNO                    |   4330 |  3963 |  229 |  367 |     0,945 |     0,915 |     0,930 |
| PUN                    |   2786 |  2786 |    1 |    0 |     1,000 |     1,000 |     1,000 |
| NNP                    |   2740 |  2580 |  264 |  160 |     0,907 |     0,942 |     0,924 |
| PPO                    |   1395 |  1349 |   81 |   46 |     0,943 |     0,967 |     0,955 |
| VBI                    |    882 |   759 |   82 |  123 |     0,902 |     0,861 |     0,881 |
| ADV                    |    710 |   625 |   70 |   85 |     0,899 |     0,880 |     0,890 |
| ADJ                    |    652 |   503 |  119 |  149 |     0,809 |     0,771 |     0,790 |
| VBT                    |    635 |   587 |   62 |   48 |     0,904 |     0,924 |     0,914 |
| NUM                    |    544 |   520 |   41 |   24 |     0,927 |     0,956 |     0,941 |
| CCN                    |    535 |   487 |   18 |   48 |     0,964 |     0,910 |     0,937 |
| ART                    |    490 |   430 |   33 |   60 |     0,929 |     0,878 |     0,902 |
| VBP                    |    475 |   465 |   17 |   10 |     0,965 |     0,979 |     0,972 |
| PRR                    |    376 |   373 |    2 |    3 |     0,995 |     0,992 |     0,993 |
| TAME                   |    308 |   301 |    8 |    7 |     0,974 |     0,977 |     0,976 |
| CSN                    |    299 |   260 |   61 |   39 |     0,810 |     0,870 |     0,839 |
| PRN                    |    211 |   200 |   17 |   11 |     0,922 |     0,948 |     0,935 |
| PRK                    |    168 |   155 |   54 |   13 |     0,742 |     0,923 |     0,822 |
| KUA                    |    157 |   152 |   31 |    5 |     0,831 |     0,968 |     0,894 |
| NEG                    |    153 |   151 |    5 |    2 |     0,968 |     0,987 |     0,977 |
| VBL                    |     80 |    80 |    0 |    0 |     1,000 |     1,000 |     1,000 |
| SYM                    |     47 |    44 |    3 |    3 |     0,936 |     0,936 |     0,936 |
| PAR                    |     28 |    28 |    3 |    0 |     0,903 |     1,000 |     0,949 |
| PRI                    |     21 |    17 |    7 |    4 |     0,708 |     0,810 |     0,756 |
| INT                    |      8 |     5 |    2 |    3 |     0,714 |     0,625 |     0,667 |
| **Rata-rata makro**    |        |       |      |      | **0,900** | **0,917** | **0,907** |
| **Rata-rata berbobot** |  18030 | 16820 | 1210 | 1210 | **0,934** | **0,933** | **0,933** |

Skor PRI dan INT kurang stabil karena contohnya sedikit (21 dan 8 token).

<details>
<summary>Arti label</summary>

NNO nomina, PUN tanda baca, NNP nama diri, PPO preposisi, VBI verba intransitif, ADV adverbia, ADJ adjektiva, VBT verba transitif, NUM numeralia, CCN konjungsi koordinatif, ART artikel/penunjuk, VBP verba pasif, PRR pronomina relatif, TAME penanda kala/aspek/modal, CSN konjungsi subordinatif, PRN pronomina, PRK klitika, KUA kuantor, NEG negasi, VBL verba kopula, SYM simbol, PAR partikel, PRI pronomina interogatif, INT interjeksi.

</details>

## 5. Kemampuan parser

Pengujian memakai 608 kalimat ICON berisi maksimal 15 kata. TP, FP, dan FN dihitung per konstituen.

| Kondisi | TP | FP | FN | Precision | Recall | F1 | Dapat pohon | Pohon sama persis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Label kelas kata asli | 4337 | 906 | 938 | 0,827 | 0,822 | 0,825 | 608 (100%) | 222 (36,5%) |
| Label dari tagger (kondisi nyata) | 4156 | 1119 | 1119 | 0,788 | 0,788 | 0,788 | 608 (100%) | 183 (30,1%) |

Kesalahan tagger menurunkan F1 parser sebesar 3,7 poin. Parser selalu menemukan pohon, tetapi hanya sekitar sepertiganya yang sama persis dengan acuan.

## 6. Kemampuan terjemahan

*Baseline* adalah terjemahan kata per kata tanpa parsing. *Parsing saja* adalah hasil sebelum digabung dengan tabel frasa.

| Data uji | Metode | F1 kata | BLEU | chrF | Sama persis |
|---|---|---:|---:|---:|---:|
| **Tatoeba uji baru, 1.000 kalimat** | Baseline | 0,399 | 6,3 | 38,6 | 0,7% |
| | Parsing saja | 0,543 | 22,0 | 54,6 | 8,8% |
| | **Model akhir** | **0,694** | **45,1** | **68,4** | **26,3%** |
| **Tatoeba uji lama, 500 kalimat** | Baseline | 0,364 | 5,9 | 35,7 | 1,0% |
| | Parsing saja | 0,478 | 16,4 | 48,7 | 4,8% |
| | **Model akhir** | **0,615** | **34,2** | **61,3** | **16,2%** |
| **Berita ALT, 400 kalimat** | Baseline | 0,306 | 5,3 | 38,0 | 0,0% |
| | Parsing saja | 0,397 | 9,0 | 44,1 | 0,0% |
| | **Model akhir** | **0,541** | **21,6** | **55,4** | **0,7%** |
| Berita GlobalVoices, 305 kalimat | Baseline | 0,319 | 5,4 | 37,0 | 0,7% |
| | Parsing saja | 0,402 | 9,8 | 42,3 | 0,0% |
| | **Model akhir** | **0,486** | **17,4** | **50,3** | **2,6%** |
| Wikipedia, 500 kalimat | Baseline | 0,391 | 9,7 | 42,8 | 0,8% |
| | Parsing saja | 0,434 | 11,1 | 45,6 | 0,0% |
| | **Model akhir** | **0,535** | **21,2** | **55,7** | **1,0%** |
| Alami, 45 kalimat | Baseline | 0,645 | 19,3 | 59,9 | 2,2% |
| | Parsing saja | **0,932** | **78,7** | **93,6** | **66,7%** |
| | Model akhir | 0,852 | 70,0 | 86,4 | 48,9% |
| Uji buta (templat), 300 kalimat | Baseline | 0,637 | 9,3 | 58,2 | 4,7% |
| | Parsing saja | **0,994** | **97,8** | **99,3** | **96,7%** |
| | Model akhir | 0,993 | 97,7 | 99,1 | 96,0% |
| Templat, 200 kalimat | Baseline | 0,620 | 10,1 | 57,1 | 4,0% |
| | Parsing saja | 0,997 | 99,0 | 99,6 | 98,0% |
| | Model akhir | 0,997 | 99,0 | 99,6 | 98,0% |

- Pada kalimat nyata, model akhir jauh lebih baik daripada parsing saja. **Kenaikan itu terutama datang dari tabel frasa, bukan dari parsing.**
- Pada 45 kalimat alami buatan tangan, parsing saja justru lebih baik (78,7 lawan 70,0).
- ALT adalah ukuran paling jujur untuk teks baru, karena sumbernya tidak pernah dipakai melatih.
- Setiap kalimat hanya punya satu acuan, sehingga terjemahan benar dengan kata lain tetap dinilai salah.

### Kategori kesalahan

| Kategori | Tatoeba baru 1.000 | Tatoeba lama 500 | ALT 400 | GlobalVoices 305 | Wikipedia 500 | Alami 45 | Uji buta 300 | Templat 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Benar (sama persis) | 263 | 81 | 3 | 8 | 5 | 22 | 288 | 196 |
| Kata tidak dikenal | 68 | 30 | 106 | 77 | 181 | 0 | 0 | 0 |
| Salah struktur (kata sama, urutan beda) | 11 | 3 | 1 | 3 | 2 | 0 | 2 | 0 |
| Salah label kelas kata* | – | – | – | – | – | – | 1 | 0 |
| Beda pilihan kata | 658 | 386 | 290 | 217 | 312 | 23 | 9 | 4 |

\* Hanya data templat yang memiliki label kelas kata acuan. Pada data lain (–), kesalahan label ikut tercatat sebagai beda pilihan kata.

"Beda pilihan kata" berarti hasilnya tidak sama persis dengan acuan, jadi belum tentu salah. Pada 23 kalimat alami yang berbeda, pembacaan manual oleh Claude menemukan:

| Jenis perbedaan | Jumlah | Contoh (acuan → model) |
|---|---:|---|
| Kata penunjuk *that* → *the* | 6 | *That meeting* → *The meeting* |
| Artikel *a/the* | 5 | *a bus* → *the bus* |
| Jamak atau tunggal | 4 | *new shoes* → *a new shoe* |
| Variasi kata yang masih wajar | 4 | *do not* → *don't* |
| **Tata bahasa atau makna rusak** | 4 | *That team is very great* → *That team great once* |

### Skenario aplikasi yang gagal

| Masukan | Harapan | Keluaran |
|---|---|---|
| Dia membeli mobil baru. | memuat *he buys a new car.* | He bought a new car. |
| Anak itu bermain bola. | diawali *That child plays* | The child plays ball. |

Keduanya terjemahan yang wajar, tetapi tidak sesuai jawaban harapan. Jawaban harapannya tidak diubah.

## 7. Keterbatasan

Contoh berikut dicoba di luar data uji untuk mencari kelemahan, jadi bukan ukuran tingkat keberhasilan.

| Masukan | Keluaran model | Masalah |
|---|---|---|
| Berapa harga baju ini? | How much does this shirt? | Kata *cost* hilang; hasil parsing saja benar (*How much is this shirt?*) |
| Saya melihat tanda di sana. | I saw the there. | Kata "tanda" hilang |
| Pemerintah menaikkan harga bahan bakar mulai bulan depan. | The government took the fuel prices to start next month. | "menaikkan" salah makna |
| Presiden meresmikan jembatan baru di Sulawesi Selatan. | The president meresmikan a new bridge in South Sulawesi. | "meresmikan" tidak dikenal |
| Mahasiswa itu mengerjakan skripsi sampai larut malam. | The students working skripsi until late at night. | Kata bantu *are* hilang, "skripsi" tidak dikenal |
| Penelitian ini bertujuan untuk mengukur kinerja mesin penerjemah. | This research aims to measure performance engine translator. | Urutan frasa nomina di akhir kalimat |
| Buku yang saya beli kemarin hilang. | The book I bought yesterday been lost. | Kata bantu *has* hilang |
| Ketika hujan turun, anak-anak berlari masuk ke rumah. | When it rained, children run entered the house. | Dua verba berurutan |
| Gue nggak ngerti maksud lo. | I not ngerti mean lo. | Bahasa gaul |
| Dia panjang tangan. | He long arms. | Idiom |

- **Kesalahan yang terdengar lancar.** Tabel frasa kadang menghilangkan kata atau memakai idiom yang tidak setia. Contohnya *"Nasi sudah menjadi bubur"* menjadi *"No use crying over spilt milk"*: maknanya sepadan, tetapi bukan terjemahan harfiah.
- **Informasi yang tidak ada di kalimat asal.** *He/she*, *a/the*, dan kala lampau yang tidak ditandai harus ditebak.
- **Kosakata.** 6–7% kalimat Tatoeba masih mengandung kata tak dikenal. Pada berita angkanya 25–27%, dan pada Wikipedia 36%.
- **Satu kalimat, tanpa konteks.** Model tidak memakai konteks antarkalimat. Arah Inggris → Indonesia ditangani model terpisah yang jauh lebih sederhana dan tidak dibahas di dokumen ini; angkanya ada di `HANDOFF.md`.
- **Penilaian manusia belum ada.** Lembarnya sudah dibuat ulang dengan model sekarang, tetapi kolom nilainya masih kosong: `penilaian/penilaian_manusia_50.csv` (kalimat templat) dan `penilaian/penilaian_manusia_nyata_50.csv` (kalimat percakapan dan berita).

## 8. Kesimpulan

Model layak dipakai sebagai demonstrasi penerjemahan statistik berbasis parsing untuk kalimat pendek sehari-hari. Pada semua data uji, hasilnya jauh lebih baik daripada terjemahan kata per kata. Model belum layak menjadi penerjemah umum: hanya 16–26% kalimat Tatoeba dan sekitar 1–3% kalimat berita serta Wikipedia yang sama persis dengan acuan, dan sebagian kesalahannya mengubah makna.

Prioritas perbaikan berikutnya:

1. Isi kedua lembar penilaian manusia. Lembar kalimat nyata lebih menggambarkan kemampuan model.
2. Perbaiki pola *"nomina + itu + predikat"* di jalur gabungan (*That team great once*), yang lebih baik ditangani jalur parsing.
3. Lengkapi kata bantu yang hilang (*been lost* → *has been lost*).
4. Tambah kosakata berita, misalnya "meresmikan" dan "skripsi".
5. Kurangi kata isi yang hilang. Perbaikan di putaran 3 belum menunjukkan penurunan yang terukur.
