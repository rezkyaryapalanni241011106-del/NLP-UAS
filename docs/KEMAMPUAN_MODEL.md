# Kemampuan Model Penerjemah Indonesia → Inggris

Model yang diuji: `model/model_penerjemah.pkl` (versi putaran 5, yang terpasang sekarang). Tanggal pengujian: 27 Desember 2026.

Dokumen untuk versi sebelumnya ada di `arsip/versi_lama/KEMAMPUAN_MODEL.md` (model awal), `arsip/versi_3/KEMAMPUAN_MODEL.md` (putaran 2), `arsip/versi_4/docs/KEMAMPUAN_MODEL.md` (putaran 3), dan `arsip/versi_5/docs/KEMAMPUAN_MODEL.md` (putaran 4). Riwayat perubahannya ada di `PERBAIKAN_MODEL.md`.

## 1. Ringkasan

Model menerjemahkan **satu kalimat Indonesia pendek (maksimal 15 kata)** ke bahasa Inggris. Hasilnya sering tepat untuk kalimat percakapan sehari-hari, termasuk pertanyaan, perintah, dan sapaan. Untuk kalimat berita dan ensiklopedia, maksudnya sering tertangkap tetapi susunannya masih berantakan. Ejaan tidak baku yang umum (*nggak*, *udah*, *didepan*) sudah dikenali, tetapi bahasa gaul lain dan idiom belum bisa diandalkan.

| Komponen                                              | Data uji                         | Hasil utama                                |
| ----------------------------------------------------- | -------------------------------- | ------------------------------------------ |
| **Terjemahan, data uji utama proposal**               | Tatoeba, 200 kalimat (bagian dari 1.000 di bawah) | BLEU **46,0**, chrF 69,5 |
| **Terjemahan, percakapan**                            | Tatoeba, 1.000 kalimat uji baru  | BLEU **45,4**, chrF 69,0                   |
| **Terjemahan, percakapan**                            | Tatoeba, 500 kalimat uji lama    | BLEU **34,6**, chrF 61,5                   |
| **Terjemahan, berita dari sumber yang tidak dilatih** | ALT, 400 kalimat                 | BLEU **21,6**, chrF 55,7                   |
| Terjemahan, berita                                    | GlobalVoices, 305 kalimat        | BLEU 18,2, chrF 51,0                       |
| Terjemahan, ensiklopedia                              | Wikipedia, 500 kalimat           | BLEU 19,6, chrF 54,6                       |
| Terjemahan, kalimat alami buatan tangan               | 45 kalimat                       | BLEU 72,3, 22 dari 45 sama persis          |
| Terjemahan, kalimat templat                           | 200 dan 300 kalimat              | BLEU 99,0 dan 97,7                         |
| POS tagger (HMM trigram + Viterbi)                    | ICON test, 1.000 kalimat         | Akurasi **93,29%**, F1 makro 0,907         |
| Parser (PCFG + CYK), label dari tagger                | ICON test, 608 kalimat ≤ 15 kata | F1 **78,8%**, semua kalimat mendapat pohon |
| Parser (PCFG + CYK), label dari tagger                | ICON test, seluruh 1.000 kalimat | F1 **71,4%**, semua kalimat mendapat pohon |
| Uji fungsi aplikasi                                   | 35 skenario                      | 34 lulus                                   |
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
| Tatoeba uji baru, 1.000 | 21 | 979 |
| Tatoeba uji lama, 500 | 7 | 493 |
| Berita ALT, 400 | 0 | 400 |
| Berita GlobalVoices, 305 | 1 | 304 |
| Wikipedia, 500 | 1 | 499 |
| Alami, 45 | 24 | 21 |
| Uji buta templat, 300 | 298 | 2 |
| Templat, 200 | 200 | 0 |

Kosakatanya: 21.746 kata kunci kamus (2.299 kata kamus inti, sisanya dari gkamus-id-en; 212 di antaranya ungkapan multikata), 107 ejaan tidak baku yang dibakukan lebih dulu, serta sekitar 255.000 frasa Indonesia. Frasa itu dipelajari dari 22.524 pasang Tatoeba, 7.068 pasang berita, 52.501 pasang Wikipedia, dan 3.000 pasang templat.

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
| Verba dua objek | Ibu membelikan adik sepeda baru. | The mother buys a younger brother a new bicycle. |
| Ejaan tidak baku | Aku nggak tahu. | I don't know. |
| Kata depan yang ditulis serangkai | Buku itu diatas meja. | That book is on the table. |
| Kosakata digital | Dia sedang mengunduh aplikasi baru. | He is downloading the new application. |
| Kesesuaian subjek dan verba | Kakak saya bekerja di rumah sakit. | My brother works in a hospital. |

Aplikasi juga menampilkan label kelas kata, pohon sintaksis, dan jalur yang dipakai. Ada peringatan untuk masukan kosong, kata tidak dikenal, dan kalimat lebih dari 15 kata.

Kalimat paling lama membutuhkan 0,70 detik di notebook terakhir (pernah 1,10 detik saat memori laptop hampir penuh). Target proposal adalah 2 detik.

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

Pengujian memakai seluruh `test.txt` ICON (1.000 kalimat), dengan 608 kalimat berisi maksimal 15 kata dilaporkan terpisah sesuai proposal 3.8. TP, FP, dan FN dihitung per konstituen.

**Kalimat maksimal 15 kata (batas masukan aplikasi)**

| Kondisi | TP | FP | FN | Precision | Recall | F1 | Dapat pohon | Pohon sama persis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Label kelas kata asli | 4337 | 906 | 938 | 0,827 | 0,822 | 0,825 | 608 (100%) | 222 (36,5%) |
| Label dari tagger (kondisi nyata) | 4156 | 1119 | 1119 | 0,788 | 0,788 | 0,788 | 608 (100%) | 183 (30,1%) |

Kesalahan tagger menurunkan F1 parser sebesar 3,7 poin. Parser selalu menemukan pohon, tetapi hanya sekitar sepertiganya yang sama persis dengan acuan.

**Kalimat lebih dari 15 kata dan keseluruhan**

| Kalimat | Label | TP | FP | FN | Precision | Recall | F1 | Dapat pohon | Pohon sama persis |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| > 15 kata (392) | asli | 4782 | 2044 | 2133 | 0,701 | 0,692 | 0,696 | 392 (100%) | 15 (3,8%) |
| > 15 kata (392) | tagger | 4547 | 2359 | 2368 | 0,658 | 0,658 | 0,658 | 392 (100%) | 11 (2,8%) |
| **Semua (1.000)** | asli | 9119 | 2950 | 3071 | 0,756 | 0,748 | 0,752 | 1000 (100%) | 237 (23,7%) |
| **Semua (1.000)** | tagger | 8703 | 3478 | 3487 | 0,714 | 0,714 | **0,714** | 1000 (100%) | 194 (19,4%) |

- Pada kalimat panjang, F1 turun 13 poin (78,8% → 65,8%) dan pohon yang sama persis hampir tidak ada.
- Kalimat panjang juga jauh lebih lambat: rata-rata 1,2 detik dan paling lama 28 detik (kalimat terpanjang 64 kata), diukur saat 6 proses berjalan bersamaan. Target 2 detik di proposal hanya berlaku untuk kalimat hingga 15 kata.
- Ulangi dengan `python skrip/evaluasi_parser.py 6` (sekitar 3 menit).

## 6. Kemampuan terjemahan

*Baseline* adalah terjemahan kata per kata tanpa parsing. *Parsing saja* adalah hasil sebelum digabung dengan tabel frasa.

| Data uji | Metode | F1 kata | BLEU | chrF | Sama persis |
|---|---|---:|---:|---:|---:|
| **Data uji proposal, 200 kalimat Tatoeba** | Baseline | 0,393 | 3,8 | 40,2 | 0,0% |
| | Parsing saja | 0,536 | 21,7 | 55,2 | 7,5% |
| | **Model akhir** | **0,698** | **46,0** | **69,5** | **27,0%** |
| **Tatoeba uji baru, 1.000 kalimat** | Baseline | 0,410 | 6,5 | 40,2 | 0,7% |
| | Parsing saja | 0,552 | 22,9 | 56,2 | 9,6% |
| | **Model akhir** | **0,695** | **45,4** | **69,0** | **26,3%** |
| **Tatoeba uji lama, 500 kalimat** | Baseline | 0,371 | 6,0 | 37,1 | 1,6% |
| | Parsing saja | 0,485 | 16,5 | 49,9 | 4,8% |
| | **Model akhir** | **0,621** | **34,6** | **61,5** | **16,8%** |
| **Berita ALT, 400 kalimat** | Baseline | 0,330 | 6,0 | 41,6 | 0,0% |
| | Parsing saja | 0,420 | 10,4 | 47,6 | 0,0% |
| | **Model akhir** | **0,540** | **21,6** | **55,7** | **0,8%** |
| Berita GlobalVoices, 305 kalimat | Baseline | 0,334 | 5,8 | 40,0 | 0,7% |
| | Parsing saja | 0,416 | 10,4 | 45,0 | 0,0% |
| | **Model akhir** | **0,492** | **18,2** | **51,0** | **2,6%** |
| Wikipedia, 500 kalimat | Baseline | 0,395 | 8,7 | 45,4 | 0,8% |
| | Parsing saja | 0,435 | 10,7 | 47,8 | 0,0% |
| | **Model akhir** | **0,520** | **19,6** | **54,6** | **0,8%** |
| Alami, 45 kalimat | Baseline | 0,645 | 19,3 | 59,9 | 2,2% |
| | Parsing saja | **0,932** | **78,7** | **93,6** | **66,7%** |
| | Model akhir | 0,864 | 72,3 | 87,5 | 48,9% |
| Uji buta (templat), 300 kalimat | Baseline | 0,637 | 9,3 | 58,2 | 4,7% |
| | Parsing saja | **0,994** | **97,8** | **99,3** | **96,7%** |
| | Model akhir | 0,993 | 97,7 | 99,1 | 96,0% |
| Templat, 200 kalimat | Baseline | 0,620 | 10,1 | 57,1 | 4,0% |
| | Parsing saja | 0,997 | 99,0 | 99,6 | 98,0% |
| | Model akhir | 0,997 | 99,0 | 99,6 | 98,0% |

- Pada kalimat nyata, model akhir jauh lebih baik daripada parsing saja. **Kenaikan itu terutama datang dari tabel frasa, bukan dari parsing.**
- Pada 45 kalimat alami buatan tangan, parsing saja justru lebih baik (78,7 lawan 72,3).
- ALT adalah ukuran paling jujur untuk teks baru, karena sumbernya tidak pernah dipakai melatih.
- Setiap kalimat hanya punya satu acuan, sehingga terjemahan benar dengan kata lain tetap dinilai salah.

### Kategori kesalahan

| Kategori | Proposal 200 | Tatoeba baru 1.000 | Tatoeba lama 500 | ALT 400 | GlobalVoices 305 | Wikipedia 500 | Alami 45 | Uji buta 300 | Templat 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benar (sama persis) | 54 | 263 | 84 | 3 | 8 | 4 | 22 | 288 | 196 |
| Kata tidak dikenal | 4 | 31 | 10 | 49 | 35 | 111 | 0 | 0 | 0 |
| Salah struktur (kata sama, urutan beda) | 0 | 10 | 3 | 1 | 3 | 1 | 0 | 2 | 0 |
| Salah label kelas kata* | – | – | – | – | – | – | – | 1 | 0 |
| Beda pilihan kata | 142 | 696 | 403 | 347 | 259 | 384 | 23 | 9 | 4 |

\* Hanya data templat yang memiliki label kelas kata acuan. Pada data lain (–), kesalahan label ikut tercatat sebagai beda pilihan kata.

"Beda pilihan kata" berarti hasilnya tidak sama persis dengan acuan, jadi belum tentu salah. Pada 23 kalimat alami yang berbeda di putaran 3, pembacaan manual oleh Claude menemukan (belum diulang untuk putaran 4 dan 5):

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

Terjemahannya wajar, tetapi tidak sesuai jawaban harapan. Jawaban harapannya tidak diubah.

## 7. Keterbatasan

Contoh berikut dicoba di luar data uji untuk mencari kelemahan, jadi bukan ukuran tingkat keberhasilan.

| Masukan | Keluaran model | Masalah |
|---|---|---|
| Berapa harga baju ini? | How much does this shirt? | Kata *cost* hilang; hasil parsing saja benar (*How much is this shirt?*) |
| Saya melihat tanda di sana. | I saw the there. | Kata "tanda" hilang |
| Pemerintah menaikkan harga bahan bakar mulai bulan depan. | The government raising prices fuel start next month. | Kata bantu *is* hilang dan urutan *fuel prices* terbalik |
| Presiden meresmikan jembatan baru di Sulawesi Selatan. | President inaugurate the new bridge in South Sulawesi. | *The* hilang dan verbanya tidak sesuai subjek; hasil parsing saja benar pada bagian itu |
| Mahasiswa itu mengerjakan skripsi sampai larut malam. | Students working on that thesis until late at night. | Kata bantu *are* hilang |
| Penelitian ini bertujuan untuk mengukur kinerja mesin penerjemah. | This research aims to measure performance engine translator. | Urutan frasa nomina di akhir kalimat |
| Mengapa dia menangis? | Why does he crying? | Kata bantu salah; di putaran 3 kalimat ini benar |
| Teropong itu mahal. | That binoculars is expensive. | Seharusnya *Those binoculars are* |
| Ketika hujan turun, anak-anak berlari masuk ke rumah. | When it rained, children run entered the house. | Dua verba berurutan |
| Gue nggak ngerti maksud lo. | I don't understand lo mean. | *Lo* belum masuk daftar ejaan tidak baku |
| Buku yang saya beli kemarin hilang. | The book I bought yesterday gone. | Kata bantu *is* hilang; di putaran 4 hasilnya benar (*is missing*) |
| Saya harus mencetak laporan ini. | I must scored this report. | Arti salah: *mencetak* sering berarti "mencetak gol" di data latih |
| Rahasia-rahasiamu aman. | Your secret safes. | Bentuk jamak kata ulang berakhiran hilang |
| Dia panjang tangan. | He is long hands. | Idiom |

- **Kesalahan yang terdengar lancar.** Tabel frasa kadang menghilangkan kata atau memakai idiom yang tidak setia. Contohnya *"Nasi sudah menjadi bubur"* menjadi *"No use crying over spilt milk"*: maknanya sepadan, tetapi bukan terjemahan harfiah.
- **Informasi yang tidak ada di kalimat asal.** *He/she*, *a/the*, dan kala lampau yang tidak ditandai harus ditebak.
- **Kosakata.** 2–3% kalimat Tatoeba masih mengandung kata tak dikenal. Pada berita angkanya 11–12%, dan pada Wikipedia 22%. Sebelum gkamus dipakai, angkanya 6–7%, 25–27%, dan 36%.
- **Satu kalimat, tanpa konteks.** Model tidak memakai konteks antarkalimat. Arah Inggris → Indonesia ditangani model terpisah yang jauh lebih sederhana dan tidak dibahas di dokumen ini; angkanya ada di `HANDOFF.md`.
- **Penilaian manusia hanya 50 kalimat pendek.** *Adequacy* 4,49 dan *fluency* 4,39 (skala 1–5, tiga penilai) pada data uji proposal, setelah sebagian nilai direvisi. Rinciannya di `PANDUAN_BAB_IV.md` bagian 3.9.

## 8. Kesimpulan

Model layak dipakai sebagai demonstrasi penerjemahan statistik berbasis parsing untuk kalimat pendek sehari-hari. Pada semua data uji, hasilnya jauh lebih baik daripada terjemahan kata per kata. Model belum layak menjadi penerjemah umum: hanya 16–26% kalimat Tatoeba dan sekitar 1–3% kalimat berita serta Wikipedia yang sama persis dengan acuan, dan sebagian kesalahannya mengubah makna.

Prioritas perbaikan berikutnya:

1. Cek ulang nilai yang janggal di lembar tambahan `penilaian_manusia_nyata_50.csv`, kalau mau dipakai di laporan.
2. Perbaiki pola *"nomina + itu + predikat"* di jalur gabungan (*That team great once*), yang lebih baik ditangani jalur parsing.
3. Lengkapi kata bantu yang hilang atau salah (*Why does he crying?*, *The book I bought yesterday gone*).
4. Cari penyebab BLEU Wikipedia yang turun 1,5 poin setelah gkamus dipakai.
5. Kurangi kata isi yang hilang. Perbaikan di putaran 3 belum menunjukkan penurunan yang terukur.
