# Teknik Peningkatan Nilai Evaluasi, Putaran 1 sampai 5

Ringkasan teknik yang dipakai untuk menaikkan nilai evaluasi penerjemah Indonesia → Inggris, urut dari putaran pertama sampai terakhir. Semuanya metode statistik dan aturan, **tanpa *deep learning***. Rincian lengkap dan percobaan lain ada di `PERBAIKAN_MODEL.md`.

## Ringkasan

| Putaran | Fokus | Teknik yang paling berpengaruh | BLEU Tatoeba, 1.000 kalimat |
|---|---|---|---:|
| Awal | – | – | 8,6 |
| 1 | Aturan, kamus, tagger, parser | Memperbesar kamus | 21,1 |
| 2 | BLEU | **Tabel frasa** | **42,3** |
| 3 | Berita dan tata bahasa | Data latih berita dan Wikipedia | 45,1 |
| 4 | Kosakata dan kecepatan | Kamus gkamus-id-en | 45,2 |
| 5 | Kosakata dan ejaan | Perbaikan kamus dan ejaan tidak baku | 45,4 |

**Kenaikan yang jelas terjadi di putaran 1 sampai 3.** Putaran 4 dan 5 mengurangi kata yang tidak dikenal, tetapi BLEU-nya praktis tetap.

Data uji utama proposal (200 pasang Tatoeba) baru dibuat setelah putaran 5, jadi hanya punya satu angka: **BLEU 46,0**. Perbandingan antarputaran memakai 1.000 kalimat di atas, dan 200 kalimat itu adalah bagian darinya.

## Putaran 1: aturan, kamus, tagger, dan parser

**Masalah awal:** BLEU 99 pada kalimat templat, tetapi hanya 4,9 pada 500 kalimat nyata dari Tatoeba.

| No. | Teknik | Yang diubah |
|---:|---|---|
| 1 | Aturan transfer baru | Kalimat tanya, perintah, ajakan, sapaan, klitika (*-nya*, *ku-*), perbandingan, *there is/are*, bilangan majemuk |
| 2 | Kamus diperbesar | 387 → 1.958 kata kunci |
| 3 | Data latih nyata | 3.000 pasang templat ditambah 9.155 pasang Tatoeba, untuk IBM Model 1 dan bigram |
| 4 | HMM bigram → **trigram** | Memakai dua label sebelumnya, ciri huruf kapital, serta tebakan dari awalan dan akhiran |
| 5 | **Anotasi induk** pada PCFG | `NP` dibedakan menjadi `NP^S` dan `NP^VP`; isi sel CYK dinaikkan dari 60 ke 150 |

Sumbangan tiap teknik, ditambahkan satu per satu pada 500 kalimat dev Tatoeba:

| Tahap | BLEU | Kenaikan |
|---|---:|---:|
| Model awal | 6,2 | – |
| + aturan transfer | 9,2 | +3,0 |
| + kamus | 19,4 | **+10,2** |
| + data Tatoeba | 20,3 | +0,9 |
| + tagger trigram | 20,5 | +0,2 |
| + anotasi induk | 20,6 | +0,1 |

| Ukuran komponen | Awal | Putaran 1 |
|---|---:|---:|
| Akurasi POS tagger | 92,05% | **93,29%** |
| F1 parser (≤ 15 kata, label tagger) | 76,3% | **78,8%** |

Tagger dan parser membaik pada ukurannya sendiri, tetapi pengaruhnya ke BLEU kecil. Setelah putaran ini keduanya tidak diubah lagi.

## Putaran 2: tabel frasa

**Masalah:** terjemahan kata demi kata tetap kaku walau kosakatanya cukup.

| No. | Teknik | Yang diubah |
|---:|---|---|
| 1 | Data latih ditambah | Tatoeba 9.155 → 22.524 pasang |
| 2 | **Tabel frasa A** | Belajar terjemahan per frasa, Indonesia → Inggris (Koehn dkk., 2003) |
| 3 | **Tabel frasa B** | Belajar memperbaiki keluaran parsing (*statistical post-editing*, Simard dkk., 2007) |
| 4 | Model bahasa **trigram Kneser-Ney** | Dari 500.000 kalimat Inggris; bigram lama tetap dipakai di jalur parsing |
| 5 | ***Minimum Bayes Risk*** | Memilih kandidat yang paling mirip dengan kandidat lain dari A, B, dan parsing |
| 6 | Pemilih jalur | Kalimat berpola inti langsung memakai hasil parsing |
| 7 | Penyetelan bobot | Pada 1.000 kalimat dev, bukan data uji |

Sumbangan pada 1.000 kalimat dev Tatoeba:

| Sistem | BLEU |
|---|---:|
| Putaran 1 | 21,2 |
| Parsing saja, dilatih ulang dengan data baru | 22,1 |
| Tabel frasa A saja | 40,4 |
| Tabel frasa B saja | 39,2 |
| A + B + parsing | **41,4** |
| Ditambah pemilih jalur (yang dipasang) | 40,6 |

Pemilih jalur menurunkan BLEU 0,8 poin, tetapi tetap dipakai. Tanpa itu hanya 24 dari 35 skenario aplikasi yang lulus.

## Putaran 3: berita dan tata bahasa

**Masalah:** BLEU berita dan Wikipedia hanya 11–12, dan kata kerjanya sering tidak sesuai subjek.

| No. | Teknik | Yang diubah |
|---:|---|---|
| 1 | **Data latih formal** | 7.068 pasang berita dan 52.501 pasang Wikipedia, dengan bobot 0,5 |
| 2 | Model bahasa diperluas | Ditambah 113.889 kalimat Inggris berita dan Wikipedia |
| 3 | `VerbRepair` | Memperbaiki kesesuaian subjek dan verba, bentuk setelah *do/does/did*, serta *is/are* yang hilang |
| 4 | Penjaga kata isi | Menghukum terjemahan yang menghilangkan atau menambah kata isi |
| 5 | Verba dua objek | *membelikan [adik] [sepeda baru]* dipisah dengan benar |
| 6 | Penyetelan ulang bobot | Pada 1.600 kalimat dev: Tatoeba, berita, dan Wikipedia |

- BLEU berita ALT naik dari 11,3 ke **21,6**, dan Wikipedia dari 11,6 ke **21,2**.
- Kenaikannya terutama dari data baru dan penyetelan ulang. `VerbRepair` hanya menambah 0,0–0,3 poin di data dev, tetapi memperbaiki kesalahan yang mencolok.
- Penjaga kata isi belum terbukti mengurangi kata yang hilang.

## Putaran 4: gkamus dan GPU

**Masalah:** 465 dari 2.705 kalimat uji nyata masih mengandung kata yang tidak dikenal.

| No. | Teknik | Yang diubah |
|---:|---|---|
| 1 | **Kamus gkamus-id-en** | 1.958 → 21.458 kata kunci, setelah arti yang tidak layak dibuang |
| 2 | Prioritas arti | Arti yang juga ada di WordNet Bahasa didahulukan |
| 3 | Pelatihan dengan operasi larik dan GPU | IBM Model 1: 6,6 detik → 0,2 detik. Ini mempercepat pelatihan, bukan menaikkan nilai |

- Kalimat dengan kata tak dikenal turun dari 465 ke **255**.
- BLEU praktis tetap, kecuali Wikipedia yang **turun** dari 21,2 ke 19,7. Penyebabnya belum diketahui.

## Putaran 5: perbaikan kamus dan ejaan (versi terpasang)

**Masalah:** sebagian arti gkamus keliru (*salat* → "salad"), dan ejaan tidak baku belum dikenali.

| No. | Teknik | Yang diubah |
|---:|---|---|
| 1 | Pemeriksaan karakter dataset | Panjang kalimat, kata tak dikenal, *noise*, dan sebaran kata, untuk menentukan perbaikan |
| 2 | Perbaikan kamus | 340 entri baru atau yang dikoreksi |
| 3 | **Pembakuan ejaan** | 107 pasangan, misalnya *udah* → *sudah* dan *didepan* → *di depan* |
| 4 | Kata ulang berakhiran | *paru-parunya* dipisah sebelum dicari di kamus |

- Kalimat dengan kata tak dikenal turun dari 255 ke **236**.
- Selisih BLEU-nya paling banyak 0,2 poin dan belum diuji signifikansinya, jadi **jangan ditulis sebagai kenaikan**.

## Nilai di semua putaran

| BLEU | Awal | Putaran 1 | Putaran 2 | Putaran 3 | Putaran 4 | Putaran 5 |
|---|---:|---:|---:|---:|---:|---:|
| Tatoeba uji baru, 1.000 | 8,6 | 21,1 | 42,3 | 45,1 | 45,2 | **45,4** |
| Tatoeba uji lama, 500 | 4,9 | 16,0 | 31,4 | 34,2 | 34,4 | **34,6** |
| Berita ALT, 400 | – | – | 11,3 | 21,6 | **21,7** | 21,6 |
| Berita GlobalVoices, 305 | – | – | 11,5 | 17,4 | **18,3** | 18,2 |
| Wikipedia, 500 | – | – | 11,6 | **21,2** | 19,7 | 19,6 |
| Kalimat alami, 45 | **81,2** | 78,6 | 73,2 | 70,0 | 72,3 | 72,3 |
| Templat lain, 300 | **99,1** | 98,4 | 97,5 | 97,7 | 97,7 | 97,7 |

Tanda "–" berarti data ujinya belum ada saat itu. **Dua baris terakhir turun:** model menjadi lebih baik pada kalimat nyata, tetapi sedikit lebih buruk pada kalimat buatan yang sederhana. Pada 45 kalimat alami rentangnya lebar karena datanya sedikit.

## Dicoba tetapi tidak dipakai

| Putaran | Percobaan | Alasan |
|---:|---|---|
| 1 | Bigram dengan interpolasi | BLEU dev hampir sama, skor templat turun |
| 2 | Model bahasa dari hampir 2 juta kalimat | BLEU dev tetap, ukuran dua kali lipat |
| 3 | Membuang frasa yang menghilangkan kata | BLEU dev turun 0,5–1 poin |
| 3 | Menghukum keluaran tanpa verba | Wikipedia turun 0,7 poin |
| 4 | Membalik gkamus untuk Inggris → Indonesia | BLEU templat turun dari 81,2 ke 75,0 |

## Kesimpulan

1. **Yang paling menaikkan BLEU adalah tabel frasa, kosakata, dan data latih**, bukan tagger atau parser. Ini perlu ditulis jujur karena judul proyeknya *probabilistic parsing*. Pada 1.000 kalimat Tatoeba, parsing saja mendapat 22,9 dan model akhir 45,4.
2. **Menambah kosakata tidak selalu menaikkan BLEU.** Di putaran 1 pengaruhnya besar, di putaran 4 dan 5 hampir tidak ada.
3. **Teknik dipilih dengan data dev, bukan data uji.** Tidak ada kalimat uji di data latih. Namun, beberapa data uji sudah dinilai lebih dari sekali, dan satu prioritas putaran 3 berasal dari kesalahan pada 45 kalimat alami.
