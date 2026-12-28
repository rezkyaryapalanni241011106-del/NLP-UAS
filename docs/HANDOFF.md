# Handoff: Penerjemah Indonesia ↔ Inggris

Per 27 Desember 2026. Dokumen ini untuk siapa pun yang melanjutkan proyek.

## 1. Kondisi sekarang

- Aplikasi, model, notebook, dan inferensi batch berjalan. Versi terpasang adalah **putaran 5** (perbaikan kamus dan ejaan tidak baku), ditambah arah Inggris → Indonesia dan web dua arah buatan anggota kelompok.
- Notebook terakhir dijalankan penuh: 58 sel kode, 0 error. Model yang terpasang adalah hasil notebook itu, sesuai angka di dokumen ini.
- **Yang menunggu orang:** penulisan Bab IV. Penilaian manusia yang wajib sudah selesai (*adequacy* 4,49, *fluency* 4,39); beberapa nilai di lembar tambahan masih perlu dicek ulang (bagian 10). Verifikasi data uji sudah selesai: 197 dari 200 acuan dinilai benar.

| Ukuran utama | Hasil |
|---|---:|
| **BLEU data uji proposal, 200 pasang Tatoeba** (kata per kata 3,8; parsing saja 21,7) | **46,0** |
| BLEU Tatoeba (percakapan), 1.000 kalimat uji baru | 45,4 |
| BLEU Tatoeba, 500 kalimat uji lama | 34,6 |
| BLEU berita ALT, 400 kalimat (sumbernya tidak pernah dilatih) | 21,6 |
| BLEU kalimat alami buatan tangan, 45 kalimat | 72,3 |
| Akurasi POS tagger, 1.000 kalimat ICON | 93,29% |
| F1 parser: 608 kalimat ≤ 15 kata / seluruh 1.000 kalimat ICON | 78,8% / 71,4% |
| Skenario aplikasi / uji antarmuka | 34 dari 35 / 11 dari 11 |

Rincian kemampuan ada di `KEMAMPUAN_MODEL.md`. Riwayat perubahan dan percobaan yang gagal ada di `PERBAIKAN_MODEL.md`.

### Putaran 5 (27 Desember 2026)

- **Karakter dataset:** bagian baru 3.1 di notebook, berisi panjang kalimat, rasio EN/ID, kata tak dikenal, *noise*, sebaran frekuensi kata, dan label ICON.
- **Kamus:** 340 entri baru di `data/kamus_tambahan.tsv`, untuk kata yang belum ada (*tersandung*, *akuntan*) dan arti gkamus yang keliru (*salat* → "salad", *resep* → "enjoyable").
- **Ejaan tidak baku:** 107 baris berkelas `BAKU` di berkas yang sama (*udah* → *sudah*, *didepan* → *di depan*). Tanda `-` berarti katanya dibuang (*nih*, *dong*).
- **Kode:** `src/mt_transfer.py` membakukan ejaan dan memisahkan kata ulang berakhiran (*paru-parunya*); `src/mt_frasa.py` kini mencari kata bertanda hubung di kamus.
- **Versi putaran 4** disimpan di `arsip/versi_5/`, lengkap dengan modelnya.

**Hasil: lebih sedikit kata yang gagal, tetapi BLEU praktis tetap.** Selisih BLEU-nya kecil dan belum diuji signifikansinya, jadi jangan ditulis sebagai kenaikan.

| Data uji | Kalimat dengan kata tak dikenal (putaran 4 → 5) | BLEU (putaran 4 → 5) |
|---|---:|---:|
| Tatoeba baru, 1.000 | 37 → 31 | 45,2 → 45,4 |
| Tatoeba lama, 500 | 11 → 10 | 34,4 → 34,6 |
| Berita GlobalVoices, 305 | 38 → 35 | 18,3 → 18,2 |
| Wikipedia, 500 | 118 → 111 | 19,7 → 19,6 |
| Berita ALT, 400 | 51 → 49 | 21,7 → 21,6 |

Pada data dev penurunannya jauh lebih besar (Tatoeba 14 → 2 dan 13 → 4, berita 38 → 22, Wikipedia 84 → 49), karena sebagian kata baru diambil dari data dev itu. Uji templat, 45 kalimat alami, skenario aplikasi, dan arah Inggris → Indonesia tidak berubah.

**Masih salah:** *Buku yang saya beli kemarin hilang* memburuk dari "is missing" menjadi "yesterday gone", *mencetak laporan* → "scored this report", *lo* belum dibakukan, dan bentuk jamak kata ulang berakhiran sering hilang (*rahasia-rahasiamu* → "your secret").

## 2. Menjalankan

Dari folder proyek:

```bash
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
streamlit run app_penerjemah.py    # aplikasi web di http://localhost:8501
python inferensi_batch.py data/uji_aplikasi_masukan.txt hasil/hasil_batch.tsv
```

Cara memasang di komputer lain ada di `README.md`.

Diuji dengan Python 3.14.10. Error awal "modelnya error" ternyata karena paket di `.venv` belum terpasang, bukan karena modelnya.

## 3. Cara kerja dan letak kode

Kalimat → tagger HMM trigram → parser PCFG/CYK → aturan transfer + kamus + IBM Model 1 + bigram → **hasil parsing**. Setelah itu ada dua jalur:

- **Jalur parsing:** kalimat berpola inti langsung memakai hasil parsing.
- **Jalur gabungan:** hasil parsing digabung dengan dua tabel frasa dan model bahasa trigram, lalu bentuk kata kerjanya diperbaiki.

| Berkas | Isi |
|---|---|
| `src/mt_core.py` | Praproses, tagger, PCFG, parser CYK, BLEU dan chrF |
| `src/mt_transfer.py` | Kamus, IBM Model 1, bigram, aturan transfer, `Translator` (jalur parsing) |
| `src/mt_frasa.py` | Tabel frasa, trigram, *decoder*, `VerbRepair`, `HybridTranslator` (model akhir) |
| `src/mt_gpu.py` | Pelatihan penjajaran kata di GPU (CuPy) atau CPU (NumPy) |
| `src/mt_enid.py` | Arah Inggris → Indonesia |
| `src/mt_eval.py` | Evaluasi terjemahan dan uji skenario |
| `app_penerjemah.py`, `inferensi_batch.py` | Aplikasi web dan baris perintah |
| `skrip/buat_data.py` | Data templat |
| `skrip/siapkan_uji_proposal.py` | Data uji utama proposal (200 pasang Tatoeba) dan lembar verifikasi |
| `skrip/siapkan_*.py` | Mengunduh dan membagi data |
| `skrip/siapkan_gkamus.py` | Mengunduh dan membersihkan gkamus-id-en |
| `skrip/setel_bobot.py` | Menyetel bobot tabel frasa pada data dev |
| `skrip/latih_enid.py`, `skrip/evaluasi_dua_arah.py` | Melatih arah Inggris → Indonesia dan mengukur kedua arah |
| `skrip/evaluasi_parser.py` | Mengukur parser pada seluruh 1.000 kalimat uji ICON (sekitar 3 menit dengan 6 proses) |
| `skrip/buat_kamus_besar.py` | Membuat `data/kamus_besar.tsv` dari WordNet Bahasa |
| `skrip/samakan_notebook.py` | Menyalin isi berkas ke sel `%%writefile` notebook |
| `Penerjemah_ID_EN_Probabilistic_Parsing.ipynb` | Melatih, mengevaluasi, dan menyimpan kedua model |

### Arah Inggris → Indonesia

Kalimat Inggris → HMM dan PCFG dari Penn Treebank → aturan transfer → kamus inti yang dibalik + IBM Model 1 + bigram Indonesia. Kata di luar kamus inti dicari di kamus besar WordNet. Arah ini **belum memakai tabel frasa**.

| Data (BLEU) | Model asli | Dilatih ulang dengan kamus putaran 3 (terpasang) |
|---|---:|---:|
| Templat, 200 kalimat | 82,7 | 81,2 |
| Tatoeba dev, 500 | 7,9 | 10,3 |
| Tatoeba dev kedua, 500 | 12,5 | 15,2 |
| Berita dev, 300 | 4,8 | 6,4 |
| Tatoeba uji lama, 500 | – | 10,7 |

Kamus besar **sengaja tidak dipakai untuk Indonesia → Inggris**. Pada data dev, kata tak dikenal berkurang tetapi BLEU sedikit turun (47,9 → 47,5 pada Tatoeba dev kedua, 14,7 → 14,3 pada berita).

## 4. Mengubah atau melatih ulang

> **Notebook menulis ulang berkas `.py`** dan `data/kamus_tambahan.tsv` lewat sel `%%writefile`. Setelah mengubah berkas itu, jalankan `python skrip/samakan_notebook.py`. Kalau tidak, perubahannya hilang saat notebook dijalankan.

1. Ubah kode atau kamus, lalu jalankan `python skrip/samakan_notebook.py`.
2. Jalankan notebook dari awal sampai akhir. Biasanya sekitar 9 menit dengan GPU; terakhir 14 menit, saat memori laptop hampir penuh dan GPU dua kali kehabisan memori lalu lanjut di CPU. Tutup aplikasi berat sebelum menjalankannya. Kedua model dan `hasil/hasil_batch.tsv` diperbarui otomatis.
3. Cek bagian "Ringkasan" di akhir notebook.

Catatan:

- **Penn Treebank:** NLTK bisa menolak berkas di `data/nltk_data` karena izinnya terbuka untuk akun lain. Notebook akan mengunduh ulang, jadi perlu internet. Alternatifnya, jalankan `chmod -R go-w data/nltk_data`.
- **Skrip data tidak perlu dijalankan** karena semua datanya sudah ada. `siapkan_tatoeba_lengkap.py` mengunduh ekspor terbaru, sehingga pembagian datanya bisa berubah dan skor lama tidak lagi sebanding.
- **`siapkan_formal.py`** memakai model untuk menyaring data. Data sekarang disaring dengan model putaran 2, jadi untuk mengulanginya persis:
  `python skrip/siapkan_formal.py data/asli/unduhan_formal arsip/versi_3/model/model_penerjemah.pkl`
- **`setel_bobot.py`** menimpa `data/bobot_frasa.json`. Bobot sekarang dihasilkan skrip percobaan dengan metode yang sama. `setel_bobot.py` sendiri baru diuji pada data kecil, jadi simpan salinan bobot lama sebelum menjalankannya.

## 5. Pekerjaan berikutnya

**Oleh anggota kelompok:**

Bab IV laporan ditulis oleh anggota kelompok dengan `docs/PANDUAN_BAB_IV.md`, yang berisi susunan subbab dan semua angkanya. Kalau model atau hasil evaluasi berubah, perbarui juga panduan itu.

1. **Selesai:** `penilaian/penilaian_manusia_50.csv`: 50 kalimat acak dari data uji proposal, dinilai tiga anggota (`r1`–`r3`) secara terpisah, skala 1–5. *Adequacy* = makna tersampaikan (bandingkan dengan kalimat Indonesia); *fluency* = kewajaran bahasa Inggris (baca terjemahannya saja). `penilaian_manusia_nyata_50.csv` (30 percakapan, 20 berita) bersifat tambahan, tidak diminta proposal; lembar ini **sudah terisi** per 28 Desember 2026.
2. **Selesai diisi:** `data/pembagian_verifikasi.csv`, 200 kalimat uji Tatoeba, 20 per anggota. Hasilnya 197 "ya" dan 3 "tidak" (P014, P043, P105). Koreksinya belum diterapkan ke `uji_proposal_200.tsv`; ini masih perlu diputuskan. Repo ini publik, jadi nama ditulis "Anggota 1" sampai "Anggota 10"; daftar namanya disimpan pemegang repo di `arsip/daftar_anggota.tsv` (tidak masuk git).
3. Periksa `data/kamus_tambahan.tsv`, termasuk entri putaran 5. Artinya ditulis oleh Claude dan belum diperiksa orang.

Kedua lembar utama itu sekarang memakai 200 pasang **Tatoeba**, sesuai proposal 3.3, 3.8, dan 3.9. Lembar yang sudah berisi tidak ditimpa saat notebook dijalankan ulang.

**Analisis yang diminta dan belum dikerjakan:** cek bias dengan distribusi normal, tabel parameter → skor, dan perbandingan algoritma pada data ber-*noise*.

**Pada model, berurutan:**

1. Pola "nomina + itu + predikat" di jalur gabungan: *"Tim itu hebat sekali"* → *"That team great once"*. Jalur parsing menanganinya lebih baik.
2. Kata bantu yang hilang: *"The book I bought yesterday been lost"*.
3. Terjemahan ensiklopedia: BLEU Wikipedia turun 1,5 poin di putaran 4 dan penyebabnya belum diketahui.
4. Kata isi yang hilang: *"Saya melihat tanda di sana"* → *"I saw the there"*. Perbaikan di putaran 3 belum terukur hasilnya.
5. Arah Inggris → Indonesia: kata bantu dan kata tanya masih sering salah (*"How many languages are spoken in Malta?"*). Tabel frasa seperti arah sebaliknya kemungkinan paling membantu.

## 6. Aturan evaluasi

- **Untuk menyetel:** ICON dev, semua berkas `data/dev*.tsv`, `uji_terjemahan_200`, dan skenario aplikasi.
- **Jangan dipakai menyetel:** `uji_proposal_200`, `uji_tatoeba_*`, `uji_berita_305`, `uji_wiki_500`, `uji_alt_400`, `uji_buta_300`, dan `uji_natural_45`.
- Hasil `uji_natural_45` sudah pernah dibaca satu per satu, dan salah satu prioritas putaran 3 berasal dari situ. Anggap set ini tidak lagi sepenuhnya netral.
- `uji_proposal_200` adalah bagian dari `uji_tatoeba_baru_1000`: diambil acak (seed 2026) dari 823 kalimat yang ≤ 15 kata, satu kalimat berakhir titik, tanpa ejaan tidak baku, dan tidak ganda. Jangan laporkan keduanya sebagai dua bukti terpisah. Kalimat perintah dan majemuk belum tersaring.
- Data uji Tatoeba, berita, dan Wikipedia sudah dinilai lebih dari sekali. Untuk klaim baru yang kuat, siapkan data uji baru.
- Baca berkas TSV dengan `csv.QUOTE_NONE`, karena ada kalimat yang mengandung tanda kutip.

## 7. Yang perlu ditulis jujur di laporan

- **Kenaikan BLEU terutama datang dari tabel frasa, bukan dari parsing.** Pada 1.000 kalimat uji baru, parsing saja mendapat 22,9 dan model akhir 45,4. Ini penting karena judul proyeknya *probabilistic parsing*.
- Pada 45 kalimat alami, parsing saja justru lebih baik: 78,7 lawan 72,3.
- Data uji utama berasal dari ekspor Tatoeba langsung, bukan versi SEACrowd seperti di proposal.
- Penyimpangan lain dari proposal: tabel frasa dan trigram Kneser-Ney, HMM trigram (proposal: bigram), arah Inggris → Indonesia, pembakuan ejaan, IDENTIC dan scikit-learn tidak dipakai.
- BLEU 97–99 hanya berlaku untuk kalimat templat yang mirip data latih.
- Skenario yang gagal adalah S03 (*He bought a new car*). Terjemahannya wajar tetapi berbeda dari jawaban harapan, dan jawaban harapannya sengaja tidak diubah.

## 8. Versi lama, git, dan penyimpanan

| Tag git | Salinan lokal | Isi | BLEU uji baru |
|---|---|---|---:|
| `versi-awal` | `arsip/versi_lama/` | Model awal | 8,6 |
| `putaran-1` | `arsip/versi_2/` | Hasil putaran 1 | 21,1 |
| `putaran-2` | `arsip/versi_3/` | Hasil putaran 2 | 42,3 |
| `putaran-3` | – | Hasil putaran 3, sebelum folder dirapikan | 45,1 |

- **Perhatikan penomorannya:** folder `versi_N` berisi hasil putaran sebelum N.
- Commit untuk versi lama dibuat belakangan dari folder arsip, jadi tanggal commit bukan tanggal pengerjaannya. Kode anggota kelompok ada di cabang `dua-arah`.
- **Model tidak masuk git.** Ukurannya 122 MB, melebihi batas 100 MB per berkas di GitHub, jadi dibagikan terpisah. Model versi lama hanya ada di `arsip/`, jangan dihapus kalau masih dibutuhkan.
- Hasil putaran 3 disimpan di `arsip/versi_4/` dan putaran 4 di `arsip/versi_5/` (lengkap dengan modelnya).
- Semua arsip bisa langsung dijalankan, misalnya `python arsip/versi_3/inferensi_batch.py masukan.txt`.
- `arsip/paket_teman_2026-12-27/` adalah paket asli dari anggota kelompok. Isinya sudah digabungkan.
- Model berformat pickle. Buka hanya berkas model dari sumber yang dipercaya.

## 9. Sumber data

ICON, sampel Penn Treebank (NLTK), gkamus-id-en (HuggingFace yudhaht/gkamus-id-en; **lisensi tidak dicantumkan**, jadi tidak dimasukkan ke git), WordNet Bahasa (OMW 1.4; lisensi di `data/LICENSE_wordnet_bahasa.txt`) dan Princeton WordNet 3.0, Tatoeba (CC BY 2.0 FR), GlobalVoices v2018q4 dan wikimedia v20230407 (CC BY-SA 4.0) melalui OPUS, serta Asian Language Treebank dari NICT (CC BY 4.0). Untuk OPUS, sitasi J. Tiedemann (2012), LREC.

## 10. Catatan perubahan dan temuan

**Aturan:** setiap kali mengubah kode, data, model, atau dokumen, tambahkan satu baris di sini: apa yang diubah dan apa yang ditemukan, termasuk hasil yang memburuk. Yang terbaru di atas.

| Tanggal | Perubahan | Temuan |
|---|---|---|
| 28 Des 2026 | `docs/TEKNIK_PENINGKATAN.md` dibuat: teknik tiap putaran dan pengaruhnya; model tidak berubah | Kenaikan BLEU yang jelas hanya di putaran 1–3 (8,6 → 45,1). Putaran 4–5 menurunkan kalimat dengan kata tak dikenal (465 → 255 → 236 dari 2.705), bukan menaikkan BLEU |
| 28 Des 2026 | Nilai di `penilaian_manusia_50.csv` dicek ulang; rekap di panduan dan `KEMAMPUAN_MODEL.md` diperbarui | *Adequacy* 4,41 → 4,49, *fluency* tetap 4,39. Kappa akhir 0,52–0,66 (*adequacy*) dan 0,67–0,80 (*fluency*). Penilai 1 mengubah 9 dari 11 kalimat yang diminta, ditambah P166 dan P169; Penilai 3 mengubah P192. Revisi ini harus disebut di laporan |
| 28 Des 2026 | `penilaian/penilaian_manusia_50.csv` (lembar wajib) diisi tiga penilai; rekapnya masuk `PANDUAN_BAB_IV.md` | *Adequacy* 4,41 dan *fluency* 4,39 (sementara). Penilai 2 dan 3 cukup sepakat (kappa 0,66), tetapi *adequacy* Penilai 1 hampir tidak sejalan dengan keduanya (−0,03 dan 0,12). Perlu dicek ulang: P013, P092, P114, P118, P128, P139, P195, P197, P198 (rendah padahal terjemahannya baik) serta P058 dan P189 (tinggi padahal maknanya rusak) |
| 28 Des 2026 | `penilaian/penilaian_manusia_nyata_50.csv` (lembar tambahan) diisi tiga penilai; lembar wajib masih kosong | *Adequacy* 4,43 dan *fluency* 4,31. Percakapan 4,51 / 4,48, berita 4,30 / 4,07. Kesepakatan rendah: kappa berbobot kuadrat 0,08–0,24 (*adequacy*) dan −0,03–0,21 (*fluency*). Beberapa nilai perlu dicek ulang penilainya, terutama UB274, UB243, UB024, dan UB203 |
| 27 Des 2026 | `docs/PANDUAN_BAB_IV.md` dibuat untuk penulis Bab IV; model dan data tidak berubah | Uji parser 1.000 kalimat dan metrik 200 kalimat uji dijalankan ulang, skornya sama. Kategori "salah struktur" bernilai 0 karena hanya dihitung bila semua katanya sama; kesalahan struktur yang nyata masuk "beda pilihan kata" (misalnya P090). P043 yang kalimatnya keliru ikut masuk lembar penilaian manusia |
| 27 Des 2026 | `data/pembagian_verifikasi.csv` diisi; data uji dan model tidak berubah | 197 dari 200 acuan benar (98,5%), 6 di antaranya diberi catatan. Tiga salah: P014 dan P105 pada acuan Inggris, P043 pada kalimat Indonesia (*menetapkan* → *menepati*). BLEU 46,0 (asli), 46,6 (ketiganya dikoreksi), 46,6 (ketiganya dibuang) |
| 27 Des 2026 | `skrip/evaluasi_parser.py` ditambahkan dan parser diuji pada seluruh 1.000 kalimat ICON (proposal 3.8); model tidak berubah | Label tagger: F1 78,8% (≤ 15 kata), **65,8%** (> 15 kata), 71,4% (semua). Label asli: 82,5%, 69,6%, 75,2%. Semua kalimat mendapat pohon. Hasil 608 kalimat pendek sama persis dengan notebook. Kalimat panjang bisa memakan 28 detik. Notebook masih memakai `UJI_PENUH = False`, jadi angka 1.000 kalimat hanya ada di skrip ini dan dokumen |
| 27 Des 2026 | `README.md` dan `KEMAMPUAN_MODEL.md` dilengkapi dengan lembar verifikasi serta metrik dan kategori kesalahan data uji proposal | Dari 200 kalimat: 54 sama persis, 142 beda pilihan kata, 4 mengandung kata tak dikenal. Waktu terlama 0,70 detik |
| 27 Des 2026 | Data uji utama diganti ke 200 pasang Tatoeba (`data/uji_proposal_200.tsv`); lembar verifikasi dan `penilaian_manusia_50.csv` dibuat ulang dari situ; notebook dijalankan penuh (9 menit) | BLEU kata per kata 3,8, parsing saja 21,7, model akhir 46,0. Skor data uji lain tidak berubah. GPU kembali kehabisan memori lalu lanjut di CPU |
| 27 Des 2026 | `buat_data.py` tidak lagi menulis `pembagian_verifikasi.csv`; tugasnya pindah ke `siapkan_uji_proposal.py` | Sebelumnya isian anggota akan terhapus setiap kali notebook dijalankan. Sekarang lembar yang sudah berisi dibiarkan (sudah diuji) |
| 27 Des 2026 | `KEMAMPUAN_MODEL.md` diperbarui ke putaran 5; semua contohnya dijalankan ulang | Dari 28 contoh, 26 tetap, satu membaik sebagian (*Gue nggak ngerti maksud lo*), satu memburuk (*Buku yang saya beli kemarin hilang*) |
| 27 Des 2026 | Notebook dijalankan penuh dan model putaran 5 dipasang | Kata tak dikenal di data uji berkurang, BLEU praktis tetap. GPU kehabisan memori dua kali lalu lanjut di CPU; total 14 menit |
| 27 Des 2026 | 340 entri kamus, 107 ejaan tidak baku, dan pemisahan kata ulang berakhiran | Banyak arti gkamus keliru dan lolos tanpa peringatan (*salat* → "salad", *kecap* → "word"). Kata gkamus lain belum diperiksa |
| 27 Des 2026 | Bagian 3.1 "Karakter dataset" ditambahkan ke notebook | 55% jenis kata di data latih hanya muncul sekali; 12% kalimat Tatoeba punya lebih dari satu terjemahan; 33% kalimat berita latih lebih dari 15 kata |
| 27 Des 2026 | Proposal dicocokkan dengan proyek (tanpa mengubah berkas) | Penilaian manusia wajib, tetapi lembar templat dan verifikasi tidak memakai Tatoeba seperti di proposal |
