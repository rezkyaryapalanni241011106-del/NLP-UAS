# Handoff: Penerjemah Indonesia ↔ Inggris

Per 27 Desember 2026. Dokumen ini untuk siapa pun yang melanjutkan proyek.

## 1. Kondisi sekarang

- Aplikasi, model, notebook, dan inferensi batch berjalan. Versi terpasang adalah **putaran 3**, ditambah arah Inggris → Indonesia dan web dua arah buatan anggota kelompok.
- Notebook terakhir dijalankan penuh: 53 sel kode, 0 error. Skornya bisa bergeser sekitar 0,1 poin antarproses latih; model yang terpasang adalah model putaran 3 semula, sesuai angka di dokumen ini.
- **Yang menunggu orang:** penilaian manusia dan verifikasi data uji belum diisi (bagian 5).

| Ukuran utama | Hasil |
|---|---:|
| BLEU Tatoeba (percakapan), 1.000 kalimat uji baru | 45,1 |
| BLEU Tatoeba, 500 kalimat uji lama | 34,2 |
| BLEU berita ALT, 400 kalimat (sumbernya tidak pernah dilatih) | 21,6 |
| BLEU kalimat alami buatan tangan, 45 kalimat | 70,0 |
| Akurasi POS tagger / F1 parser | 93,29% / 78,8% |
| Skenario aplikasi / uji antarmuka | 33 dari 35 / 11 dari 11 |

Rincian kemampuan ada di `KEMAMPUAN_MODEL.md`. Riwayat perubahan dan percobaan yang gagal ada di `PERBAIKAN_MODEL.md`.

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
| `src/mt_enid.py` | Arah Inggris → Indonesia |
| `src/mt_eval.py` | Evaluasi terjemahan dan uji skenario |
| `app_penerjemah.py`, `inferensi_batch.py` | Aplikasi web dan baris perintah |
| `skrip/buat_data.py` | Data templat |
| `skrip/siapkan_*.py` | Mengunduh dan membagi data |
| `skrip/setel_bobot.py` | Menyetel bobot tabel frasa pada data dev |
| `skrip/latih_enid.py`, `skrip/evaluasi_dua_arah.py` | Melatih arah Inggris → Indonesia dan mengukur kedua arah |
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
2. Jalankan notebook dari awal sampai akhir. Terakhir butuh sekitar 13 menit. Kedua model dan `hasil/hasil_batch.tsv` diperbarui otomatis.
3. Cek bagian "Ringkasan" di akhir notebook.

Catatan:

- **Penn Treebank:** NLTK bisa menolak berkas di `data/nltk_data` karena izinnya terbuka untuk akun lain. Notebook akan mengunduh ulang, jadi perlu internet. Alternatifnya, jalankan `chmod -R go-w data/nltk_data`.
- **Skrip data tidak perlu dijalankan** karena semua datanya sudah ada. `siapkan_tatoeba_lengkap.py` mengunduh ekspor terbaru, sehingga pembagian datanya bisa berubah dan skor lama tidak lagi sebanding.
- **`siapkan_formal.py`** memakai model untuk menyaring data. Data sekarang disaring dengan model putaran 2, jadi untuk mengulanginya persis:
  `python skrip/siapkan_formal.py data/asli/unduhan_formal arsip/versi_3/model/model_penerjemah.pkl`
- **`setel_bobot.py`** menimpa `data/bobot_frasa.json`. Bobot sekarang dihasilkan skrip percobaan dengan metode yang sama. `setel_bobot.py` sendiri baru diuji pada data kecil, jadi simpan salinan bobot lama sebelum menjalankannya.

## 5. Pekerjaan berikutnya

**Oleh anggota kelompok:**

1. Isi `penilaian/penilaian_manusia_50.csv` (kalimat templat, sesuai proposal) dan `penilaian/penilaian_manusia_nyata_50.csv` (30 kalimat percakapan, 20 kalimat berita). Lembar yang sudah berisi nilai tidak akan ditimpa notebook.
2. Isi `data/pembagian_verifikasi.csv`, yaitu verifikasi 200 kalimat uji. Repo ini publik, jadi nama ditulis "Anggota 1" sampai "Anggota 10"; daftar namanya disimpan pemegang repo di `arsip/daftar_anggota.tsv` (tidak masuk git).
3. Periksa `data/kamus_tambahan.tsv`. Artinya ditulis oleh Claude dan belum diperiksa orang.

**Pada model, berurutan:**

1. Pola "nomina + itu + predikat" di jalur gabungan: *"Tim itu hebat sekali"* → *"That team great once"*. Jalur parsing menanganinya lebih baik.
2. Kata bantu yang hilang: *"The book I bought yesterday been lost"*.
3. Kosakata berita, misalnya "meresmikan" dan "skripsi".
4. Kata isi yang hilang: *"Saya melihat tanda di sana"* → *"I saw the there"*. Perbaikan di putaran 3 belum terukur hasilnya.
5. Arah Inggris → Indonesia: kata bantu dan kata tanya masih sering salah (*"How many languages are spoken in Malta?"*). Tabel frasa seperti arah sebaliknya kemungkinan paling membantu.

## 6. Aturan evaluasi

- **Untuk menyetel:** ICON dev, semua berkas `data/dev*.tsv`, `uji_terjemahan_200`, dan skenario aplikasi.
- **Jangan dipakai menyetel:** `uji_tatoeba_*`, `uji_berita_305`, `uji_wiki_500`, `uji_alt_400`, `uji_buta_300`, dan `uji_natural_45`.
- Hasil `uji_natural_45` sudah pernah dibaca satu per satu, dan salah satu prioritas putaran 3 berasal dari situ. Anggap set ini tidak lagi sepenuhnya netral.
- Data uji Tatoeba, berita, dan Wikipedia sudah dinilai lebih dari sekali. Untuk klaim baru yang kuat, siapkan data uji baru.
- Baca berkas TSV dengan `csv.QUOTE_NONE`, karena ada kalimat yang mengandung tanda kutip.

## 7. Yang perlu ditulis jujur di laporan

- **Kenaikan BLEU terutama datang dari tabel frasa, bukan dari parsing.** Pada 1.000 kalimat uji baru, parsing saja mendapat 22,0 dan model akhir 45,1. Ini penting karena judul proyeknya *probabilistic parsing*.
- Pada 45 kalimat alami, parsing saja justru lebih baik: 78,7 lawan 70,0.
- BLEU 97–99 hanya berlaku untuk kalimat templat yang mirip data latih.
- Dua skenario yang gagal adalah S03 (*He bought a new car*) dan S05 (*The child plays ball*). Terjemahannya wajar tetapi berbeda dari jawaban harapan, dan jawaban harapannya sengaja tidak diubah.

## 8. Versi lama, git, dan penyimpanan

| Tag git | Salinan lokal | Isi | BLEU uji baru |
|---|---|---|---:|
| `versi-awal` | `arsip/versi_lama/` | Model awal | 8,6 |
| `putaran-1` | `arsip/versi_2/` | Hasil putaran 1 | 21,1 |
| `putaran-2` | `arsip/versi_3/` | Hasil putaran 2 | 42,3 |
| `putaran-3` | – | Hasil putaran 3, sebelum folder dirapikan | 45,1 |

- **Perhatikan penomorannya:** folder `versi_N` berisi hasil putaran sebelum N.
- Commit untuk versi lama dibuat belakangan dari folder arsip, jadi tanggal commit bukan tanggal pengerjaannya. Kode anggota kelompok ada di cabang `dua-arah`.
- **Model tidak masuk git.** Ukurannya 119 MB, melebihi batas 100 MB per berkas di GitHub, jadi dibagikan terpisah. Model versi lama hanya ada di `arsip/`, jangan dihapus kalau masih dibutuhkan.
- Ketiga arsip bisa langsung dijalankan, misalnya `python arsip/versi_3/inferensi_batch.py masukan.txt`.
- `arsip/paket_teman_2026-12-27/` adalah paket asli dari anggota kelompok. Isinya sudah digabungkan.
- Model berformat pickle. Buka hanya berkas model dari sumber yang dipercaya.

## 9. Sumber data

ICON, sampel Penn Treebank (NLTK), WordNet Bahasa (OMW 1.4; lisensi di `data/LICENSE_wordnet_bahasa.txt`) dan Princeton WordNet 3.0, Tatoeba (CC BY 2.0 FR), GlobalVoices v2018q4 dan wikimedia v20230407 (CC BY-SA 4.0) melalui OPUS, serta Asian Language Treebank dari NICT (CC BY 4.0). Untuk OPUS, sitasi J. Tiedemann (2012), LREC.
