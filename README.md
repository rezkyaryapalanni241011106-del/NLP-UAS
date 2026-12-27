# Penerjemah Indonesia ↔ Inggris

Mesin penerjemah berbasis *probabilistic parsing* (HMM, PCFG + CYK, aturan transfer) yang digabung dengan tabel frasa statistik, tanpa *deep learning*. Proyek mata kuliah Natural Language Processing.

## Menjalankan

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate   fish: source .venv/bin/activate.fish
pip install -r requirements.txt
```

Model tidak ikut di git karena ukurannya 119 MB. Salin `model_penerjemah.pkl` dari anggota kelompok ke folder `model/`, lalu:

```bash
python skrip/latih_enid.py         # membuat model Inggris → Indonesia, beberapa detik
streamlit run app_penerjemah.py    # http://localhost:8501
python inferensi_batch.py data/uji_aplikasi_masukan.txt hasil/hasil_batch.tsv
```

Tidak punya berkas modelnya? Jalankan notebook dari awal sampai akhir (sekitar 13 menit). Kedua model dibuat otomatis.

## Isi folder

| Lokasi | Isi |
|---|---|
| `app_penerjemah.py` | Aplikasi web |
| `inferensi_batch.py` | Penerjemahan berkas dari terminal (Indonesia → Inggris) |
| `Penerjemah_ID_EN_Probabilistic_Parsing.ipynb` | Pelatihan, evaluasi, dan penyimpanan model |
| `src/` | Modul inti (`mt_*.py`) |
| `skrip/` | Pembuat data, pelatihan EN → ID, evaluasi, dan alat bantu |
| `data/` | Kamus, data latih, dev, dan uji |
| `model/` | Berkas model (tidak masuk git) |
| `penilaian/` | Lembar penilaian manusia yang perlu diisi |
| `hasil/` | Keluaran inferensi batch |
| `docs/` | [Handoff](docs/HANDOFF.md), [kemampuan model](docs/KEMAMPUAN_MODEL.md), [catatan perbaikan](docs/PERBAIKAN_MODEL.md) |
| `arsip/` | Salinan versi lama, hanya di komputer pemilik (tidak masuk git) |

## Sebelum mengubah kode

Notebook menulis ulang berkas `.py`. Setiap selesai mengubah `.py` atau `data/kamus_tambahan.tsv`, jalankan:

```bash
python skrip/samakan_notebook.py
```

## Git seperlunya

```bash
git status                         # apa saja yang berubah
git add -A
git commit -m "Tulis apa yang diubah"
git log --oneline --graph          # riwayat
git diff putaran-2 putaran-3 --stat   # beda antarversi
```

Versi yang ditandai: `versi-awal`, `putaran-1`, `putaran-2`, `putaran-3`.

**Anggota yang tidak memakai git:** minta salinan terbaru sebelum mulai, lalu kirim hanya berkas yang diubah beserta catatan singkat. Pemegang git menyalinnya ke folder proyek, memeriksa `git diff`, lalu melakukan commit.
