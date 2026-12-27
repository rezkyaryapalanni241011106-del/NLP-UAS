"""Menyalin isi berkas proyek ke sel %%writefile di notebook.

Notebook menulis ulang berkas-berkas itu saat dijalankan. Jalankan skrip ini setiap selesai mengubah
berkas .py atau data/kamus_tambahan.tsv, supaya perubahannya tidak hilang.

  python skrip/samakan_notebook.py          salin berkas -> notebook
  python skrip/samakan_notebook.py --cek    hanya memeriksa; kode keluar 1 bila ada yang berbeda
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(ROOT, "Penerjemah_ID_EN_Probabilistic_Parsing.ipynb")


def main(cek):
    with open(NOTEBOOK, encoding="utf-8") as f:
        nb = json.load(f)
    beda = []
    for sel in nb["cells"]:
        kepala, _, isi = "".join(sel["source"]).partition("\n")
        if not kepala.startswith("%%writefile "):
            continue
        nama = kepala.split(None, 1)[1].strip()
        with open(os.path.join(ROOT, nama), encoding="utf-8") as f:
            baru = f.read().rstrip("\n")
        if isi.rstrip("\n") != baru:
            beda.append(nama)
            sel["source"] = (kepala + "\n" + baru).splitlines(keepends=True)
    if beda and not cek:
        with open(NOTEBOOK, "w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
            f.write("\n")
    print(("BERBEDA: " if cek else "disalin: ") + ", ".join(beda) if beda else "notebook sudah sama dengan berkas proyek")
    return 1 if beda and cek else 0


if __name__ == "__main__":
    sys.exit(main("--cek" in sys.argv[1:]))
