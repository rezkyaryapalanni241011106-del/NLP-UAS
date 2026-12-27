# -*- coding: utf-8 -*-
"""
inferensi_batch.py -- inferensi dari baris perintah (tanpa antarmuka web).

  python inferensi_batch.py masukan.txt keluaran.tsv [model/model_penerjemah.pkl]

masukan.txt : satu kalimat bahasa Indonesia per baris
keluaran.tsv: kolom  indonesia | inggris | label_kelas_kata | kala | waktu_ms | peringatan
Tanpa argumen, program membaca kalimat dari STDIN dan menulis hasil ke layar.
"""
import csv
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))


def main(argv):
    model_path = argv[3] if len(argv) > 3 else os.path.join(HERE, "model", "model_penerjemah.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    lines = open(argv[1], encoding="utf-8").read().splitlines() if len(argv) > 1 else sys.stdin.read().splitlines()
    out = open(argv[2], "w", encoding="utf-8", newline="") if len(argv) > 2 else sys.stdout
    w = csv.writer(out, delimiter="\t")
    w.writerow(["indonesia", "inggris", "label_kelas_kata", "kala", "waktu_ms", "peringatan"])
    for line in lines:
        if not line.strip():
            continue
        r = model.translate(line)
        w.writerow([line, r["english"], " ".join(r["tags"]), r.get("tense") or "", "%.1f" % r["ms"],
                    " | ".join(r["warnings"])])
    if out is not sys.stdout:
        out.close()


if __name__ == "__main__":
    main(sys.argv)
