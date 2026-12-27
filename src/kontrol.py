"""Eğitim ve test verisinde tekrar, çelişki ve sızıntı kontrolü yapar.

Kullanım (önce python src/indir.py):
    python src/kontrol.py
"""

from __future__ import annotations

import re
import sys

import pandas as pd

from birimler import esleme_oku
from indir import VARSAYILAN_KLASOR


def sadelestir(metin: str) -> str:
    """Büyük/küçük harf ve noktalama farkını yok sayar (Türkçe I/İ dahil)."""
    metin = metin.replace("İ", "i").replace("I", "ı").lower()
    return " ".join(re.findall(r"\w+", metin))


def rapor(egitim: pd.DataFrame, test: pd.DataFrame, esleme: dict[int, str]) -> dict[str, int]:
    bilinmeyen = (set(egitim.label) | set(test.label)) - set(esleme)
    if bilinmeyen:
        raise ValueError(f"Birimi tanımlanmamış etiketler: {sorted(bilinmeyen)}")

    sade_egitim = egitim.text.map(sadelestir)
    sade_test = test.text.map(sadelestir)
    gruplar = egitim.assign(sade=sade_egitim, birim=egitim.label.map(esleme)).groupby("sade")
    return {
        "egitim_satir": len(egitim),
        "test_satir": len(test),
        "egitim_tekrar_metin": int(sade_egitim.duplicated().sum()),
        "egitim_niyet_celiskisi": int((gruplar.label.nunique() > 1).sum()),
        "egitim_birim_celiskisi": int((gruplar.birim.nunique() > 1).sum()),
        "testte_egitimden_metin": int(sade_test.isin(set(sade_egitim)).sum()),
        "testte_egitimden_ingilizce_kaynak": int(test.text_en.map(sadelestir).isin(set(egitim.text_en.map(sadelestir))).sum()),
        "egitim_soru_grubu": int(egitim.src_idx.nunique()),
    }


def main() -> int:
    egitim = pd.read_parquet(VARSAYILAN_KLASOR / "banking77_tr_egitim.parquet")
    test = pd.read_parquet(VARSAYILAN_KLASOR / "banking77_tr_test.parquet")
    esleme = esleme_oku()
    for ad, deger in rapor(egitim, test, esleme).items():
        print(f"{ad:36} {deger}")
    print()
    sayilar = pd.DataFrame({"egitim": egitim.label.map(esleme).value_counts(), "test": test.label.map(esleme).value_counts()})
    print(sayilar.sort_values("egitim", ascending=False).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
