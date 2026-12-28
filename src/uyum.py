"""İki etiketleyicinin ne kadar uyuştuğunu ölçer (Cohen kappa).

Kullanım:
    python src/uyum.py birinci.csv ikinci.csv     # sütunlar: review_id, birim
"""

from __future__ import annotations

import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def uyum(birinci: pd.DataFrame, ikinci: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Özet sayıları ve ayrışılan satırları döndürür."""
    for tablo in (birinci, ikinci):
        if tablo.review_id.duplicated().any() or tablo.birim.isna().any():
            raise ValueError("Her yorum bir kez ve etiketli olmalı")
    ortak = birinci.merge(ikinci, on="review_id", suffixes=("_1", "_2"))
    if not len(ortak) == len(birinci) == len(ikinci):
        raise ValueError("İki dosyadaki yorumlar aynı değil")
    ozet = {
        "yorum": len(ortak),
        "ayni_etiket_orani": round(float((ortak.birim_1 == ortak.birim_2).mean()), 4),
        "kappa": round(float(cohen_kappa_score(ortak.birim_1, ortak.birim_2)), 4),
    }
    return ozet, ortak[ortak.birim_1 != ortak.birim_2]


def main() -> int:
    ozet, ayrisan = uyum(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]))
    print(ozet)
    print(ayrisan.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
