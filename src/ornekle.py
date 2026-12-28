"""Etiketlenecek gerçek yorumları sabit tohumla seçer.

Repoya yalnızca yorum numaraları yazılır (data/etiket/); metin yazılmaz.

Kullanım (önce python src/indir.py):
    python src/ornekle.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from indir import VARSAYILAN_KLASOR
from kontrol import sadelestir

KLASOR = Path(__file__).resolve().parents[1] / "data" / "etiket"
TOHUM = 42
TEST_SAYISI, EGITIM_SAYISI, PARCA = 300, 600, 50


def aday_havuzu(yorumlar: pd.DataFrame) -> pd.DataFrame:
    """1-2 yıldızlı, en az 8 kelimelik ve metni tekrar etmeyen yorumlar."""
    y = yorumlar.dropna(subset=["review_id", "content"])
    y = y[(y.score <= 2) & (y.content.str.split().str.len() >= 8)].sort_values("review_id")
    return y[~y.content.map(sadelestir).duplicated()]


def sec(havuz: pd.DataFrame, test_sayisi: int = TEST_SAYISI, egitim_sayisi: int = EGITIM_SAYISI):
    """Birbiriyle kesişmeyen test ve eğitim örneklemleri döndürür."""
    karisik = havuz.sample(test_sayisi + egitim_sayisi, random_state=TOHUM)
    return karisik.iloc[:test_sayisi], karisik.iloc[test_sayisi:]


def numaralari_yaz(ornek: pd.DataFrame, yol: Path) -> None:
    pd.DataFrame(
        {"parca": [i // PARCA + 1 for i in range(len(ornek))], "review_id": ornek.review_id.to_numpy()}
    ).to_csv(yol, index=False, lineterminator="\n")


def main() -> int:
    yorumlar = pd.read_csv(VARSAYILAN_KLASOR / "banka_yorumlari.csv")
    havuz = aday_havuzu(yorumlar)
    test, egitim = sec(havuz)
    KLASOR.mkdir(parents=True, exist_ok=True)
    numaralari_yaz(test, KLASOR / "test_ornegi.csv")
    numaralari_yaz(egitim, KLASOR / "egitim_ornegi.csv")
    print(f"havuz {len(havuz)}, test {len(test)}, eğitim {len(egitim)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
