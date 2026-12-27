"""Ham veriyi indirir, özet değerlerini doğrular ve data/raw/ altına yazar.

Kullanım:
    python src/indir.py
"""

from __future__ import annotations

import csv
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

VARSAYILAN_KLASOR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Veri seti sonradan değişse de aynı sonucu almak için sürüm sabitlenir.
HF_SURUM = "de3e7c98dbcec4af93823154d1117e20bde14bab"
HF_KOK = f"https://huggingface.co/datasets/yeniguno/banking77-tr-expanded/resolve/{HF_SURUM}/data"
ZENODO = "https://zenodo.org/api/records/16947563/files/reviews_all_banks.csv/content"

# Yorum dosyasından yalnızca bu sütunlar saklanır.
# Kullanıcı adı ve profil fotoğrafı bağlantısı diske kalıcı olarak yazılmaz.
YORUM_SUTUNLARI = ("review_id", "bank_name", "score", "content", "at_utc")


@dataclass(frozen=True)
class Kaynak:
    ad: str
    url: str
    algoritma: str
    ozet: str
    sutunlar: tuple[str, ...] | None = None


KAYNAKLAR = (
    Kaynak(
        "banking77_tr_egitim.parquet",
        f"{HF_KOK}/train-00000-of-00001.parquet",
        "sha256",
        "1c4c3290b676e7bcde5faee4b5f81321c0dc8f72cc37fa906ff3de2498c6d0a7",
    ),
    Kaynak(
        "banking77_tr_test.parquet",
        f"{HF_KOK}/test-00000-of-00001.parquet",
        "sha256",
        "1960efa251c754decb874c0e50d9df23bb56b074da3cc19e9399f3b13668ba5e",
    ),
    Kaynak(
        "banka_yorumlari.csv",
        ZENODO,
        "md5",
        "57ca939e911f930431306980084496bb",
        sutunlar=YORUM_SUTUNLARI,
    ),
)


def dosya_ozeti(yol: Path, algoritma: str) -> str:
    with yol.open("rb") as f:
        return hashlib.file_digest(f, algoritma).hexdigest()


def sutunlari_sec(giris: Path, cikis: Path, sutunlar: tuple[str, ...]) -> None:
    with giris.open(encoding="utf-8-sig", newline="") as g, cikis.open("w", encoding="utf-8", newline="") as c:
        okuyucu = csv.DictReader(g)
        eksik = set(sutunlar) - set(okuyucu.fieldnames or ())
        if eksik:
            raise ValueError(f"Beklenen sütunlar yok: {sorted(eksik)}")
        yazici = csv.DictWriter(c, fieldnames=sutunlar, extrasaction="ignore")
        yazici.writeheader()
        yazici.writerows(okuyucu)


def indir(kaynak: Kaynak, klasor: Path) -> Path:
    """Dosyayı indirir. Daha önce indirildiyse yeniden indirmez."""
    hedef = klasor / kaynak.ad
    if hedef.exists():
        # Sütunları seçilmiş dosyanın özeti kaynaktakinden farklıdır; varlığı yeterli sayılır.
        if kaynak.sutunlar or dosya_ozeti(hedef, kaynak.algoritma) == kaynak.ozet:
            return hedef

    klasor.mkdir(parents=True, exist_ok=True)
    gecici = klasor / (kaynak.ad + ".indiriliyor")
    secilmis = klasor / (kaynak.ad + ".hazirlaniyor")
    try:
        urllib.request.urlretrieve(kaynak.url, gecici)
        gelen = dosya_ozeti(gecici, kaynak.algoritma)
        if gelen != kaynak.ozet:
            raise ValueError(f"{kaynak.ad}: özet değeri tutmuyor (beklenen {kaynak.ozet}, gelen {gelen})")
        if kaynak.sutunlar:
            sutunlari_sec(gecici, secilmis, kaynak.sutunlar)
            secilmis.replace(hedef)
        else:
            gecici.replace(hedef)
    finally:
        gecici.unlink(missing_ok=True)
        secilmis.unlink(missing_ok=True)
    return hedef


def main() -> int:
    for kaynak in KAYNAKLAR:
        print(f"{kaynak.ad} ...", flush=True)
        yol = indir(kaynak, VARSAYILAN_KLASOR)
        print(f"  hazır: {yol} ({yol.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
