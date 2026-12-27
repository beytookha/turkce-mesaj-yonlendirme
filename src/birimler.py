"""77 niyetlik etiketi destek birimine çevirir."""

from __future__ import annotations

import csv
from pathlib import Path

ESLEME_DOSYASI = Path(__file__).resolve().parents[1] / "data" / "birimler.csv"


def esleme_oku(yol: Path = ESLEME_DOSYASI) -> dict[int, str]:
    """Etiket numarası -> birim adı."""
    with yol.open(encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    esleme = {int(s["label"]): s["birim"] for s in satirlar}
    if len(esleme) != len(satirlar):
        raise ValueError("Eşleme dosyasında aynı etiket birden fazla kez geçiyor")
    return esleme
