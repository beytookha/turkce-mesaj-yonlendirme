"""Tek bir mesaj için karar: birime yönlendir ya da insana bırak.

Model ve eşik, esik.py'de ölçülenle aynıdır.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from gercek import BELIRSIZ, ETIKET, KOK, ceviri_verisi, egit_birlikte, gercek_veri


@dataclass(frozen=True)
class Karar:
    otomatik: bool
    tahmin: str
    fark: float
    esik: float
    siralama: list[tuple[str, float]]  # en yüksek skorlu üç birim


def ayarlar() -> tuple[int, float]:
    """Gerçek yorum ağırlığı ve eşik; ölçüm sonuçlarından okunur, elle yazılmaz."""
    gercek = json.loads((KOK / "sonuclar" / "gercek_basit.json").read_text(encoding="utf-8"))
    esik = json.loads((KOK / "sonuclar" / "esik.json").read_text(encoding="utf-8"))
    return gercek["secilen_agirlik"], esik["hedefler"][f"{esik['ana_hedef']:.2f}"]["esik"]


def model_hazirla():
    agirlik, esik = ayarlar()
    model = egit_birlikte(ceviri_verisi(), gercek_veri(ETIKET / "egitim_etiket.csv"), agirlik)
    return model, esik


def karar_ver(model, mesaj: str, esik: float) -> Karar:
    skor = model.decision_function([mesaj])[0]
    sira = np.argsort(skor)[::-1][:3]
    siralama = [(str(model.classes_[i]), float(skor[i])) for i in sira]
    tahmin, fark = siralama[0][0], siralama[0][1] - siralama[1][1]
    return Karar(tahmin != BELIRSIZ and fark >= esik, tahmin, fark, esik, siralama)
