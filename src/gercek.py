"""Modelleri gerçek uygulama yorumlarında sınar.

Üç eğitim düzeni karşılaştırılır: yalnızca çeviri veri, yalnızca 600 gerçek yorum, ikisi birlikte.

Kullanım (önce python src/indir.py):
    python src/gercek.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from birimler import esleme_oku
from egit import TOHUM
from indir import VARSAYILAN_KLASOR
from model import model_kur

KOK = Path(__file__).resolve().parents[1]
ETIKET = KOK / "data" / "etiket"
BELIRSIZ = "Belirsiz veya kapsam dışı"
AGIRLIKLAR = (1, 5, 10)


def ceviri_verisi() -> pd.DataFrame:
    """Banking77-TR eğitim verisi, birim etiketleriyle."""
    veri = pd.read_parquet(VARSAYILAN_KLASOR / "banking77_tr_egitim.parquet")
    return pd.DataFrame({"text": veri.text, "birim": veri.label.map(esleme_oku())})


def gercek_veri(etiket_dosyasi: Path, yorum_dosyasi: Path = VARSAYILAN_KLASOR / "banka_yorumlari.csv") -> pd.DataFrame:
    """Etiket dosyasındaki yorum numaralarına metinleri ekler."""
    etiket = pd.read_csv(etiket_dosyasi)
    yorum = pd.read_csv(yorum_dosyasi, usecols=["review_id", "content"])
    yorum = yorum.dropna().drop_duplicates("review_id")
    veri = etiket.merge(yorum, on="review_id", how="left", validate="1:1")
    if veri.content.isna().any():
        raise ValueError("Bazı etiketli yorumların metni bulunamadı; python src/indir.py çalıştırıldı mı?")
    return veri.rename(columns={"content": "text"})


def birlestir(ceviri: pd.DataFrame, gercek: pd.DataFrame, agirlik: int):
    """Eğitim tablosu ve satır ağırlıkları: gerçek yorumlar `agirlik` kat sayılır."""
    tablo = pd.concat([ceviri[["text", "birim"]], gercek[["text", "birim"]]], ignore_index=True)
    agirliklar = np.r_[np.ones(len(ceviri)), np.full(len(gercek), agirlik)]
    return tablo, agirliklar


def egit_birlikte(ceviri, gercek, agirlik):
    tablo, agirliklar = birlestir(ceviri, gercek, agirlik)
    return model_kur().fit(tablo.text, tablo.birim, linearsvc__sample_weight=agirliklar)


def agirlik_sec(ceviri: pd.DataFrame, gercek: pd.DataFrame) -> tuple[int, dict[int, float]]:
    """Ağırlığı yalnızca 600 eğitim yorumunda, 5 parçalı doğrulamayla seçer. Teste bakılmaz."""
    skorlar = {}
    for agirlik in AGIRLIKLAR:
        tahmin = pd.Series(index=gercek.index, dtype=object)
        for ic, dis in StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(gercek.text, gercek.birim):
            model = egit_birlikte(ceviri, gercek.iloc[ic], agirlik)
            tahmin.iloc[dis] = model.predict(gercek.text.iloc[dis])
        skorlar[agirlik] = round(float(accuracy_score(gercek.birim, tahmin)), 4)
    return max(skorlar, key=skorlar.get), skorlar


def olc(gercek_etiket: pd.Series, tahmin) -> dict:
    tahmin = pd.Series(np.asarray(tahmin), index=gercek_etiket.index)
    var_olan = sorted(set(gercek_etiket))  # makro F1 yalnızca bu kümede örneği olan sınıflar üzerinden
    belli = gercek_etiket != BELIRSIZ
    return {
        "yorum": len(gercek_etiket),
        "dogruluk": round(float(accuracy_score(gercek_etiket, tahmin)), 4),
        "makro_f1": round(float(f1_score(gercek_etiket, tahmin, labels=var_olan, average="macro", zero_division=0)), 4),
        "agirlikli_f1": round(float(f1_score(gercek_etiket, tahmin, labels=var_olan, average="weighted", zero_division=0)), 4),
        "dogruluk_belirsiz_haric": round(float(accuracy_score(gercek_etiket[belli], tahmin[belli])), 4),
    }


def dogruluk_araligi(gercek_etiket: pd.Series, tahmin, tekrar: int = 2000) -> list[float]:
    """Doğruluk için yeniden örneklemeyle %95 aralık."""
    dogru = (gercek_etiket.to_numpy() == np.asarray(tahmin)).astype(float)
    rng = np.random.default_rng(TOHUM)
    ornekler = rng.choice(dogru, size=(tekrar, len(dogru))).mean(axis=1)
    return [round(float(x), 4) for x in np.percentile(ornekler, [2.5, 97.5])]


def raporla(test: pd.DataFrame, tahminler: dict[str, np.ndarray]) -> dict:
    insan = test.etiketleyen == "insan"
    sonuc = {}
    for ad, tahmin in tahminler.items():
        tahmin = pd.Series(np.asarray(tahmin), index=test.index)
        sonuc[ad] = {
            "insan_100": olc(test.birim[insan], tahmin[insan]) | {"dogruluk_95": dogruluk_araligi(test.birim[insan], tahmin[insan])},
            "yapay_zeka_200": olc(test.birim[~insan], tahmin[~insan]),
        }
    return sonuc


def main() -> int:
    ceviri = ceviri_verisi()
    egitim = gercek_veri(ETIKET / "egitim_etiket.csv")
    test = gercek_veri(ETIKET / "test_etiket.csv")
    if set(egitim.review_id) & set(test.review_id):
        raise ValueError("Eğitim ve test yorumları kesişiyor")

    agirlik, agirlik_skorlari = agirlik_sec(ceviri, egitim)
    en_sik = egitim.birim.mode()[0]
    tahminler = {
        "hep_en_sik_birim": np.full(len(test), en_sik),
        "yalniz_ceviri": model_kur().fit(ceviri.text, ceviri.birim).predict(test.text),
        "yalniz_gercek_600": model_kur().fit(egitim.text, egitim.birim).predict(test.text),
        "ceviri_ve_gercek": egit_birlikte(ceviri, egitim, agirlik).predict(test.text),
    }
    sonuc = {
        "secilen_agirlik": agirlik,
        "agirlik_dogrulama_dogrulugu": agirlik_skorlari,
        "egitim_birim_sayilari": egitim.birim.value_counts().to_dict(),
        "modeller": raporla(test, tahminler),
    }
    (KOK / "sonuclar" / "gercek_basit.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    test[["review_id", "birim", "etiketleyen"]].assign(**tahminler).to_csv(KOK / "sonuclar" / "gercek_basit_tahmin.csv", index=False)
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
