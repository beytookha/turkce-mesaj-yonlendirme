"""Emin olunmayan mesajı insana bırakan eşik ve hata analizi.

Güven ölçüsü: basit modelde en yüksek iki sınıf skorunun farkı. Model "belirsiz" derse
ya da fark eşiğin altındaysa mesaj insana gider.

Eşik yalnızca 600 eğitim yorumunda (5 parçalı doğrulama) seçilir, sonra test edilir.

Kullanım (önce python src/indir.py):
    python src/esik.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from egit import TOHUM
from gercek import BELIRSIZ, ETIKET, KOK, ceviri_verisi, egit_birlikte, gercek_veri

HEDEFLER = (0.80, 0.85, 0.90)
ANA_HEDEF = 0.85  # testten önce belirlendi


def tahmin_ve_fark(model, metinler) -> pd.DataFrame:
    skor = model.decision_function(metinler)
    sirali = np.sort(skor, axis=1)
    return pd.DataFrame(
        {"tahmin": model.classes_[skor.argmax(axis=1)], "fark": sirali[:, -1] - sirali[:, -2]},
        index=metinler.index,
    )


def otomatik_mi(t: pd.DataFrame, esik: float) -> pd.Series:
    return (t.tahmin != BELIRSIZ) & (t.fark >= esik)


def esik_sec(gercek: pd.Series, t: pd.DataFrame, hedef: float) -> float | None:
    """Otomatik yönlendirilenlerde doğruluğu hedefe ulaştıran en küçük eşik; yoksa None."""
    for esik in np.unique(np.r_[0.0, t.fark[t.tahmin != BELIRSIZ]]):
        secilen = otomatik_mi(t, esik)
        if secilen.any() and (t.tahmin[secilen] == gercek[secilen]).mean() >= hedef:
            return float(esik)
    return None


def wilson(dogru: int, toplam: int, z: float = 1.96) -> list[float]:
    """Oran için %95 Wilson aralığı."""
    if toplam == 0:
        return [0.0, 1.0]
    p = dogru / toplam
    payda = 1 + z * z / toplam
    orta = (p + z * z / (2 * toplam)) / payda
    yari = z * np.sqrt(p * (1 - p) / toplam + z * z / (4 * toplam**2)) / payda
    return [round(float(orta - yari), 4), round(float(orta + yari), 4)]


def olc(gercek: pd.Series, t: pd.DataFrame, esik: float) -> dict:
    secilen = otomatik_mi(t, esik)
    adet, dogru = int(secilen.sum()), int((t.tahmin[secilen] == gercek[secilen]).sum())
    return {
        "yorum": len(gercek),
        "otomatik": adet,
        "otomatik_orani": round(adet / len(gercek), 4),
        "otomatik_dogru": dogru,
        "otomatik_dogruluk": round(dogru / adet, 4) if adet else None,
        "otomatik_dogruluk_95": wilson(dogru, adet),
    }


def birim_dokumu(gercek: pd.Series, t: pd.DataFrame, esik: float) -> dict:
    secilen = otomatik_mi(t, esik)
    return {
        birim: {
            "yorum": int((gercek == birim).sum()),
            "model_dogru": int(((gercek == birim) & (t.tahmin == birim)).sum()),
            "otomatik_yanlis_gelen": int((secilen & (t.tahmin == birim) & (gercek != birim)).sum()),
        }
        for birim in gercek.value_counts().index
    }


def karisanlar(gercek: pd.Series, tahmin: pd.Series, ilk: int = 5) -> list[dict]:
    yanlis = pd.DataFrame({"gercek": gercek, "tahmin": tahmin})[gercek != tahmin]
    sayim = yanlis.value_counts().head(ilk)
    return [{"gercek": g, "tahmin": t, "adet": int(n)} for (g, t), n in sayim.items()]


def uzunluga_gore(metin: pd.Series, gercek: pd.Series, tahmin: pd.Series) -> dict:
    grup = pd.cut(metin.str.split().str.len(), [0, 5, 15, np.inf], labels=["1-5 kelime", "6-15", "16+"])
    return {
        str(ad): {"yorum": len(i), "dogru": int((gercek[i] == tahmin[i]).sum())}
        for ad, i in grup.groupby(grup, observed=True).groups.items()
    }


def main() -> int:
    ceviri = ceviri_verisi()
    egitim = gercek_veri(ETIKET / "egitim_etiket.csv")
    test = gercek_veri(ETIKET / "test_etiket.csv")
    agirlik = json.loads((KOK / "sonuclar" / "gercek_basit.json").read_text(encoding="utf-8"))["secilen_agirlik"]

    parcalar = []
    for ic, dis in StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(egitim.text, egitim.birim):
        model = egit_birlikte(ceviri, egitim.iloc[ic], agirlik)
        parcalar.append(tahmin_ve_fark(model, egitim.text.iloc[dis]))
    dogrulama = pd.concat(parcalar).sort_index()
    t = tahmin_ve_fark(egit_birlikte(ceviri, egitim, agirlik), test.text)

    insan = test.etiketleyen == "insan"
    hedefler = {}
    for hedef in HEDEFLER:
        esik = esik_sec(egitim.birim, dogrulama, hedef)
        if esik is None:
            hedefler[f"{hedef:.2f}"] = None
            continue
        hedefler[f"{hedef:.2f}"] = {
            "esik": round(esik, 4),
            "dogrulama_600": olc(egitim.birim, dogrulama, esik),
            "insan_100": olc(test.birim[insan], t[insan], esik),
            "yapay_zeka_200": olc(test.birim[~insan], t[~insan], esik),
        }
    ana = esik_sec(egitim.birim, dogrulama, ANA_HEDEF)
    if ana is None:
        raise ValueError("Ana hedefe doğrulamada ulaşılamadı")

    bert = pd.read_csv(KOK / "sonuclar" / "gercek_berturk_tahmin.csv")
    if list(bert.review_id) != list(test.review_id):
        raise ValueError("BERTurk tahminleri testle aynı sırada değil")
    sonuc = {
        "ana_hedef": ANA_HEDEF,
        "hedefler": hedefler,
        "insan_100_birim": birim_dokumu(test.birim[insan], t[insan], ana),
        "insan_100_karisan_basit": karisanlar(test.birim[insan], t.tahmin[insan]),
        "insan_100_karisan_berturk": karisanlar(test.birim[insan], bert.ceviri_ve_gercek[insan]),
        "insan_100_uzunluk_basit": uzunluga_gore(test.text[insan], test.birim[insan], t.tahmin[insan]),
    }
    (KOK / "sonuclar" / "esik.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
