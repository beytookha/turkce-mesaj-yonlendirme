"""Basit modeli seçer, eğitir ve test verisinde bir kez ölçer.

Kullanım (önce python src/indir.py):
    python src/egit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

from birimler import esleme_oku
from indir import VARSAYILAN_KLASOR
from model import model_kur

KOK = Path(__file__).resolve().parents[1]
TOHUM = 42

# (özellik, C)
ADAYLAR = (
    ("kelime", 1.0),
    ("harf", 1.0),
    ("kelime+harf", 0.3),
    ("kelime+harf", 1.0),
    ("kelime+harf", 3.0),
)


def makro_f1(gercek, tahmin) -> float:
    return round(float(f1_score(gercek, tahmin, average="macro")), 4)


def dogrulama_tahmini(model, veri: pd.DataFrame, hedef: pd.Series, soru_bazinda: bool = True):
    """Her satırı, o satırı görmeden eğitilen modelle tahmin eder."""
    if soru_bazinda:
        # Aynı sorunun düz ve yazım hatalı hâli hep aynı parçada kalır.
        bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=TOHUM)
        gruplar = veri.src_idx
    else:
        bolucu = StratifiedKFold(n_splits=5, shuffle=True, random_state=TOHUM)
        gruplar = None
    return cross_val_predict(model, veri.text, hedef, groups=gruplar, cv=bolucu, n_jobs=-1)


def main() -> int:
    egitim = pd.read_parquet(VARSAYILAN_KLASOR / "banking77_tr_egitim.parquet")
    test = pd.read_parquet(VARSAYILAN_KLASOR / "banking77_tr_test.parquet")
    esleme = esleme_oku()
    egitim_birim = egitim.label.map(esleme)
    test_birim = test.label.map(esleme)

    # 1. Model seçimi: yalnızca eğitim verisinde.
    adaylar = []
    for ozellik, c in ADAYLAR:
        tahmin = dogrulama_tahmini(model_kur(ozellik, c), egitim, egitim.label)
        adaylar.append({"ozellik": ozellik, "c": c, "f1_77": makro_f1(egitim.label, tahmin)})
        print(adaylar[-1], flush=True)
    en_iyi = max(adaylar, key=lambda a: a["f1_77"])
    model = model_kur(en_iyi["ozellik"], en_iyi["c"])

    # 2. İki karşılaştırma: satır bazında bölme ne kadar şişirir, birimler nasıl tahmin edilmeli?
    sizintili = dogrulama_tahmini(model, egitim, egitim.label, soru_bazinda=False)
    niyetten = pd.Series(dogrulama_tahmini(model, egitim, egitim.label)).map(esleme)
    dogrudan = dogrulama_tahmini(model, egitim, egitim_birim)

    # 3. Test: seçim bittikten sonra, tek kez.
    son = clone(model).fit(egitim.text, egitim.label)
    tahmin = pd.Series(son.predict(test.text), index=test.index)
    tahmin_birim = tahmin.map(esleme)

    sonuc = {
        "adaylar": adaylar,
        "secilen": en_iyi,
        "dogrulama": {
            "soru_bazinda_f1_77": en_iyi["f1_77"],
            "satir_bazinda_f1_77": makro_f1(egitim.label, sizintili),
            "birim_f1_niyetten": makro_f1(egitim_birim, niyetten),
            "birim_f1_dogrudan": makro_f1(egitim_birim, dogrudan),
        },
        "test": {
            "f1_77": makro_f1(test.label, tahmin),
            "dogruluk_77": round(float(accuracy_score(test.label, tahmin)), 4),
            "f1_birim": makro_f1(test_birim, tahmin_birim),
            "f1_77_duz": makro_f1(test.label[test.variant == "direct"], tahmin[test.variant == "direct"]),
            "f1_77_yazim_hatali": makro_f1(test.label[test.variant == "flavored"], tahmin[test.variant == "flavored"]),
            "birim_bazinda_f1": {
                birim: round(float(f1_score(test_birim == birim, tahmin_birim == birim)), 4)
                for birim in sorted(set(esleme.values()))
            },
        },
    }
    (KOK / "sonuclar").mkdir(exist_ok=True)
    (KOK / "sonuclar" / "basit_model.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (KOK / "models").mkdir(exist_ok=True)
    joblib.dump(son, KOK / "models" / "basit_model.joblib")
    print(json.dumps({k: sonuc[k] for k in ("secilen", "dogrulama", "test")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
