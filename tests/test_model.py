import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from egit import dogrulama_tahmini
from model import OZELLIKLER, model_kur

METINLER = ["kartım kayboldu", "kartımı kaybettim", "döviz kuru nedir", "kur kaç oldu"] * 5
ETIKETLER = [0, 0, 1, 1] * 5


@pytest.mark.parametrize("ozellik", OZELLIKLER)
def test_model_basit_ornegi_ogrenir(ozellik):
    model = model_kur(ozellik).fit(METINLER, ETIKETLER)
    assert list(model.predict(["KARTIM KAYBOLDU", "döviz kuru"])) == [0, 1]


def test_dogrulamada_ayni_soru_iki_tarafa_dusmez(monkeypatch):
    veri = pd.DataFrame({"text": METINLER, "src_idx": [i // 2 for i in range(len(METINLER))]})
    etiket = pd.Series([(i // 2) % 2 for i in range(len(METINLER))])
    bolmeler = []
    asil = StratifiedGroupKFold.split

    def kaydet(self, X, y=None, groups=None):
        for egitim, dogrulama in asil(self, X, y, groups):
            bolmeler.append((set(groups.iloc[egitim]), set(groups.iloc[dogrulama])))
            yield egitim, dogrulama

    monkeypatch.setattr(StratifiedGroupKFold, "split", kaydet)
    dogrulama_tahmini(model_kur("kelime"), veri, etiket)
    assert len(bolmeler) == 5
    assert all(not (a & b) for a, b in bolmeler)
