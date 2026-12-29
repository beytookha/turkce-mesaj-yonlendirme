import numpy as np

from gercek import BELIRSIZ
from yonlendir import ayarlar, karar_ver


class SahteModel:
    classes_ = np.array(["A", "B", BELIRSIZ])

    def __init__(self, skor):
        self.skor = skor

    def decision_function(self, metinler):
        return np.array([self.skor])


def test_fark_yeterliyse_yonlendirir():
    karar = karar_ver(SahteModel([1.0, 0.2, -1.0]), "x", 0.5)
    assert karar.otomatik and karar.tahmin == "A"


def test_fark_azsa_insana_birakir():
    assert not karar_ver(SahteModel([1.0, 0.8, -1.0]), "x", 0.5).otomatik


def test_belirsiz_her_zaman_insana():
    assert not karar_ver(SahteModel([-1.0, -1.0, 2.0]), "x", 0.5).otomatik


def test_ayarlar_sonuc_dosyalarindan_gelir():
    agirlik, esik = ayarlar()
    assert agirlik == 10 and 0 < esik < 1
