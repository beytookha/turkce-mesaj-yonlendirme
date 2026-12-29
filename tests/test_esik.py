import pandas as pd

from esik import esik_sec, olc, wilson
from gercek import BELIRSIZ

GERCEK = pd.Series(["X", "X", "Y", "Y"])
TAHMIN = pd.DataFrame({"tahmin": ["X", BELIRSIZ, "X", "Y"], "fark": [0.9, 2.0, 0.1, 0.5]})


def test_belirsiz_tahmin_insana_gider():
    assert olc(GERCEK, TAHMIN, 0.0)["otomatik"] == 3


def test_hedefi_saglayan_en_kucuk_esik():
    assert esik_sec(GERCEK, TAHMIN, 0.9) == 0.5


def test_hedefe_ulasilamazsa_none():
    yanlis = TAHMIN.assign(tahmin="Z")
    assert esik_sec(GERCEK, yanlis, 0.5) is None


def test_wilson_araligi_orani_kapsar():
    alt, ust = wilson(8, 10)
    assert alt < 0.8 < ust
