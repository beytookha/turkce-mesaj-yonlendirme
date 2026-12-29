import pandas as pd
import pytest

from gercek import BELIRSIZ, birlestir, gercek_veri, olc


def test_metinler_numarayla_eslesir(tmp_path):
    (tmp_path / "e.csv").write_text("review_id,birim,etiketleyen\nb,X,insan\na,Y,insan\n", encoding="utf-8")
    (tmp_path / "y.csv").write_text("review_id,content\na,ilk\nb,ikinci\n", encoding="utf-8")
    veri = gercek_veri(tmp_path / "e.csv", tmp_path / "y.csv")
    assert list(veri.text) == ["ikinci", "ilk"]


def test_metni_olmayan_yorum_hata_verir(tmp_path):
    (tmp_path / "e.csv").write_text("review_id,birim\nc,X\n", encoding="utf-8")
    (tmp_path / "y.csv").write_text("review_id,content\na,ilk\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bulunamadı"):
        gercek_veri(tmp_path / "e.csv", tmp_path / "y.csv")


def test_gercek_satirlar_agirlik_alir():
    ceviri = pd.DataFrame({"text": ["a", "b"], "birim": ["X", "Y"]})
    tablo, agirliklar = birlestir(ceviri, ceviri.head(1), 5)
    assert len(tablo) == 3 and list(agirliklar) == [1, 1, 5]


def test_belirsiz_haric_dogruluk():
    sonuc = olc(pd.Series(["X", BELIRSIZ]), ["X", "X"])
    assert sonuc["dogruluk"] == 0.5 and sonuc["dogruluk_belirsiz_haric"] == 1.0
