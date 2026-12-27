import pandas as pd
import pytest

from birimler import esleme_oku
from kontrol import rapor, sadelestir


def tablo(*satirlar):
    return pd.DataFrame(satirlar, columns=["text", "label", "text_en", "src_idx"])


def test_esleme_77_niyetin_tamamini_kapsar():
    esleme = esleme_oku()
    assert sorted(esleme) == list(range(77))
    assert len(set(esleme.values())) == 10


def test_turkce_buyuk_harf_dogru_kuculur():
    assert sadelestir("İADE IŞIK!") == "iade ışık"


def test_sizinti_ve_celiski_sayilir():
    egitim = tablo(("Kartım nerede?", 0, "where is my card", 0), ("kartım nerede", 1, "card", 1))
    test = tablo(("KARTIM NEREDE", 0, "Where is my card?", 0))
    sonuc = rapor(egitim, test, {0: "A", 1: "B"})
    assert sonuc["egitim_tekrar_metin"] == 1
    assert sonuc["egitim_niyet_celiskisi"] == 1
    assert sonuc["egitim_birim_celiskisi"] == 1
    assert sonuc["testte_egitimden_metin"] == 1
    assert sonuc["testte_egitimden_ingilizce_kaynak"] == 1


def test_tanimsiz_etiket_hata_verir():
    veri = tablo(("metin", 5, "text", 0))
    with pytest.raises(ValueError, match="tanımlanmamış"):
        rapor(veri, veri, {0: "A"})
