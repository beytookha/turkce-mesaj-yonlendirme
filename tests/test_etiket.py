import pandas as pd
import pytest

from birimler import esleme_oku
from ornekle import KLASOR, aday_havuzu, sec
from uyum import uyum


def yorumlar(n=40):
    return pd.DataFrame(
        {"review_id": [f"r{i:03}" for i in range(n)], "score": [1] * n, "content": [f"yorum {i} a b c d e f g" for i in range(n)]}
    )


def test_havuz_yuksek_puan_kisa_ve_tekrar_eden_yorumu_almaz():
    y = yorumlar(4)
    y.loc[1, "score"] = 5
    y.loc[2, "content"] = "çok kısa"
    y.loc[3, "content"] = y.loc[0, "content"].upper()
    assert list(aday_havuzu(y).review_id) == ["r000"]


def test_orneklemler_kesismez_ve_tekrar_uretilir():
    test, egitim = sec(yorumlar(), 10, 20)
    assert not set(test.review_id) & set(egitim.review_id)
    assert list(test.review_id) == list(sec(yorumlar(), 10, 20)[0].review_id)


def test_uyum_orani_ve_ayrisanlar():
    a = pd.DataFrame({"review_id": [1, 2, 3, 4], "birim": ["A", "A", "B", "B"]})
    b = a.assign(birim=["A", "B", "B", "B"])
    ozet, ayrisan = uyum(a, b.sample(frac=1, random_state=1))
    assert ozet["ayni_etiket_orani"] == 0.75
    assert ozet["kappa"] == 0.5
    assert list(ayrisan.review_id) == [2]


def test_eksik_yorum_hata_verir():
    a = pd.DataFrame({"review_id": [1, 2], "birim": ["A", "B"]})
    with pytest.raises(ValueError, match="aynı değil"):
        uyum(a, a.head(1))


def test_test_etiketleri_orneklemle_ve_birimlerle_tutarli():
    etiket = pd.read_csv(KLASOR / "test_etiket.csv")
    ornek = pd.read_csv(KLASOR / "test_ornegi.csv")
    assert etiket.review_id.is_unique and set(etiket.review_id) == set(ornek.review_id)
    assert set(etiket.birim) <= set(esleme_oku().values()) | {"Belirsiz veya kapsam dışı"}
    assert etiket.etiketleyen.value_counts().to_dict() == {"yapay_zeka": 200, "insan": 100}
