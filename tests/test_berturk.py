import pandas as pd

from berturk import ayir, en_iyi_epoch


def test_dogrulama_ayriminda_ayni_soru_iki_tarafa_dusmez():
    veri = pd.DataFrame({"text": ["m"] * 100, "label": [(i // 2) % 5 for i in range(100)], "src_idx": [i // 2 for i in range(100)]})
    egitim, dogrulama = ayir(veri)
    assert set(veri.src_idx.iloc[egitim]) & set(veri.src_idx.iloc[dogrulama]) == set()
    assert len(egitim) + len(dogrulama) == 100
    assert 15 <= len(dogrulama) <= 25


def test_en_iyi_epoch_esitlikte_erken_olani_secer():
    assert en_iyi_epoch([0.80, 0.91, 0.91, 0.90]) == 2
