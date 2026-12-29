"""BERTurk'ü birim sınıflandırmak için eğitir ve gerçek yorumlarda sınar.

gercek.py'deki üç eğitim düzeninin BERTurk karşılığıdır. Ekran kartı ister;
notebooks/berturk_gercek_colab.ipynb bu dosyayı Google Colab'da çalıştırır.

Kullanım (önce python src/indir.py):
    python src/berturk_gercek.py
    python src/berturk_gercek.py --ornek 64     # yalnızca kodun çalıştığını denemek için
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import pandas as pd

from berturk import MODEL_ADI, MODEL_SURUMU, ince_ayar, tahmin_et
from birimler import esleme_oku
from egit import TOHUM
from gercek import BELIRSIZ, ETIKET, KOK, birlestir, ceviri_verisi, gercek_veri, raporla
from indir import main as indir_hepsi

EPOCH = 4  # berturk.py'de çeviri veride seçilen değer
AGIRLIK = 10  # gercek.py'de 600 yorumda seçilen değer; BERTurk için ayrıca aranmadı


def birim_listesi() -> list[str]:
    return sorted(set(esleme_oku().values())) + [BELIRSIZ]


def numarala(tablo: pd.DataFrame, birimler: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"text": tablo.text.to_numpy(), "label": [birimler.index(b) for b in tablo.birim]})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--yigin", type=int, default=32)
    ap.add_argument("--ornek", type=int, help="deneme için her düzende bu kadar satır; sonuçlar anlamsızdır")
    secim = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    if cihaz == "cpu" and not secim.ornek:
        print("Ekran kartı bulunamadı. Colab'da: Çalışma zamanı > Çalışma zamanı türünü değiştir > GPU.")
        return 1

    basla = time.time()
    indir_hepsi()
    birimler = birim_listesi()
    ceviri = ceviri_verisi()
    egitim = gercek_veri(ETIKET / "egitim_etiket.csv")
    test = gercek_veri(ETIKET / "test_etiket.csv")

    tablo, agirliklar = birlestir(ceviri, egitim, AGIRLIK)
    # Ağırlık, gerçek yorumları o kadar kez tekrarlayarak verilir.
    birlikte = tablo.loc[tablo.index.repeat(agirliklar.astype(int))]
    duzenler = {"yalniz_ceviri": ceviri, "yalniz_gercek_600": egitim, "ceviri_ve_gercek": birlikte}
    epoch = EPOCH
    if secim.ornek:
        duzenler = {ad: v.sample(min(secim.ornek, len(v)), random_state=TOHUM) for ad, v in duzenler.items()}
        epoch = 1

    parcalayici = AutoTokenizer.from_pretrained(MODEL_ADI, revision=MODEL_SURUMU)
    tahminler = {}
    for ad, veri in duzenler.items():
        print(f"\n=== {ad}: {len(veri)} satır ===", flush=True)
        model = ince_ayar(
            numarala(veri, birimler), parcalayici, epoch, cihaz, secim.yigin, takvim_epoch=epoch, sinif_sayisi=len(birimler)
        )
        numaralar, _ = tahmin_et(model, parcalayici, test.text.tolist(), cihaz)
        tahminler[ad] = [birimler[i] for i in numaralar]
        if ad == "ceviri_ve_gercek":
            hedef = KOK / "models" / ("berturk_birim_deneme" if secim.ornek else "berturk_birim")
            model.save_pretrained(hedef)
            parcalayici.save_pretrained(hedef)

    sonuc = {
        "model": {"ad": MODEL_ADI, "surum": MODEL_SURUMU, "epoch": epoch, "gercek_agirlik": AGIRLIK, "birimler": birimler},
        "deneme_calistirmasi": bool(secim.ornek),
        "modeller": raporla(test, tahminler),
        "sure_dakika": round((time.time() - basla) / 60, 1),
    }
    ek = "_deneme" if secim.ornek else ""
    (KOK / "sonuclar").mkdir(exist_ok=True)
    (KOK / "sonuclar" / f"gercek_berturk{ek}.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    test[["review_id", "birim", "etiketleyen"]].assign(**tahminler).to_csv(KOK / "sonuclar" / f"gercek_berturk_tahmin{ek}.csv", index=False)
    print(json.dumps(sonuc["modeller"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
