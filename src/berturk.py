"""BERTurk modelini ince ayarla eğitir ve basit modelle aynı koşullarda ölçer.

Ekran kartı (GPU) ister; notebooks/berturk_colab.ipynb bu dosyayı Google Colab'da çalıştırır.

Kullanım:
    python src/berturk.py
    python src/berturk.py --ornek 200 --epoch 1     # yalnızca kodun çalıştığını denemek için
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from birimler import esleme_oku
from egit import TOHUM, makro_f1
from indir import KAYNAKLAR, VARSAYILAN_KLASOR, indir
from model import model_kur

KOK = Path(__file__).resolve().parents[1]
MODEL_ADI = "dbmdz/bert-base-turkish-cased"
MODEL_SURUMU = "b6e1de16c983e0f2c70664591ea3f22810072608"
EN_UZUN = 256  # token sayısı; daha uzun mesajların sonu kesilir
OGRENME_HIZI = 3e-5


def ayir(veri: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Eğitim verisinin beşte birini doğrulamaya ayırır; bir sorunun iki hâli aynı tarafta kalır.

    Bölme, egit.py'deki doğrulamanın ilk parçasıyla aynıdır.
    """
    bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=TOHUM)
    return next(iter(bolucu.split(veri.text, veri.label, groups=veri.src_idx)))


def en_iyi_epoch(skorlar: list[float]) -> int:
    """En yüksek doğrulama skorunu veren epoch (1'den başlar; eşitlikte erken olan)."""
    return int(np.argmax(skorlar)) + 1


def tahmin_et(model, parcalayici, metinler: list[str], cihaz: str, yigin: int = 64):
    """Her mesaj için tahmin edilen niyeti ve modelin verdiği olasılığı döndürür."""
    import torch

    model.eval()
    tahminler, guvenler = [], []
    with torch.no_grad():
        for i in range(0, len(metinler), yigin):
            girdi = parcalayici(metinler[i : i + yigin], truncation=True, max_length=EN_UZUN, padding=True, return_tensors="pt").to(cihaz)
            olasilik = model(**girdi).logits.float().softmax(dim=-1)
            guven, tahmin = olasilik.max(dim=-1)
            tahminler.extend(tahmin.cpu().tolist())
            guvenler.extend(guven.cpu().tolist())
    return np.array(tahminler), np.array(guvenler)


def ince_ayar(veri: pd.DataFrame, parcalayici, epoch: int, cihaz: str, yigin: int, takvim_epoch: int, epoch_sonu=None, sinif_sayisi: int = 77):
    """Ön eğitimli modeli verilen mesajlarla yeniden eğitir."""
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup, set_seed

    set_seed(TOHUM)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ADI, revision=MODEL_SURUMU, num_labels=sinif_sayisi).to(cihaz)
    metinler, etiketler = veri.text.tolist(), veri.label.tolist()

    def paketle(sira):
        girdi = parcalayici([metinler[i] for i in sira], truncation=True, max_length=EN_UZUN, padding=True, return_tensors="pt")
        girdi["labels"] = torch.tensor([etiketler[i] for i in sira])
        return girdi

    yukleyici = torch.utils.data.DataLoader(range(len(veri)), batch_size=yigin, shuffle=True, collate_fn=paketle)
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=OGRENME_HIZI, weight_decay=0.01)
    # Öğrenme hızı takvimi hep en fazla epoch sayısına göre kurulur; erken durunca
    # son eğitim, doğrulamada seçilen eğitimle aynı takvimi izler.
    adim = len(yukleyici) * takvim_epoch
    takvim = get_linear_schedule_with_warmup(iyilestirici, adim // 10, adim)
    # Karma hassasiyet: GPU'da eğitimi hızlandırır.
    olcekleyici = torch.amp.GradScaler(enabled=cihaz == "cuda")

    for tur in range(1, epoch + 1):
        model.train()
        toplam = 0.0
        for girdi in yukleyici:
            girdi = girdi.to(cihaz)
            with torch.autocast(cihaz, enabled=cihaz == "cuda"):
                kayip = model(**girdi).loss
            olcekleyici.scale(kayip).backward()
            olcekleyici.unscale_(iyilestirici)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            olcekleyici.step(iyilestirici)
            olcekleyici.update()
            iyilestirici.zero_grad()
            takvim.step()
            toplam += kayip.item()
        print(f"epoch {tur}/{epoch}  ortalama kayıp {toplam / len(yukleyici):.3f}", flush=True)
        if epoch_sonu:
            epoch_sonu(model)
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epoch", type=int, default=4, help="denenecek en fazla epoch")
    ap.add_argument("--yigin", type=int, default=32)
    ap.add_argument("--ornek", type=int, help="deneme için veriden bu kadar satır al; sonuçlar anlamsızdır")
    secim = ap.parse_args()

    import sklearn
    import torch
    import transformers
    from transformers import AutoTokenizer

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    if cihaz == "cpu" and not secim.ornek:
        print("Ekran kartı bulunamadı. Colab'da: Çalışma zamanı > Çalışma zamanı türünü değiştir > GPU.")
        return 1

    basla = time.time()
    for kaynak in KAYNAKLAR[:2]:  # yalnızca eğitim ve test dosyaları
        indir(kaynak, VARSAYILAN_KLASOR)
    egitim = pd.read_parquet(VARSAYILAN_KLASOR / "banking77_tr_egitim.parquet")
    test = pd.read_parquet(VARSAYILAN_KLASOR / "banking77_tr_test.parquet")

    ic, dogrulama = ayir(egitim)
    ic_veri, dog_veri = egitim.iloc[ic], egitim.iloc[dogrulama]
    if secim.ornek:
        ic_veri, dog_veri, test = (v.sample(min(secim.ornek, len(v)), random_state=TOHUM) for v in (ic_veri, dog_veri, test))
    parcalayici = AutoTokenizer.from_pretrained(MODEL_ADI, revision=MODEL_SURUMU)

    # 1. Kaç epoch? Yalnızca doğrulama parçasına bakarak seçilir.
    skorlar: list[float] = []

    def olc(model):
        tahmin, _ = tahmin_et(model, parcalayici, dog_veri.text.tolist(), cihaz)
        skorlar.append(makro_f1(dog_veri.label, tahmin))
        print(f"  doğrulama makro F1: {skorlar[-1]}", flush=True)

    ince_ayar(ic_veri, parcalayici, secim.epoch, cihaz, secim.yigin, takvim_epoch=secim.epoch, epoch_sonu=olc)
    epoch = en_iyi_epoch(skorlar)

    # Basit model aynı parçada: adil karşılaştırma için.
    basit = model_kur().fit(ic_veri.text, ic_veri.label)
    basit_dogrulama = makro_f1(dog_veri.label, basit.predict(dog_veri.text))

    # 2. Seçilen epoch sayısıyla tüm eğitim verisiyle eğit, testi bir kez ölç.
    tum = egitim.sample(secim.ornek, random_state=TOHUM) if secim.ornek else egitim
    model = ince_ayar(tum, parcalayici, epoch, cihaz, secim.yigin, takvim_epoch=secim.epoch)
    tahmin, guven = tahmin_et(model, parcalayici, test.text.tolist(), cihaz)

    # Basit modelin test tahminleri de saklanır: hata analizinde satır satır karşılaştırılır.
    basit_tahmin = model_kur().fit(tum.text, tum.label).predict(test.text)

    esleme = esleme_oku()
    gercek_birim = test.label.map(esleme)
    tahmin_birim = pd.Series(tahmin, index=test.index).map(esleme)
    sonuc = {
        "model": {"ad": MODEL_ADI, "surum": MODEL_SURUMU, "en_uzun_token": EN_UZUN, "yigin": secim.yigin, "secilen_epoch": epoch},
        "ortam": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sklearn": sklearn.__version__,
            "cihaz": torch.cuda.get_device_name(0) if cihaz == "cuda" else "cpu",
            "tohum": TOHUM,
            "ogrenme_hizi": OGRENME_HIZI,
        },
        "kesilen_test_mesaji": sum(len(k) > EN_UZUN for k in parcalayici(test.text.tolist())["input_ids"]),
        "deneme_calistirmasi": bool(secim.ornek),
        "dogrulama": {"epoch_f1_77": skorlar, "basit_model_ayni_parcada_f1_77": basit_dogrulama},
        "basit_model_test_f1_77": makro_f1(test.label, basit_tahmin),
        "test": {
            "f1_77": makro_f1(test.label, tahmin),
            "dogruluk_77": round(float(accuracy_score(test.label, tahmin)), 4),
            "f1_birim": makro_f1(gercek_birim, tahmin_birim),
            "f1_77_duz": makro_f1(test.label[test.variant == "direct"], tahmin[test.variant == "direct"]),
            "f1_77_yazim_hatali": makro_f1(test.label[test.variant == "flavored"], tahmin[test.variant == "flavored"]),
            "birim_bazinda_f1": {
                birim: round(float(f1_score(gercek_birim == birim, tahmin_birim == birim)), 4)
                for birim in sorted(set(esleme.values()))
            },
        },
        "sure_dakika": round((time.time() - basla) / 60, 1),
    }

    # Deneme çalıştırması gerçek sonuçların üzerine yazmasın.
    ek = "_deneme" if secim.ornek else ""
    (KOK / "sonuclar").mkdir(exist_ok=True)
    (KOK / "sonuclar" / f"berturk{ek}.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Hata analizi için: metin yok, yalnızca etiketler ve güven.
    pd.DataFrame({"satir": test.index, "gercek": test.label.to_numpy(), "tahmin": tahmin, "guven": guven.round(4), "basit_tahmin": basit_tahmin}).to_csv(
        KOK / "sonuclar" / f"berturk_tahmin{ek}.csv", index=False
    )
    hedef = KOK / "models" / f"berturk{ek}"
    model.save_pretrained(hedef)
    parcalayici.save_pretrained(hedef)
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
