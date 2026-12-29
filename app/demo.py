"""Mesajı yaz, hangi birime gideceğini ya da insana kalacağını gör.

Kullanım (önce python src/indir.py):
    pip install -r requirements-demo.txt
    python app/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yonlendir import Karar, karar_ver, model_hazirla  # noqa: E402

# Bu örnekler demo için yazıldı; veri setinden alınmadı.
ORNEKLER = [
    "güncellemeden sonra uygulama açılmıyor sürekli kapanıyor",
    "Kartımı kaybettim, hemen kapatmak istiyorum",
    "Yaptığım havale karşı tarafa hâlâ ulaşmadı",
    "ATM paramı vermedi ama hesabımdan düştü",
    "idare eder",
]


def metne_cevir(karar: Karar) -> str:
    baslik = f"### Yönlendir: {karar.tahmin}" if karar.otomatik else "### İnsana bırak"
    satirlar = [baslik]
    if not karar.otomatik:
        satirlar.append(f"Modelin en güçlü tahmini: **{karar.tahmin}**")
    satirlar.append(f"Güven farkı **{karar.fark:.2f}**, eşik {karar.esik:.2f}. Bu bir olasılık değildir.")
    satirlar.append("| Birim | Skor |\n|---|---|\n" + "\n".join(f"| {ad} | {skor:.2f} |" for ad, skor in karar.siralama))
    return "\n\n".join(satirlar)


def arayuz_kur(model, esik: float) -> gr.Interface:
    def calistir(mesaj: str) -> str:
        if not mesaj.strip():
            return "Bir mesaj yazın."
        return metne_cevir(karar_ver(model, mesaj, esik))

    return gr.Interface(
        fn=calistir,
        inputs=gr.Textbox(label="Müşteri mesajı", lines=3, placeholder="Örn. şifremi unuttum, giriş yapamıyorum"),
        outputs=gr.Markdown(label="Karar"),
        examples=ORNEKLER,
        cache_examples=False,
        title="Banka mesajı yönlendirme",
        description=(
            "Öğrenme amaçlı demo, gerçek bir banka sistemine bağlı değildir. "
            "İnsan etiketli 100 yorumda otomatik yönlendirdiklerinin %75'i doğruydu. "
            "Gerçek kişisel bilgi yazmayın."
        ),
        submit_btn="Gönder",
        clear_btn="Temizle",
        flagging_mode="never",  # yazılan mesajlar diske kaydedilmez
        analytics_enabled=False,
    )


def main() -> None:
    print("Model eğitiliyor...", flush=True)
    model, esik = model_hazirla()
    arayuz_kur(model, esik).launch(run_history=False)


if __name__ == "__main__":
    main()
