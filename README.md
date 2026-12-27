# Türkçe banka mesajı yönlendirme

> **English summary:** Routing Turkish banking customer messages to the right team. The project compares a TF-IDF baseline with BERTurk and measures how well a model trained on machine-translated data holds up on real app-store reviews. Work in progress.

## Soru

Müşteriden gelen Türkçe bir mesaj hangi birime gitmeli ve çeviri veriyle eğitilen bir model, gerçek müşteri mesajında ne kadar ayakta kalır?

## Durum

Proje yapım aşamasında. Şu an hazır olan: veri indirme, birim eşlemesi ([data/birimler.md](data/birimler.md)) ve veri kontrolü. Sonuçlar ölçüldükçe buraya eklenecek.

## Çalıştırma

Python 3.11 veya üstü gerekir.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/indir.py              # ham veriyi data/raw/ altına indirir
python src/kontrol.py            # tekrar, çelişki ve sızıntı kontrolü
pytest
```

## Veri

Kaynaklar, lisanslar ve sınırlar: [data/README.md](data/README.md).
