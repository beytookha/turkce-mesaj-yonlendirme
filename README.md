# Türkçe banka mesajı yönlendirme

> **English summary:** Routing Turkish banking customer messages to the right team. The project compares a TF-IDF baseline with BERTurk and measures how well a model trained on machine-translated data holds up on real app-store reviews. Work in progress.

## Soru

Müşteriden gelen Türkçe bir mesaj hangi birime gitmeli ve çeviri veriyle eğitilen bir model, gerçek müşteri mesajında ne kadar ayakta kalır?

## Durum

Proje yapım aşamasında. Şu an hazır olan: veri indirme, birim eşlemesi ([data/birimler.md](data/birimler.md)), veri kontrolü ve basit model.

## Sonuçlar

Basit model (TF-IDF + doğrusal SVM), makro F1:

| Ölçüm | 77 niyet | 10 birim |
|---|---|---|
| Doğrulama (soru bazında, 5 parça) | 0,909 | 0,962 |
| Test | 0,924 | 0,968 |

Aynı model satır bazında bölünen doğrulamada 77 niyette 0,929 alıyor. Bu yükseklik, bir sorunun iki hâlinin farklı parçalara düşmesinden geliyor; o yüzden kullanılmadı.

Bu sonuçlar **makine çevirisi** veri üzerindedir. Gerçek müşteri mesajlarındaki başarım henüz ölçülmedi. Tüm sayılar: [sonuclar/basit_model.json](sonuclar/basit_model.json).

## Çalıştırma

Python 3.11 veya üstü gerekir.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/indir.py              # ham veriyi data/raw/ altına indirir
python src/kontrol.py            # tekrar, çelişki ve sızıntı kontrolü
python src/egit.py               # basit modeli eğitir ve ölçer (yaklaşık 3 dakika)
pytest
```

## BERTurk

[BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased) ince ayarı ekran kartı ister. [notebooks/berturk_colab.ipynb](notebooks/berturk_colab.ipynb) defterini Google Colab'da T4 GPU ile çalıştır. Sonuçlar henüz eklenmedi.

Epoch sayısı, eğitim verisinin soru bazında ayrılan beşte birinde seçilir. GPU'da aynı tohumla bile sayılar son basamakta oynayabilir.

## Veri

Kaynaklar, lisanslar ve sınırlar: [data/README.md](data/README.md).
