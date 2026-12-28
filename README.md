# Türkçe banka mesajı yönlendirme

> **English summary:** Routing Turkish banking customer messages to the right team. The project compares a TF-IDF baseline with BERTurk and measures how well a model trained on machine-translated data holds up on real app-store reviews. Work in progress.

## Soru

Müşteriden gelen Türkçe bir mesaj hangi birime gitmeli ve çeviri veriyle eğitilen bir model, gerçek müşteri mesajında ne kadar ayakta kalır?

## Durum

Proje yapım aşamasında. Şu an hazır olan: veri indirme, birim eşlemesi ([data/birimler.md](data/birimler.md)), veri kontrolü, basit model, BERTurk karşılaştırması ve etiketli gerçek yorum test seti.

## Sonuçlar

Test verisinde makro F1:

| Model | 77 niyet | 10 birim | Yanlış sayısı (6.134 mesajda) |
|---|---|---|---|
| Basit model (TF-IDF + doğrusal SVM) | 0,924 | 0,968 | 464 |
| BERTurk (ince ayar) | 0,939 | 0,979 | 376 |

77 niyette fark 0,015 (soru bazında yeniden örneklemeyle %95 aralık 0,008 - 0,021). Tek tohumla ölçüldü. BERTurk ekran kartı ister (T4 ile bu çalıştırma 14 dakika sürdü); basit model işlemcide birkaç dakikada eğitilir.

Basit modelin doğrulama ayrıntısı:

| Ölçüm | 77 niyet | 10 birim |
|---|---|---|
| Doğrulama (soru bazında, 5 parça) | 0,909 | 0,962 |
| Test | 0,924 | 0,968 |

Aynı model satır bazında bölünen doğrulamada 77 niyette 0,929 alıyor. Bu yükseklik, bir sorunun iki hâlinin farklı parçalara düşmesinden geliyor; o yüzden kullanılmadı.

Bu sonuçlar **makine çevirisi** veri üzerindedir. Gerçek müşteri mesajlarındaki başarı henüz ölçülmedi. Tüm sayılar: [sonuclar/basit_model.json](sonuclar/basit_model.json).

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

[BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased) ince ayarı ekran kartı ister. [notebooks/berturk_colab.ipynb](notebooks/berturk_colab.ipynb) defterini Google Colab'da T4 GPU ile çalıştır. Sayılar: [sonuclar/berturk.json](sonuclar/berturk.json).

Epoch sayısı, eğitim verisinin soru bazında ayrılan beşte birinde seçilir; denenen en yüksek değer olan 4 seçildi (3. epoch'tan sonra artış 0,0002). GPU'da aynı tohumla bile sayılar son basamakta oynayabilir. Soru bazında bölme scikit-learn sürümüne de bağlıdır (1.6.1 ve 1.10.0 farklı parçalar üretir); Colab çalıştırması 1.6.1 ile yapıldı. Test verisi sabit olduğu için test karşılaştırması bundan etkilenmez.

## Gerçek yorum test seti

Gerçek uygulama yorumlarından rastgele 300 tanesi etiketlendi ([data/etiket/test_etiket.csv](data/etiket/test_etiket.csv), kılavuz: [data/etiket/kilavuz.md](data/etiket/kilavuz.md)). Havuz: 1-2 yıldızlı, en az 8 kelimelik yorumlar.

| Kim etiketledi | Yorum sayısı |
|---|---|
| İnsan | 100 |
| Yapay zekâ (Claude), aynı kılavuzla | 200 |

İnsan ile yapay zekâ etiketleri arasındaki uyum, 100 yorumluk insan kümesinde ölçüldü:

| Küme | Aynı etiket | Cohen kappa |
|---|---|---|
| İlk 50, ilk bağımsız tur | %64 | 0,50 |
| İkinci 50, kılavuz netleştirildikten sonra | %70 | 0,54 |
| 100 yorumun son hâli (ilk 50'de ayrışanlar başka bir yapay zekâ etiketi görülerek gözden geçirildi; bağımsız değil) | %73 | 0,61 |

Uyum orta düzeydedir. En çok "Hesap ve kimlik" ile "Uygulama ve giriş" karışıyor. Bu yüzden gerçek veri sonuçları 100 insan etiketli yorumda ayrıca verilecek; 200 yapay zekâ etiketli yorumdaki sayılar ikincil sayılmalı. Bazı birimlerde yalnızca birkaç örnek var.

Tablodaki satırlar [data/etiket/uyum/](data/etiket/uyum/) dosyalarından yeniden hesaplanır, örneğin:

```bash
python src/uyum.py data/etiket/uyum/parca2_birinci.csv data/etiket/uyum/parca2_yapay_zeka.csv
```

## Veri

Kaynaklar, lisanslar ve sınırlar: [data/README.md](data/README.md).
