# Türkçe banka mesajı yönlendirme

> **English summary:** Routing Turkish banking customer messages to the right team. The project compares a TF-IDF baseline with BERTurk and measures how well a model trained on machine-translated data holds up on real app-store reviews. Macro F1 is 0.97 on translated test data but accuracy falls to 21% on 100 human-labelled reviews; adding 600 real (AI-labelled) reviews raises it to 61% (TF-IDF) and 65% (BERTurk).

## Soru

Müşteriden gelen Türkçe bir mesaj hangi birime gitmeli ve çeviri veriyle eğitilen bir model, gerçek müşteri mesajında ne kadar ayakta kalır?

## Kısa cevap

- Çeviri test verisinde basit model 10 birimde **0,97 makro F1** alıyor.
- Aynı model insan etiketli 100 gerçek yorumda yalnızca **%21** doğru. Her mesaja en sık birimi demek %48 veriyor.
- 600 gerçek yorum (yapay zekâ etiketli) ekleyince doğruluk **%61**'e, BERTurk ile **%65**'e çıkıyor. İki model arasındaki fark bu örneklemle kanıtlanmış değil.
- Emin olunmayanları insana bırakınca mesajların %57'si otomatik gidiyor ve bunların **%75**'i doğru. Hedef %85 idi, tutmadı.

## Sınırlar

- İnsan etiketli test yalnızca 100 yorum ve tek kişinin etiketi; aralıklar geniş, bazı birimlerde 1-3 örnek var.
- Eğitimdeki 600 gerçek yorumun etiketi yapay zekâya ait.
- Gerçek yorumlar destek mesajı değil: 1-2 yıldızlı, en az 8 kelimelik mağaza yorumları.
- Sistem yalnızca yönlendirir; cevap yazmaz, gerçek bir banka sistemine bağlı değildir.

## Proje yapısı

| Klasör | İçerik |
|---|---|
| `src/` | indirme, kontrol, eğitim, ölçüm, eşik |
| `app/` | demo |
| `data/` | birim eşlemesi, etiketleme kılavuzu ve etiketler (yorum metni yok) |
| `sonuclar/` | README'deki sayıların çıktığı dosyalar |
| `notebooks/` | BERTurk için Colab defterleri |
| `tests/` | testler |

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

Bu sonuçlar **makine çevirisi** veri üzerindedir. Gerçek yorumlardaki sonuçlar aşağıda. Tüm sayılar: [sonuclar/basit_model.json](sonuclar/basit_model.json).

## Çalıştırma

Python 3.11 veya üstü gerekir.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/indir.py              # ham veriyi data/raw/ altına indirir
python src/kontrol.py            # tekrar, çelişki ve sızıntı kontrolü
python src/egit.py               # basit modeli eğitir ve ölçer (yaklaşık 3 dakika)
python src/gercek.py             # gerçek yorum testi
python src/esik.py               # insana bırakma eşiği ve hata analizi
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

## Çeviriden gerçeğe

10 birimlik basit model, 100 insan etiketli gerçek yorumda:

| Eğitim verisi | Doğruluk | %95 aralık | Makro F1 |
|---|---|---|---|
| (kıyas) her mesaja "Uygulama ve giriş" | %48 | 39 - 58 | 0,07 |
| Yalnızca çeviri veri (18.856) | %21 | 13 - 29 | 0,18 |
| Yalnızca gerçek yorum (600) | %59 | 49 - 69 | 0,24 |
| Çeviri + gerçek (gerçek yorum 10 kat ağırlıklı) | %61 | 51 - 71 | 0,37 |

Çeviri veride 0,97 makro F1 alan yaklaşım gerçek yorumlarda her mesaja en sık birimi demekten kötü sonuç veriyor. Nedenleri: yorumların büyük kısmı uygulama sorunu (çeviri veride yalnızca "şifremi unuttum" var) ve "belirsiz" sınıfı hiç yok. 600 gerçek yorumun etiketi yapay zekâya aittir. Ağırlık bu 600 yorumda doğrulamayla seçildi; teste bakılmadı. Nadir birimlerde örnek çok az olduğu için makro F1 oynaktır. Tüm sayılar: [sonuclar/gercek_basit.json](sonuclar/gercek_basit.json). Çalıştırma: `python src/gercek.py`.

### BERTurk ile aynı test

Doğruluk / makro F1:

| Eğitim verisi | Basit, 100 insan | BERTurk, 100 insan | Basit, 200 yapay zekâ | BERTurk, 200 yapay zekâ |
|---|---|---|---|---|
| Yalnızca çeviri | %21 / 0,18 | %21 / 0,31 | %17 / 0,18 | %21 / 0,22 |
| Yalnızca gerçek (600) | %59 / 0,24 | %55 / 0,15 | %73 / 0,35 | %69 / 0,15 |
| Çeviri + gerçek | %61 / 0,37 | %65 / 0,50 | %73 / 0,49 | %83 / 0,65 |

- İnsan etiketli 100 yorumda BERTurk'ün üstünlüğü 4 puan; yeniden örneklemeyle %95 aralık -5 ile +13 arasında, yani **bu veriyle kanıtlanmış değil**.
- 200 yorumdaki fark daha büyük görünüyor, ama bu etiketler eğitimdeki 600 etiketle aynı yapay zekâdan geliyor. Model o etiketleyicinin alışkanlıklarını öğrenmiş olabilir; bu sütun iyimser okunmalı.
- BERTurk için gerçek yorum ağırlığı (10) basit modelde seçilen değerden alındı, ayrıca aranmadı. Tek tohum.

Sayılar: [sonuclar/gercek_berturk.json](sonuclar/gercek_berturk.json).

## Emin değilse insana bırak

Basit modelde güven ölçüsü, en yüksek iki sınıf skorunun farkıdır. Fark eşiğin altındaysa ya da model "belirsiz" derse mesaj insana gider. Eşik yalnızca 600 eğitim yorumunda, hedef doğruluk %85 olacak şekilde seçildi.

| Nerede ölçüldü | Otomatik yönlendirilen | Bunların doğruluğu |
|---|---|---|
| 600 eğitim yorumu (doğrulama) | %60 | %85 |
| 100 insan etiketli test | %57 | **%75** (%95 aralık 63 - 85) |
| 200 yapay zekâ etiketli test | %63 | %88 |

- **Hedef insan etiketinde tutmadı.** Eşik yapay zekâ etiketlerine göre seçildi ve aynı kaynaktan gelen 200 yorumda tutuyor. Olası neden, iki etiketleyicinin her mesajda aynı düşünmemesi (100 yorumda kappa 0,61). Bu bir tahmin, ayrıca sınanmadı.
- Hedefi %90'a yükseltmek insan testinde yalnızca %77 veriyor ve otomatik pay %44'e iniyor.
- Gerçek kullanımdan önce eşik, insan etiketli ayrı bir doğrulama kümesinde seçilmeli.

### Hatalar nerede?

- İnsan testinde otomatik giden 14 yanlışın 10'u "Uygulama ve giriş" birimine gitti. Verinin yarısı bu sınıf olduğu için model kararsız kaldığında oraya kayıyor.
- En sık karışma "Hesap ve kimlik" → "Uygulama ve giriş" (14 yorumun 9'u; BERTurk'te 7'si). "Giremiyorum, doğrulama kodu gelmiyor" türü mesajlarda sınır kılavuzda da ince.
- 17 belirsiz yorumun yalnızca 6'sı tanınıyor.
- Az örnekli birimler (döviz, sanal kart, nakit) çoğunlukla kaçıyor; bu testte her birinde en çok 3 yorum var.
- Mesaj uzunluğu belirgin fark yaratmıyor (6-15 kelime %62, 16+ %60).

Bu test kümesi artık incelendi: bu bulgulara göre yapılacak bir iyileştirme yeni bir test kümesiyle ölçülmeli. Sayılar: [sonuclar/esik.json](sonuclar/esik.json). Çalıştırma: `python src/esik.py`.

## Demo

Mesajı yazın; birimi ya da "insana bırak" kararını ve skorları görün. Model ve eşik yukarıda ölçülenle aynıdır.

```
python src/indir.py
pip install -r requirements-demo.txt
python app/demo.py
```

Model açılışta eğitilir ve tarayıcıda `http://127.0.0.1:7860` adresinde açılır. Yazılan mesajlar diske kaydedilmez.

## Veri

Kaynaklar, lisanslar ve sınırlar: [data/README.md](data/README.md).

## Lisans

Kod [MIT](LICENSE) lisanslıdır. Veri kaynakları kendi lisanslarına tabidir: [data/README.md](data/README.md).
