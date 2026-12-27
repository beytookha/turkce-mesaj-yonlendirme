# Veri kaynakları

Ham veri repoya konmaz; `python src/indir.py` komutu `data/raw/` altına indirir ve özet değerlerini doğrular.

| Dosya | Kaynak | Lisans |
|---|---|---|
| `banking77_tr_egitim.parquet`, `banking77_tr_test.parquet` | [yeniguno/banking77-tr-expanded](https://huggingface.co/datasets/yeniguno/banking77-tr-expanded) | CC BY 4.0 |
| `banka_yorumlari.csv` | Kılınç, M. (2025). *User Reviews of Leading Mobile Banking Applications in Türkiye*. [doi:10.5281/zenodo.16947563](https://doi.org/10.5281/zenodo.16947563) | CC BY 4.0 (yükleyenin beyanı) |

## Bilinmesi gerekenler

- Banking77-TR, uzmanların etiketlediği İngilizce [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) veri setinin (CC BY 4.0) **makine çevirisidir**. Her cümle iki kez geçer: düz çeviri ve yazım hatalı hâli.
- Yorum verisi uygulama mağazasından toplanmıştır. İndirme sırasında yalnızca yorum numarası, banka, puan, metin ve tarih saklanır; kullanıcı adı ve profil fotoğrafı bağlantısı atılır.
- Repoya yorum metni eklenmez.
