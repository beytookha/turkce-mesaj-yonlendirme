# Birim eşlemesi

`birimler.csv`, Banking77'deki 77 niyeti bir bankadaki destek birimlerine bağlar. Niyet adları [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) veri setindendir (CC BY 4.0); birim ataması bu projeye aittir.

## Atama kuralı (öncelik sırasıyla)

1. Yetkisiz işlem ya da kayıp kart/telefon: **Güvenlik, kayıp ve çalıntı**
2. Sanal ve mobil kart ürünleri: **Sanal ve mobil kart**
3. Unutulan uygulama şifresi, açılmayan uygulama, giriş hatası: **Uygulama ve giriş sorunları**
4. Diğerlerinde sorunun yaşandığı kanal (havale, ATM, bakiye yükleme, kart ödemesi); o kanalın ücret ve kurları da aynı birime gider
5. **Döviz** yalnızca genel kur soruları ve uygulama içi döviz bozdurma içindir

Kart PIN'i işlemleri **Kart başvuru ve yönetimi** birimindedir.

## Tartışmalı atamalar

| Niyet | Seçilen | Diğer makul seçenek |
|---|---|---|
| `card_swallowed` | Güvenlik | Nakit ve ATM |
| `card_linking` | Kart başvuru ve yönetimi | Güvenlik (bulunan kartı yeniden ekleme) |
| `card_payment_wrong_exchange_rate` | Kart ödemeleri ve iade | Döviz |
| `wrong_exchange_rate_for_cash_withdrawal` | Nakit ve ATM | Döviz |
| `balance_not_updated_after_cheque_or_cash_deposit` | Bakiye yükleme | Nakit ve ATM |
| `virtual_card_not_working` | Sanal ve mobil kart | Kart ödemeleri ve iade |
| `country_support` | Hesap ve kimlik | ayrı bir bilgi birimi |
