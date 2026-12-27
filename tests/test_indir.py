import csv
import hashlib

import pytest

from indir import KAYNAKLAR, YORUM_SUTUNLARI, Kaynak, indir


def kaynak_olustur(tmp_path, icerik: bytes, **ek) -> Kaynak:
    dosya = tmp_path / "uzak.csv"
    dosya.write_bytes(icerik)
    ek.setdefault("ozet", hashlib.sha256(icerik).hexdigest())
    return Kaynak("veri.csv", dosya.as_uri(), "sha256", **ek)


def test_dogru_ozetli_dosya_kaydedilir(tmp_path):
    kaynak = kaynak_olustur(tmp_path, b"a,b\n1,2\n")
    assert indir(kaynak, tmp_path / "raw").read_bytes() == b"a,b\n1,2\n"


def test_ozet_tutmazsa_dosya_birakilmaz(tmp_path):
    kaynak = kaynak_olustur(tmp_path, b"bozuk", ozet="0" * 64)
    with pytest.raises(ValueError, match="özet"):
        indir(kaynak, tmp_path / "raw")
    assert list((tmp_path / "raw").iterdir()) == []


def test_ikinci_calistirmada_yeniden_indirmez(tmp_path):
    kaynak = kaynak_olustur(tmp_path, b"veri")
    indir(kaynak, tmp_path / "raw")
    (tmp_path / "uzak.csv").unlink()
    assert indir(kaynak, tmp_path / "raw").read_bytes() == b"veri"


def test_kullanici_bilgisi_saklanmaz(tmp_path):
    icerik = (
        "review_id,user_name,user_image,bank_name,score,content,at_utc\n"
        '1,Ayşe,https://ornek/foto,BankaA,1,"açılmıyor,\nhata veriyor",2025-01-01\n'
    ).encode()
    kaynak = kaynak_olustur(tmp_path, icerik, sutunlar=YORUM_SUTUNLARI)
    hedef = indir(kaynak, tmp_path / "raw")
    with hedef.open(encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    assert list(satirlar[0]) == list(YORUM_SUTUNLARI)
    assert satirlar[0]["content"] == "açılmıyor,\nhata veriyor"
    assert "Ayşe" not in hedef.read_text(encoding="utf-8")
    assert [p.name for p in (tmp_path / "raw").iterdir()] == ["veri.csv"]


def test_yorum_dosyasi_sutun_secimiyle_tanimli():
    yorum = next(k for k in KAYNAKLAR if k.ad == "banka_yorumlari.csv")
    assert yorum.sutunlar == YORUM_SUTUNLARI
    assert "user_name" not in YORUM_SUTUNLARI
