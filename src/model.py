"""Basit model: TF-IDF özellikleri ve doğrusal sınıflandırıcı."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.svm import LinearSVC

from kontrol import sadelestir

OZELLIKLER = ("kelime", "harf", "kelime+harf")


def model_kur(ozellik: str = "kelime+harf", c: float = 1.0) -> Pipeline:
    kelime = TfidfVectorizer(preprocessor=sadelestir, ngram_range=(1, 2), sublinear_tf=True)
    # Harf parçaları yazım hatasına ve Türkçe eklere karşı dayanıklılık sağlar.
    harf = TfidfVectorizer(preprocessor=sadelestir, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
    secenekler = {"kelime": (kelime,), "harf": (harf,), "kelime+harf": (kelime, harf)}
    return make_pipeline(make_union(*secenekler[ozellik]), LinearSVC(C=c))
