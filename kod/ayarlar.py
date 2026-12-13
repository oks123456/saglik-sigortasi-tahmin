"""Projenin ortak ayarları: klasörler, sütunlar, veri yükleme ve ön işleme.

Diğer bütün dosyalar (grafikler.py, egitim.py, uygulama.py) buradan okur.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---- Klasörler -------------------------------------------------------------
PROJE = Path(__file__).resolve().parent.parent
VERI_DOSYASI = PROJE / "veri" / "insurance.csv"
MODEL_KLASORU = PROJE / "modeller"
GRAFIK_KLASORU = PROJE / "grafikler"
SONUC_KLASORU = PROJE / "sonuclar"

for klasor in (MODEL_KLASORU, GRAFIK_KLASORU, SONUC_KLASORU):
    klasor.mkdir(parents=True, exist_ok=True)

# ---- Sütunlar --------------------------------------------------------------
SAYISAL = ["age", "bmi", "children"]
KATEGORIK = ["sex", "smoker", "region"]
GIRDILER = SAYISAL + KATEGORIK
HEDEF = "charges"

# Grafiklerde ve arayüzde kullanılan Türkçe adlar
TURKCE_AD = {
    "age": "Yaş",
    "bmi": "Vücut kitle indeksi (BMI)",
    "children": "Çocuk sayısı",
    "sex": "Cinsiyet",
    "smoker": "Sigara kullanımı",
    "region": "Bölge",
    "charges": "Yıllık sigorta ücreti ($)",
}
BOLGE_TR = {
    "northeast": "Kuzeydoğu",
    "northwest": "Kuzeybatı",
    "southeast": "Güneydoğu",
    "southwest": "Güneybatı",
}
CINSIYET_TR = {"female": "Kadın", "male": "Erkek"}
SIGARA_TR = {"yes": "Evet", "no": "Hayır"}

RASTGELE = 42  # Sonuçların her çalıştırmada aynı çıkması için sabit tohum
KAT_SAYISI = 5  # Hocanın derste anlattığı k-katlı çapraz doğrulama (k = 5)


def veriyi_yukle() -> pd.DataFrame:
    """insurance.csv dosyasını okur ve sütunları kontrol eder."""
    if not VERI_DOSYASI.exists():
        raise FileNotFoundError(
            f"Veri dosyası bulunamadı: {VERI_DOSYASI}\n"
            "Kaggle'dan insurance.csv dosyasını indirip 'veri' klasörüne koyun."
        )
    df = pd.read_csv(VERI_DOSYASI)
    eksik_sutun = set(GIRDILER + [HEDEF]) - set(df.columns)
    if eksik_sutun:
        raise ValueError(f"Veri dosyasında beklenen sütunlar yok: {eksik_sutun}")
    return df


def on_isleyici() -> ColumnTransformer:
    """Sayısal sütunları ölçekler, kategorik sütunları 0/1 sütunlarına çevirir.

    Bu adım her modelin Pipeline'ının içinde yer alır; böylece çapraz
    doğrulamada ölçekleme yalnızca eğitim parçasından öğrenilir (test
    verisinin bilgisi eğitime sızmaz).
    """
    return ColumnTransformer(
        [
            ("sayisal", StandardScaler(), SAYISAL),
            ("kategorik", OneHotEncoder(drop="first"), KATEGORIK),
        ]
    )


def bmi_hesapla(boy_cm: float, kilo_kg: float) -> float:
    """BMI = kilo (kg) / boy² (m)."""
    boy_m = boy_cm / 100
    return kilo_kg / (boy_m * boy_m)
