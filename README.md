# Sağlık Sigortası Maliyeti Tahmin Sistemi

**Yapay Zekaya Giriş II · Dönem Projesi (2. vize)**

Kişinin yaşı, cinsiyeti, boyu ve kilosu (BMI), çocuk sayısı, sigara kullanımı ve bölgesinden **yıllık sağlık sigortası maliyetini tahmin eden** masaüstü karar destek sistemi. 10 regresyon algoritması 5-katlı çapraz doğrulama ile MAE, MSE, RMSE ve R² metrikleriyle kıyaslandı. En iyi 3 algoritma ve bunlardan kurulan topluluk modelleri uygulamada kullanılıyor.

![Uygulama – tahmin ekranı](ekran_goruntuleri/tahmin.png)

## Ekip

| Üye | Görev |
|---|---|
| Sevde | Grup başkanı: koordinasyon, birleştirme ve test, sunum |
| Rümeysa | Araştırmacı (veri): veri setinin incelenmesi ve görselleştirme |
| Irmak | Araştırmacı (yöntem): algoritmalar, metrikler, sonuçların yorumu |
| Okan | Yazılımcı (modelleme): ön işleme, model eğitimi ve kıyaslama |
| Ömer | Yazılımcı (arayüz): masaüstü karar destek uygulaması |

## Veri seti

- **Kaynak:** Kaggle, *Medical Cost Personal Datasets* (verinin aslı: Brett Lantz, *Machine Learning with R*). Dosya: `veri/insurance.csv`
- **Boyut:** 1338 kişi, 7 sütun, eksik değer yok
- **Girdiler (6):** `age` (yaş), `sex` (cinsiyet), `bmi` (vücut kitle indeksi), `children` (çocuk sayısı), `smoker` (sigara), `region` (bölge)
- **Hedef:** `charges`, yıllık sigorta ücreti ($). Sürekli bir sayı olduğu için problem bir **regresyon** problemidir.

## Yöntem

1. **Ön işleme:** Kategorik sütunlar one-hot kodlama ile 0/1'e çevrildi, sayısal sütunlar standartlaştırıldı. Veri sızıntısı olmaması için hepsi bir `Pipeline` içinde yapıldı.
2. **Algoritmalar (10):**
   - Doğrusal Regresyon, Karar Ağacı, Random Forest, Gradient Boosting, SVR
   - XGBoost, Gamma GLM, Polinom Regresyon, Ridge, KNN
3. **Değerlendirme:** 5-katlı çapraz doğrulama; MAE, MSE, RMSE ve R². Sıralama **RMSE**'ye göre yapıldı (büyük hataları daha çok cezalandırdığı için).
4. **Topluluk modelleri:** En iyi 3 algoritmadan Voting (ortalama) ve Stacking modelleri kuruldu.
5. **Ek analizler:**
   - Leave-one-out ile 5-katlı çapraz doğrulamanın karşılaştırılması
   - KNN'de Öklid ve Manhattan metriklerinin karşılaştırılması
   - Özellik önemi
   - "Yüksek maliyetli müşteri" sınıflandırması (karmaşıklık matrisi ile)

## Sonuçlar

5-katlı çapraz doğrulama ortalamaları ($):

| Sıra | Model | MAE | RMSE | R² |
|---|---|---|---|---|
| – | Voting (ilk 3) | 2.526 | 4.506 | 0,857 |
| – | Stacking (ilk 3) | 2.509 | 4.511 | 0,857 |
| **1** | **XGBoost** | 2.535 | 4.561 | 0,854 |
| **2** | **Gradient Boosting** | 2.536 | 4.569 | 0,853 |
| **3** | **Polinom Regresyon** | 2.913 | 4.834 | 0,835 |
| 4 | Random Forest | 2.694 | 4.871 | 0,834 |
| 5 | SVR | 2.595 | 4.904 | 0,832 |
| 6 | Doğrusal Regresyon | 4.203 | 6.077 | 0,740 |
| 7 | Ridge | 4.212 | 6.078 | 0,740 |
| 8 | Karar Ağacı | 3.110 | 6.639 | 0,695 |
| 9 | KNN | 4.151 | 6.981 | 0,664 |
| 10 | Gamma GLM | 4.237 | 7.204 | 0,637 |

**En iyi 3 algoritma:** XGBoost, Gradient Boosting ve Polinom Regresyon. Seçim **RMSE**'ye göre yapıldı; **R²** de aynı sıralamayı veriyor. Uygulamada ana model, bu üçünün ortalamasını alan **Voting** modelidir.

**Önemli bulgular:**
- Maliyeti en çok **sigara** etkiliyor: içenler ortalama 32.050 $, içmeyenler 8.434 $ ödüyor, yaklaşık 4 kat fark var.
- Sigarayı sırasıyla **BMI** ve **yaş** izliyor. Sigara içen ve BMI'si 30'un üzerinde olanlar ortalama 41.558 $ ödüyor.
- Boosting yöntemleri sigara × BMI etkileşimini kendiliğinden öğrendiği için öne çıktı.

Tüm grafikler `grafikler/`, tablolar `sonuclar/` klasöründe.

## Masaüstü uygulaması

- **Tahmin:**
  - Bilgiler girilir (BMI, boy ve kilodan otomatik hesaplanır).
  - En iyi 3 model ile Voting ve Stacking tahminleri gösterilir.
  - %80 olasılıklı tahmin aralığı ve yüksek maliyet riski verilir.
  - "Ne olur?" senaryoları sunulur: sigarayı bırakırsa, kilo verirse, 10 yıl sonra.
- **Kıyaslama:** Bütün modellerin sonuç tablosu ve grafiği.
- **Grafikler:** 13 grafik ve yorumları. 3 boyutlu grafik fareyle döndürülebilir; "Otomatik tur" seçeneği de var.

## Çalıştırma

Python 3.10 veya üstü gerekir.

```
pip install -r requirements.txt
```

Uygulamayı açmak için `Uygulamayi_Ac.bat` dosyasına çift tıklayın ya da:

```
cd kod
python uygulama.py
```

Eğitilmiş modeller `modeller/` klasöründe hazır olduğu için uygulama doğrudan açılır. Analizi baştan çalıştırmak için (`kod` klasöründe):

```
python grafikler.py   # veri özeti ve 7 veri grafiği
python egitim.py      # 10 algoritmanın kıyaslanması, topluluk modelleri, ek analizler, modellerin kaydı
```

Windows'ta `python` komutu çalışmazsa yerine `py` yazın.

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `kod/` | `ayarlar.py` (ortak ayarlar ve ön işleme), `grafikler.py`, `egitim.py`, `uygulama.py`, `grafik_yorumlari.py` |
| `veri/` | `insurance.csv` |
| `modeller/` | Kaydedilmiş modeller (`.joblib`) |
| `grafikler/` | 13 grafik |
| `sonuclar/` | Kıyaslama tabloları (`.csv`) ve özetler |
| `ekran_goruntuleri/` | Uygulama ekran görüntüleri |

## Kullanılan araçlar

Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib · Tkinter · joblib. Kodlama aşamasında, ders kapsamında izin verildiği şekilde yapay zeka araçlarından yararlanılmıştır.
