"""Uygulamadaki grafiklerin başlıkları ve kısa yorumları.

Yorumlar insurance.csv (1338 kişi) ve egitim.py sonuçlarına göre yazıldı.
Ekip yorumları değiştirmek isterse yalnızca bu dosyayı düzenlemesi yeterli.
Dosya adı -> (başlık, yorum)
"""

GRAFIKLER = {
    "01_ucret_dagilimi.png": (
        "Sigorta ücretlerinin dağılımı",
        "Ücretler sağa çarpık: çoğu kişi düşük ücret öderken az sayıda kişi çok yüksek ücret ödüyor. "
        "Ortanca (medyan) ücret yaklaşık 9.382 $, ortalama ise 13.270 $; ortalamayı yukarı çeken bu "
        "yüksek ücretli küçük grup. Kişilerin yalnızca %12'si 30.000 $'ın üzerinde ödüyor.",
    ),
    "02_sigara_ucret.png": (
        "Sigara kullanımına göre ücret",
        "Veri setindeki en güçlü etki: sigara içenler ortalama 32.050 $, içmeyenler 8.434 $ ödüyor, "
        "yani yaklaşık 4 kat fark var. Sigara ile ücret arasındaki korelasyon 0,79; diğer bütün "
        "değişkenlerden çok daha yüksek.",
    ),
    "03_yas_ucret.png": (
        "Yaşa göre ücret",
        "Yaş arttıkça ücret düzenli olarak artıyor. Noktalar üç ayrı bant oluşturuyor: en alttaki bant "
        "sigara içmeyenler, en üstteki bant sigara içenler, ortadaki bant ise ikisinin karışımı. Yani aynı "
        "yaştaki iki kişi arasındaki büyük farkı asıl sigara belirliyor.",
    ),
    "04_bmi_ucret.png": (
        "BMI'ye göre ücret",
        "Sigara içmeyenlerde BMI'nin etkisi küçük. Sigara içenlerde ise BMI 30'u (obezite sınırı) "
        "geçince ücret sıçrıyor: sigara içen ve BMI'si 30'un altında olanlar ortalama 21.363 $, "
        "30 ve üzeri olanlar 41.558 $ ödüyor. Sigara ve kilo birlikte etki ediyor.",
    ),
    "05_bolge_cocuk.png": (
        "Bölgeye ve çocuk sayısına göre ortalama ücret",
        "Bölgeler arasında küçük farklar var; en yüksek ortalama Güneydoğu'da (14.735 $). Çocuk sayısının "
        "net bir etkisi görünmüyor: 2–3 çocuklularda ortalama biraz yüksek, 5 çocuklu kişi sayısı çok az "
        "olduğu için o grubun ortalaması güvenilir değil.",
    ),
    "06_korelasyon.png": (
        "Değişkenler arası korelasyon",
        "Ücretle en güçlü ilişki sigarada (0,79), sonra yaş (0,30) ve BMI (0,20) geliyor. Cinsiyet (0,06) "
        "ve çocuk sayısının (0,07) ilişkisi çok zayıf. Girdiler birbiriyle güçlü ilişkili değil; bu, "
        "modeller için iyi bir durum.",
    ),
    "07_uc_boyutlu.png": (
        "3 boyutlu grafik: Yaş × BMI × Ücret",
        "Mavi noktalar (sigara içmeyenler) alt katmanda yaşla birlikte yavaşça yükseliyor. Kırmızı "
        "noktalar (sigara içenler) iki kata ayrılıyor: BMI'si yüksek olanlar en üst katta. Grafik, üç "
        "etkinin (yaş, BMI, sigara) birlikte nasıl çalıştığını tek bakışta gösteriyor.",
    ),
    "08_model_karsilastirma.png": (
        "10 yöntemin kıyaslanması",
        "RMSE'ye göre en iyi 3 yöntem XGBoost, Gradient Boosting ve Polinom Regresyon. Bu üçünü "
        "birleştiren Voting ve Stacking modelleri biraz daha da iyi sonuç verdi (RMSE ≈ 4.506 $, R² = 0,857). "
        "Ağaç tabanlı boosting yöntemleri, sigara × BMI gibi birlikte etkileri kendiliğinden yakalayabildiği "
        "için öne çıkıyor.",
    ),
    "09_gercek_tahmin.png": (
        "Gerçek ve tahmin edilen ücret",
        "Noktaların çoğu kırmızı çizginin (mükemmel tahmin) üzerinde ve hataların büyük kısmı sıfır "
        "çevresinde. Çizginin altında ayrı duran küçük bir grup var: model bu kişilerin ücretini "
        "5.000–20.000 $ kadar düşük tahmin ediyor. Veride bu yüksek ücretleri açıklayan bir bilgi "
        "(örneğin kronik hastalık) bulunmadığı için hiçbir model bunları tam yakalayamıyor.",
    ),
    "10_ozellik_onemi.png": (
        "Maliyeti en çok ne etkiliyor?",
        "Bir bilgi karıştırılınca hatanın ne kadar arttığına bakıldı. Sigara bilgisi karıştırılınca hata "
        "yaklaşık 11.186 $ artıyor; sonra BMI (3.382 $) ve yaş (2.590 $) geliyor. Çocuk sayısı, bölge ve "
        "cinsiyetin etkisi neredeyse yok.",
    ),
    "11_knn_metrik.png": (
        "KNN: Öklid ve Manhattan metrikleri",
        "Derste anlatılan iki uzaklık metriği karşılaştırıldı. Manhattan metriği her komşu sayısında "
        "Öklid'den daha iyi sonuç verdi; en iyisi k = 5 ile RMSE ≈ 6.462 $. Komşu sayısı arttıkça hata "
        "büyüyor, çünkü model çok farklı kişilerin ortalamasını almaya başlıyor.",
    ),
    "12_loo_karsilastirma.png": (
        "Leave-one-out ve 5-katlı çapraz doğrulama",
        "Derste anlatılan iki yöntem neredeyse aynı hata değerlerini verdi. Leave-one-out modeli 1338 kez, "
        "5-katlı ise yalnızca 5 kez eğitiyor; bu yüzden leave-one-out çok daha yavaş. Bu veri için 5-katlı "
        "çapraz doğrulama yeterli ve verimli.",
    ),
    "13_karmasiklik_matrisi.png": (
        "Karmaşıklık matrisi (yüksek maliyetli müşteri mi?)",
        "Ek sınıflandırma görevi: ücreti en yüksek %25'lik dilimde (16.640 $ üzeri) olanlar 'yüksek maliyet' "
        "sayıldı. Lojistik Regresyon %92,6 doğruluk verdi. Model 'yüksek maliyet' dediğinde büyük oranda "
        "haklı (kesinlik %93), ama yüksek maliyetlilerin bir kısmını kaçırıyor (duyarlılık %76).",
    ),
}
