"""Model kıyaslama ve eğitim.

Çalıştırma:  python egitim.py
Ne yapar?
  1. 10 regresyon yöntemini 5-katlı çapraz doğrulama ile kıyaslar (MAE, MSE, RMSE, R²).
  2. RMSE'ye göre en iyi 3 yöntemi seçer; bu 3'ünden Voting ve Stacking topluluk modelleri kurar.
  3. Derste anlatılanlar (B): leave-one-out ile 5-katlı karşılaştırması, KNN'de Öklid ve Manhattan
     metrikleri, ek sınıflandırma görevi (karmaşıklık matrisi).
  4. Açıklama (C): özellik önemi, gerçek ve tahmin grafiği.
  5. Uygulamanın kullanacağı modelleri modeller/ klasörüne kaydeder.
"""
import json
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import GammaRegressor, LinearRegression, LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from ayarlar import (
    GIRDILER,
    GRAFIK_KLASORU,
    HEDEF,
    KAT_SAYISI,
    MODEL_KLASORU,
    RASTGELE,
    SONUC_KLASORU,
    TURKCE_AD,
    on_isleyici,
    veriyi_yukle,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

KFOLD = KFold(n_splits=KAT_SAYISI, shuffle=True, random_state=RASTGELE)
SKORLAR = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def boru(model):
    """Ön işleme + model. Ön işleme her katta yalnızca eğitim verisinden öğrenilir."""
    return Pipeline([("on_isleme", on_isleyici()), ("model", model)])


def modeller():
    """Kıyaslanacak 10 yöntem: hocanın verdiği 5 + ekip kararıyla eklenen 5."""
    return {
        # --- Hocanın verdiği yöntemler ---
        "Doğrusal Regresyon": ("hoca", boru(LinearRegression())),
        "Karar Ağacı": ("hoca", boru(DecisionTreeRegressor(random_state=RASTGELE))),
        "Random Forest": ("hoca", boru(RandomForestRegressor(n_estimators=300, random_state=RASTGELE, n_jobs=-1))),
        "Gradient Boosting": ("hoca", boru(GradientBoostingRegressor(random_state=RASTGELE))),
        # SVR'nin epsilon payı hedefin ölçeğine bağlı olduğu için hedef de ölçeklenir.
        "SVR": ("hoca", boru(TransformedTargetRegressor(regressor=SVR(C=10, epsilon=0.1), transformer=StandardScaler()))),
        # --- Eklenen yöntemler ---
        "XGBoost": ("ek", boru(XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                            subsample=0.9, random_state=RASTGELE, n_jobs=-1))),
        "Gamma GLM": ("ek", boru(GammaRegressor(alpha=0.01, max_iter=1000))),
        "Polinom Regresyon": ("ek", Pipeline([("on_isleme", on_isleyici()),
                                              ("polinom", PolynomialFeatures(degree=2, include_bias=False)),
                                              ("model", LinearRegression())])),
        "Ridge": ("ek", boru(Ridge(alpha=1.0))),
        "KNN": ("ek", boru(KNeighborsRegressor(n_neighbors=7, metric="euclidean"))),
    }


def capraz_dogrula(ad, tur, model, X, y):
    bas = time.perf_counter()
    s = cross_validate(model, X, y, cv=KFOLD, scoring=SKORLAR)
    return {
        "Model": ad,
        "Tür": tur,
        "MAE": -s["test_MAE"].mean(),
        "MSE": -s["test_MSE"].mean(),
        "RMSE": -s["test_RMSE"].mean(),
        "RMSE_std": s["test_RMSE"].std(),
        "R2": s["test_R2"].mean(),
        "Süre (sn)": time.perf_counter() - bas,
    }


def dosya_adi(ad):
    tablo = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU_")
    return ad.translate(tablo).lower() + ".joblib"


def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(GRAFIK_KLASORU / ad, dpi=150)
    plt.close(fig)
    print("  grafik:", ad)


# ---------------------------------------------------------------------------
# 1–2. Kıyaslama ve topluluk modelleri
# ---------------------------------------------------------------------------
def kiyasla(X, y):
    print(f"\n[1] 10 yöntem {KAT_SAYISI}-katlı çapraz doğrulama ile kıyaslanıyor...")
    satirlar = []
    hepsi = modeller()
    for ad, (tur, model) in hepsi.items():
        sonuc = capraz_dogrula(ad, tur, model, X, y)
        satirlar.append(sonuc)
        print(f"  {ad:<20} RMSE={sonuc['RMSE']:>9.0f}  MAE={sonuc['MAE']:>8.0f}  R²={sonuc['R2']:.3f}")

    tablo = pd.DataFrame(satirlar).sort_values("RMSE").reset_index(drop=True)
    en_iyi_3 = tablo["Model"].head(3).tolist()
    print("\n  En iyi 3 (RMSE'ye göre):", ", ".join(en_iyi_3))

    print("\n[2] En iyi 3 yöntemden Voting ve Stacking kuruluyor...")
    tahminciler = [(f"m{i}", clone(hepsi[ad][1])) for i, ad in enumerate(en_iyi_3, 1)]
    topluluklar = {
        "Voting (ilk 3)": VotingRegressor(tahminciler),
        "Stacking (ilk 3)": StackingRegressor(tahminciler, final_estimator=RidgeCV(), cv=KAT_SAYISI),
    }
    for ad, model in topluluklar.items():
        sonuc = capraz_dogrula(ad, "topluluk", model, X, y)
        satirlar.append(sonuc)
        print(f"  {ad:<20} RMSE={sonuc['RMSE']:>9.0f}  MAE={sonuc['MAE']:>8.0f}  R²={sonuc['R2']:.3f}")

    tablo = pd.DataFrame(satirlar).sort_values("RMSE").reset_index(drop=True)
    tablo.insert(0, "Sıra", range(1, len(tablo) + 1))
    tablo.round(4).to_csv(SONUC_KLASORU / "model_karsilastirma.csv", index=False, encoding="utf-8-sig")
    return tablo, en_iyi_3, hepsi, topluluklar


def kiyas_grafigi(tablo, en_iyi_3):
    renk = []
    for _, r in tablo.iterrows():
        if r["Model"] in en_iyi_3:
            renk.append("#2f855a")
        elif r["Tür"] == "topluluk":
            renk.append("#6b46c1")
        else:
            renk.append("#9fb3c8")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sirali = tablo.iloc[::-1]
    axes[0].barh(sirali["Model"], sirali["RMSE"], color=renk[::-1])
    axes[0].set_title("RMSE (küçük olan daha iyi)")
    axes[0].set_xlabel("RMSE ($)")
    axes[1].barh(sirali["Model"], sirali["R2"], color=renk[::-1])
    axes[1].set_title("R² (1'e yakın olan daha iyi)")
    axes[1].set_xlim(min(0, sirali["R2"].min()), 1)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color="#2f855a", label="En iyi 3"),
                            Patch(color="#6b46c1", label="Topluluk (ilk 3)"),
                            Patch(color="#9fb3c8", label="Diğer")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    fig.suptitle(f"10 yöntemin {KAT_SAYISI}-katlı çapraz doğrulama sonuçları", fontsize=14)
    kaydet(fig, "08_model_karsilastirma.png")


# ---------------------------------------------------------------------------
# B. Derste anlatılanlar
# ---------------------------------------------------------------------------
def loo_karsilastir(X, y, hepsi):
    """Leave-one-out ile 5-katlı çapraz doğrulama. LOO'da her kişi tek tek test edilir
    (1338 kez eğitim), bu yüzden yalnızca hızlı modellerde uygulanır."""
    print("\n[3] Leave-one-out ile 5-katlı çapraz doğrulama karşılaştırılıyor (biraz sürebilir)...")
    satirlar = []
    for ad in ["Doğrusal Regresyon", "Ridge", "Polinom Regresyon", "KNN"]:
        model = hepsi[ad][1]
        for yontem, cv in (("5-katlı", KFOLD), ("Leave-one-out", LeaveOneOut())):
            bas = time.perf_counter()
            tahmin = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
            satirlar.append({
                "Model": ad, "Yöntem": yontem,
                "MAE": mean_absolute_error(y, tahmin),
                "RMSE": np.sqrt(mean_squared_error(y, tahmin)),
                "R2": r2_score(y, tahmin),
                "Eğitim sayısı": KAT_SAYISI if yontem == "5-katlı" else len(y),
                "Süre (sn)": time.perf_counter() - bas,
            })
        print(f"  {ad}: tamam")
    tablo = pd.DataFrame(satirlar)
    tablo.round(4).to_csv(SONUC_KLASORU / "loo_karsilastirma.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    pivot_rmse = tablo.pivot(index="Model", columns="Yöntem", values="RMSE")
    pivot_sure = tablo.pivot(index="Model", columns="Yöntem", values="Süre (sn)")
    pivot_rmse.plot.bar(ax=axes[0], color=["#2b6cb0", "#b7791f"], rot=0)
    axes[0].set_title("RMSE: neredeyse aynı")
    axes[0].set_ylabel("RMSE ($)")
    axes[0].set_xlabel("")
    pivot_sure.plot.bar(ax=axes[1], color=["#2b6cb0", "#b7791f"], rot=0, logy=True)
    axes[1].set_title("Süre: LOO çok daha yavaş (log ölçek)")
    axes[1].set_ylabel("Saniye")
    axes[1].set_xlabel("")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=9)
        ax.legend(frameon=False)
    fig.suptitle("Leave-one-out ve 5-katlı çapraz doğrulama", fontsize=14)
    kaydet(fig, "12_loo_karsilastirma.png")
    return tablo


def knn_metrik(X, y):
    """Derste anlatılan metrik kavramı: KNN'de Öklid ve Manhattan uzaklığı."""
    print("\n[4] KNN'de Öklid ve Manhattan metrikleri karşılaştırılıyor...")
    satirlar = []
    for metrik, tr in (("euclidean", "Öklid"), ("manhattan", "Manhattan")):
        for k in (3, 5, 7, 9, 11, 15):
            model = boru(KNeighborsRegressor(n_neighbors=k, metric=metrik))
            s = cross_validate(model, X, y, cv=KFOLD, scoring=SKORLAR)
            satirlar.append({"Metrik": tr, "k": k, "RMSE": -s["test_RMSE"].mean(),
                             "MAE": -s["test_MAE"].mean(), "R2": s["test_R2"].mean()})
    tablo = pd.DataFrame(satirlar)
    tablo.round(4).to_csv(SONUC_KLASORU / "knn_metrik.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for tr, renk in (("Öklid", "#2b6cb0"), ("Manhattan", "#c53030")):
        alt = tablo[tablo.Metrik == tr]
        ax.plot(alt.k, alt.RMSE, marker="o", color=renk, label=tr)
    ax.set_title("KNN: uzaklık metriğine ve komşu sayısına göre hata")
    ax.set_xlabel("Komşu sayısı (k)")
    ax.set_ylabel("RMSE ($)")
    ax.legend(frameon=False)
    kaydet(fig, "11_knn_metrik.png")
    en_iyi = tablo.loc[tablo.RMSE.idxmin()]
    print(f"  En iyi: {en_iyi.Metrik}, k={int(en_iyi.k)}, RMSE={en_iyi.RMSE:.0f}")
    return tablo


def siniflandirma(X, y):
    """Ek görev: 'Yüksek maliyetli müşteri mi?' (ücret üst %25'lik dilimde mi?)."""
    print("\n[5] Ek sınıflandırma görevi: yüksek maliyetli müşteri mi?")
    esik = float(np.percentile(y, 75))
    y_sinif = (y > esik).astype(int)
    skf = StratifiedKFold(n_splits=KAT_SAYISI, shuffle=True, random_state=RASTGELE)
    siniflayicilar = {
        "Lojistik Regresyon": boru(LogisticRegression(max_iter=1000)),
        "Random Forest": boru(RandomForestClassifier(n_estimators=300, random_state=RASTGELE, n_jobs=-1)),
    }
    satirlar = []
    for ad, model in siniflayicilar.items():
        s = cross_validate(model, X, y_sinif, cv=skf, scoring=["accuracy", "precision", "recall", "f1"])
        satirlar.append({"Model": ad,
                         "Doğruluk": s["test_accuracy"].mean(),
                         "Kesinlik": s["test_precision"].mean(),
                         "Duyarlılık": s["test_recall"].mean(),
                         "F1": s["test_f1"].mean()})
        print(f"  {ad:<20} doğruluk={satirlar[-1]['Doğruluk']:.3f}  F1={satirlar[-1]['F1']:.3f}")
    tablo = pd.DataFrame(satirlar).sort_values("F1", ascending=False)
    tablo.round(4).to_csv(SONUC_KLASORU / "siniflandirma.csv", index=False, encoding="utf-8-sig")

    en_iyi_ad = tablo.iloc[0]["Model"]
    en_iyi = siniflayicilar[en_iyi_ad]
    tahmin = cross_val_predict(en_iyi, X, y_sinif, cv=skf)
    km = confusion_matrix(y_sinif, tahmin)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(km, display_labels=["Normal", "Yüksek maliyet"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(f"Karmaşıklık matrisi – {en_iyi_ad}\n(eşik: {esik:,.0f} $)")
    kaydet(fig, "13_karmasiklik_matrisi.png")

    en_iyi.fit(X, y_sinif)
    joblib.dump(en_iyi, MODEL_KLASORU / "siniflandirici.joblib")
    return tablo, esik, en_iyi_ad


# ---------------------------------------------------------------------------
# C. Açıklama grafikleri
# ---------------------------------------------------------------------------
def ozellik_onemi(X, y, ad, model):
    """Permütasyon önemi: bir bilgi karıştırılınca hata ne kadar artıyor?"""
    print(f"\n[6] Özellik önemi hesaplanıyor ({ad})...")
    X_eg, X_te, y_eg, y_te = train_test_split(X, y, test_size=0.2, random_state=RASTGELE)
    m = clone(model).fit(X_eg, y_eg)
    sonuc = permutation_importance(m, X_te, y_te, n_repeats=15, random_state=RASTGELE,
                                   scoring="neg_root_mean_squared_error")
    onem = pd.Series(sonuc.importances_mean, index=[TURKCE_AD[c] for c in X.columns]).sort_values()
    onem.round(2).to_csv(SONUC_KLASORU / "ozellik_onemi.csv", encoding="utf-8-sig", header=["RMSE artışı ($)"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(onem.index, onem.values, color="#2b6cb0")
    ax.set_title(f"Maliyeti en çok ne etkiliyor? ({ad})")
    ax.set_xlabel("Bilgi karıştırıldığında hatadaki artış (RMSE, $)")
    kaydet(fig, "10_ozellik_onemi.png")
    return onem


def gercek_tahmin(y, tahmin, ad):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y, tahmin, s=10, alpha=0.5, color="#2b6cb0")
    sinir = [0, max(y.max(), tahmin.max())]
    axes[0].plot(sinir, sinir, color="#c53030", lw=1.5, label="Mükemmel tahmin")
    axes[0].set_xlabel("Gerçek ücret ($)")
    axes[0].set_ylabel("Tahmin ($)")
    axes[0].set_title("Gerçek ve tahmin edilen ücret")
    axes[0].legend(frameon=False)
    axes[1].hist(y - tahmin, bins=50, color="#2f855a", edgecolor="white")
    axes[1].set_xlabel("Hata = gerçek − tahmin ($)")
    axes[1].set_ylabel("Kişi sayısı")
    axes[1].set_title("Hataların dağılımı")
    fig.suptitle(f"{ad} – çapraz doğrulama tahminleri", fontsize=14)
    kaydet(fig, "09_gercek_tahmin.png")


# ---------------------------------------------------------------------------
# 7. Uygulama için modelleri kaydetme
# ---------------------------------------------------------------------------
def uygulama_modellerini_kaydet(X, y, tablo, en_iyi_3, hepsi, topluluklar):
    print("\n[7] Uygulama modelleri tüm veriyle eğitilip kaydediliyor...")
    secilenler = [(ad, hepsi[ad][1]) for ad in en_iyi_3] + list(topluluklar.items())
    kayit = []
    for ad, model in secilenler:
        # Tahmin aralığı için: çapraz doğrulamadaki hataların %10 ve %90'lık dilimleri
        oof = cross_val_predict(model, X, y, cv=KFOLD)
        hata = y - oof
        if ad == en_iyi_3[0]:
            gercek_tahmin(y, oof, ad)
        nihai = clone(model).fit(X, y)
        dosya = dosya_adi(ad)
        joblib.dump(nihai, MODEL_KLASORU / dosya)
        satir = tablo[tablo.Model == ad].iloc[0]
        kayit.append({
            "ad": ad, "dosya": dosya,
            "tur": "topluluk" if ad in topluluklar else "tekil",
            "RMSE": float(satir.RMSE), "MAE": float(satir.MAE), "R2": float(satir.R2),
            "hata_q10": float(np.percentile(hata, 10)),
            "hata_q90": float(np.percentile(hata, 90)),
        })
        print(f"  kaydedildi: {dosya}")
    return kayit


def main():
    df = veriyi_yukle()
    X, y = df[GIRDILER], df[HEDEF]

    tablo, en_iyi_3, hepsi, topluluklar = kiyasla(X, y)
    kiyas_grafigi(tablo, en_iyi_3)
    loo = loo_karsilastir(X, y, hepsi)
    knn = knn_metrik(X, y)
    sinif, esik, sinif_ad = siniflandirma(X, y)
    ozellik_onemi(X, y, en_iyi_3[0], hepsi[en_iyi_3[0]][1])
    kayit = uygulama_modellerini_kaydet(X, y, tablo, en_iyi_3, hepsi, topluluklar)

    # Uygulamada önerilen ana model: topluluk ya da tekil, hangisinin RMSE'si en düşükse
    ana = min(kayit, key=lambda m: m["RMSE"])["ad"]
    meta = {
        "olusturma": time.strftime("%Y-%m-%d %H:%M"),
        "kat_sayisi": KAT_SAYISI,
        "en_iyi_3": en_iyi_3,
        "ana_model": ana,
        "uygulama_modelleri": kayit,
        "siniflandirma": {"esik": esik, "model": sinif_ad, "dosya": "siniflandirici.joblib"},
        "veri": {"satir": int(len(df)), "ucret_min": float(y.min()), "ucret_max": float(y.max())},
    }
    (SONUC_KLASORU / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ ÖZET ================")
    print(tablo[["Sıra", "Model", "Tür", "MAE", "RMSE", "R2"]].round(3).to_string(index=False))
    print(f"\nEn iyi 3 yöntem (RMSE'ye göre): {', '.join(en_iyi_3)}")
    print(f"Uygulamada önerilen ana model: {ana}")
    print("Sonuçlar: sonuclar/ · Grafikler: grafikler/ · Modeller: modeller/")


if __name__ == "__main__":
    main()
