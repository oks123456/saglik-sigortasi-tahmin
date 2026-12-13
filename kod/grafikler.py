"""Veriyi tanıma grafikleri (keşifsel veri analizi).

Çalıştırma:  python grafikler.py
Çıktılar:    grafikler/ klasörüne PNG dosyaları, sonuclar/veri_ozeti.txt
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ayarlar import (
    BOLGE_TR,
    GRAFIK_KLASORU,
    HEDEF,
    SONUC_KLASORU,
    TURKCE_AD,
    veriyi_yukle,
)

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
SIGARA_RENK = {"no": "#2b6cb0", "yes": "#c53030"}
SIGARA_ETIKET = {"no": "Sigara içmeyen", "yes": "Sigara içen"}


def kaydet(fig, ad):
    yol = GRAFIK_KLASORU / ad
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)
    print("  kaydedildi:", yol.name)


def veri_ozeti(df):
    satirlar = [
        f"Satır sayısı: {len(df)}",
        f"Sütun sayısı: {df.shape[1]}",
        f"Eksik değer sayısı: {int(df.isna().sum().sum())}",
        f"Tekrar eden satır sayısı: {int(df.duplicated().sum())}",
        "",
        "Sayısal sütunların özeti:",
        df.describe().round(2).to_string(),
        "",
        "Sigara kullanımına göre ortalama ücret ($):",
        df.groupby("smoker")[HEDEF].mean().round(0).to_string(),
        "",
        "Bölgelere göre ortalama ücret ($):",
        df.groupby("region")[HEDEF].mean().round(0).to_string(),
    ]
    metin = "\n".join(satirlar)
    (SONUC_KLASORU / "veri_ozeti.txt").write_text(metin, encoding="utf-8")
    print(metin)


def ucret_dagilimi(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df[HEDEF], bins=40, color="#2b6cb0", edgecolor="white")
    ax.set_title("Yıllık sigorta ücretlerinin dağılımı")
    ax.set_xlabel(TURKCE_AD[HEDEF])
    ax.set_ylabel("Kişi sayısı")
    kaydet(fig, "01_ucret_dagilimi.png")


def sigara_ucret(df):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    gruplar = [df.loc[df.smoker == s, HEDEF] for s in ("no", "yes")]
    kutu = ax.boxplot(gruplar, patch_artist=True, widths=0.5)
    ax.set_xticks([1, 2], [SIGARA_ETIKET["no"], SIGARA_ETIKET["yes"]])
    for yama, s in zip(kutu["boxes"], ("no", "yes")):
        yama.set_facecolor(SIGARA_RENK[s])
        yama.set_alpha(0.6)
    ax.set_title("Sigara kullanımına göre sigorta ücreti")
    ax.set_ylabel(TURKCE_AD[HEDEF])
    kaydet(fig, "02_sigara_ucret.png")


def dagilim_grafigi(df, sutun, dosya, baslik):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in ("no", "yes"):
        alt = df[df.smoker == s]
        ax.scatter(alt[sutun], alt[HEDEF], s=14, alpha=0.6, color=SIGARA_RENK[s], label=SIGARA_ETIKET[s])
    ax.set_title(baslik)
    ax.set_xlabel(TURKCE_AD[sutun])
    ax.set_ylabel(TURKCE_AD[HEDEF])
    ax.legend(frameon=False)
    kaydet(fig, dosya)


def bolge_cocuk(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    bolge = df.groupby("region")[HEDEF].mean().sort_values()
    axes[0].barh([BOLGE_TR[b] for b in bolge.index], bolge.values, color="#2b6cb0")
    axes[0].set_title("Bölgeye göre ortalama ücret")
    axes[0].set_xlabel("Ortalama ücret ($)")
    cocuk = df.groupby("children")[HEDEF].mean()
    axes[1].bar(cocuk.index.astype(str), cocuk.values, color="#2f855a")
    axes[1].set_title("Çocuk sayısına göre ortalama ücret")
    axes[1].set_xlabel("Çocuk sayısı")
    axes[1].set_ylabel("Ortalama ücret ($)")
    kaydet(fig, "05_bolge_cocuk.png")


def korelasyon(df):
    sayisal = df.assign(
        sex=(df.sex == "male").astype(int),
        smoker=(df.smoker == "yes").astype(int),
    )[["age", "sex", "bmi", "children", "smoker", HEDEF]]
    kor = sayisal.corr()
    etiketler = ["Yaş", "Cinsiyet\n(erkek)", "BMI", "Çocuk", "Sigara", "Ücret"]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(kor, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(etiketler)), etiketler)
    ax.set_yticks(range(len(etiketler)), etiketler)
    for i in range(len(etiketler)):
        for j in range(len(etiketler)):
            ax.text(j, i, f"{kor.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(kor.iloc[i, j]) > 0.5 else "black")
    ax.set_title("Değişkenler arası korelasyon")
    fig.colorbar(im, ax=ax, shrink=0.8)
    kaydet(fig, "06_korelasyon.png")


def uc_boyutlu(df):
    """Hocanın istediği 3 boyutlu grafik: yaş × BMI × ücret."""
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    for s in ("no", "yes"):
        alt = df[df.smoker == s]
        ax.scatter(alt.age, alt.bmi, alt[HEDEF], s=10, alpha=0.6, color=SIGARA_RENK[s], label=SIGARA_ETIKET[s])
    ax.set_xlabel("Yaş")
    ax.set_ylabel("BMI")
    ax.set_zlabel("Ücret ($)", labelpad=14)
    ax.set_title("Yaş × BMI × Sigorta ücreti")
    ax.view_init(elev=20, azim=-60)
    ax.legend(loc="upper left")
    kaydet(fig, "07_uc_boyutlu.png")


def main():
    df = veriyi_yukle()
    print("Veri özeti çıkarılıyor...")
    veri_ozeti(df)
    print("\nGrafikler çiziliyor...")
    ucret_dagilimi(df)
    sigara_ucret(df)
    dagilim_grafigi(df, "age", "03_yas_ucret.png", "Yaşa göre sigorta ücreti")
    dagilim_grafigi(df, "bmi", "04_bmi_ucret.png", "BMI'ye göre sigorta ücreti")
    bolge_cocuk(df)
    korelasyon(df)
    uc_boyutlu(df)
    print("\nTamamlandı.")


if __name__ == "__main__":
    main()
