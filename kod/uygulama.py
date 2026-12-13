"""Sağlık Sigortası Maliyeti – Karar Destek Sistemi (masaüstü uygulaması).

Çalıştırma:  python uygulama.py
Önce egitim.py çalıştırılmış olmalı (modeller/ ve sonuclar/ klasörleri dolu olmalı).

Sekmeler:
  1. Tahmin       – kişi bilgileri, en iyi 3 model + Voting + Stacking tahmini,
                    tahmin aralığı, "ne olur?" senaryoları, yüksek maliyet riski
  2. Kıyaslama    – 10 yöntemin sonuç tablosu ve grafiği
  3. Grafikler    – veri ve analiz grafikleri
"""
import json
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import pandas as pd
from PIL import Image, ImageTk

from ayarlar import (
    BOLGE_TR,
    GRAFIK_KLASORU,
    MODEL_KLASORU,
    SONUC_KLASORU,
    bmi_hesapla,
    veriyi_yukle,
)
from grafik_yorumlari import GRAFIKLER

LACIVERT = "#0f2a4a"
MAVI = "#2b6cb0"
YESIL = "#2f855a"
KIRMIZI = "#c53030"
ACIK = "#f0f4f8"
YAZI = ("Segoe UI", 10)


def bmi_sinifi(bmi):
    if bmi < 18.5:
        return "Zayıf"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Fazla kilolu"
    return "Obez"


def para(x):
    return f"{x:,.0f} $".replace(",", ".")


class Uygulama(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sağlık Sigortası Maliyeti – Karar Destek Sistemi")
        self.geometry("1280x860")
        self.state("zoomed")  # tam ekran açılır
        self.minsize(1000, 680)
        self.configure(bg="white")

        self.hazir = self.yukle()
        if not self.hazir:
            self.destroy()
            return
        self.stil()
        self.baslik()
        defter = ttk.Notebook(self)
        defter.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.tahmin_sekmesi(defter)
        self.kiyas_sekmesi(defter)
        self.grafik_sekmesi(defter)

    # ------------------------------------------------------------------ veri
    def yukle(self):
        meta_yolu = SONUC_KLASORU / "meta.json"
        if not meta_yolu.exists():
            messagebox.showerror("Modeller bulunamadı",
                                 "Önce 'python egitim.py' komutunu çalıştırın.\n"
                                 "Bu komut modelleri eğitip 'modeller' klasörüne kaydeder.")
            return False
        self.meta = json.loads(meta_yolu.read_text(encoding="utf-8"))
        self.modeller = {m["ad"]: joblib.load(MODEL_KLASORU / m["dosya"]) for m in self.meta["uygulama_modelleri"]}
        s = self.meta["siniflandirma"]
        self.siniflandirici = joblib.load(MODEL_KLASORU / s["dosya"])
        self.tablo = pd.read_csv(SONUC_KLASORU / "model_karsilastirma.csv")
        return True

    def stil(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure("TNotebook", background="white", borderwidth=0)
        st.configure("TNotebook.Tab", font=("Segoe UI", 11, "bold"), padding=(18, 8))
        st.map("TNotebook.Tab", background=[("selected", LACIVERT)], foreground=[("selected", "white")])
        st.configure("TFrame", background="white")
        st.configure("TLabel", background="white", font=YAZI)
        st.configure("Treeview", font=YAZI, rowheight=26)
        st.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), background=ACIK)
        st.configure("Ana.TButton", font=("Segoe UI", 12, "bold"), padding=10, background=MAVI, foreground="white")
        st.map("Ana.TButton", background=[("active", LACIVERT)])

    def baslik(self):
        ust = tk.Frame(self, bg=LACIVERT, height=64)
        ust.pack(fill="x")
        tk.Label(ust, text="Sağlık Sigortası Maliyeti Tahmin Sistemi", bg=LACIVERT, fg="white",
                 font=("Segoe UI", 17, "bold")).pack(side="left", padx=18, pady=12)
        tk.Label(ust, text="En iyi 3: " + " · ".join(self.meta["en_iyi_3"]), bg=LACIVERT, fg="#bcccdc",
                 font=("Segoe UI", 10)).pack(side="right", padx=18)
        tk.Frame(self, bg="white", height=10).pack()

    # --------------------------------------------------------------- tahmin
    def tahmin_sekmesi(self, defter):
        sekme = ttk.Frame(defter)
        defter.add(sekme, text="  Tahmin  ")
        sol = tk.Frame(sekme, bg=ACIK, padx=18, pady=14)
        sol.pack(side="left", fill="y", padx=(0, 12), pady=10)
        sag = ttk.Frame(sekme)
        sag.pack(side="left", fill="both", expand=True, pady=10)

        tk.Label(sol, text="Kişi bilgileri", bg=ACIK, fg=LACIVERT, font=("Segoe UI", 13, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        self.yas = tk.IntVar(value=35)
        self.boy = tk.DoubleVar(value=170)
        self.kilo = tk.DoubleVar(value=75)
        self.cocuk = tk.IntVar(value=1)
        self.cinsiyet = tk.StringVar(value="Kadın")
        self.sigara = tk.StringVar(value="Hayır")
        self.bolge = tk.StringVar(value="Kuzeydoğu")

        def satir(r, etiket, arac):
            tk.Label(sol, text=etiket, bg=ACIK, font=YAZI).grid(row=r, column=0, sticky="w", pady=5)
            arac.grid(row=r, column=1, sticky="ew", pady=5, padx=(10, 0))

        satir(1, "Yaş", ttk.Spinbox(sol, from_=18, to=64, textvariable=self.yas, width=14))
        satir(2, "Boy (cm)", ttk.Spinbox(sol, from_=140, to=210, increment=1, textvariable=self.boy, width=14))
        satir(3, "Kilo (kg)", ttk.Spinbox(sol, from_=40, to=180, increment=1, textvariable=self.kilo, width=14))
        self.bmi_etiket = tk.Label(sol, text="", bg=ACIK, fg=MAVI, font=("Segoe UI", 10, "bold"))
        self.bmi_etiket.grid(row=4, column=0, columnspan=2, sticky="w", pady=(0, 6))
        satir(5, "Cinsiyet", ttk.Combobox(sol, textvariable=self.cinsiyet, values=["Kadın", "Erkek"], state="readonly", width=13))
        satir(6, "Çocuk sayısı", ttk.Spinbox(sol, from_=0, to=5, textvariable=self.cocuk, width=14))
        satir(7, "Sigara kullanımı", ttk.Combobox(sol, textvariable=self.sigara, values=["Hayır", "Evet"], state="readonly", width=13))
        satir(8, "Bölge (ABD)", ttk.Combobox(sol, textvariable=self.bolge, values=list(BOLGE_TR.values()), state="readonly", width=13))
        ttk.Button(sol, text="Tahmin Et", style="Ana.TButton", command=self.tahmin_et).grid(
            row=9, column=0, columnspan=2, sticky="ew", pady=(16, 6))
        tk.Label(sol, text="Not: Veri seti ABD'ye aittir.\nTahminler Türkiye fiyatlarını göstermez.",
                 bg=ACIK, fg="#7c5e10", font=("Segoe UI", 9), justify="left").grid(row=10, column=0, columnspan=2, sticky="w", pady=(10, 0))
        for v in (self.boy, self.kilo):
            v.trace_add("write", lambda *_: self.bmi_goster())
        self.bmi_goster()

        # Sağ taraf: sonuçlar
        self.ana_sonuc = tk.Label(sag, text="Bilgileri girip 'Tahmin Et' butonuna basın.", bg="white",
                                  fg=LACIVERT, font=("Segoe UI", 15, "bold"), justify="left", anchor="w")
        self.ana_sonuc.pack(fill="x", pady=(0, 2))
        self.aralik = tk.Label(sag, text="", bg="white", fg="#52606d", font=YAZI, anchor="w")
        self.aralik.pack(fill="x")
        self.risk = tk.Label(sag, text="", bg="white", font=("Segoe UI", 10, "bold"), anchor="w")
        self.risk.pack(fill="x", pady=(2, 10))

        ttk.Label(sag, text="Modellerin tahminleri", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.model_agaci = ttk.Treeview(sag, columns=("tahmin", "rmse", "r2"), show="tree headings", height=5)
        self.model_agaci.heading("#0", text="Model")
        self.model_agaci.heading("tahmin", text="Tahmin")
        self.model_agaci.heading("rmse", text="RMSE (5-katlı)")
        self.model_agaci.heading("r2", text="R²")
        self.model_agaci.column("#0", width=230)
        for c in ("tahmin", "rmse", "r2"):
            self.model_agaci.column(c, width=120, anchor="e")
        self.model_agaci.pack(fill="x", pady=(4, 12))

        ttk.Label(sag, text="Ne olur? senaryoları (ana model ile)", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.senaryo_agaci = ttk.Treeview(sag, columns=("tahmin", "fark"), show="tree headings", height=5)
        self.senaryo_agaci.heading("#0", text="Senaryo")
        self.senaryo_agaci.heading("tahmin", text="Tahmin")
        self.senaryo_agaci.heading("fark", text="Şu anki duruma göre fark")
        self.senaryo_agaci.column("#0", width=330)
        self.senaryo_agaci.column("tahmin", width=120, anchor="e")
        self.senaryo_agaci.column("fark", width=170, anchor="e")
        self.senaryo_agaci.pack(fill="x", pady=(4, 0))

    def bmi_goster(self):
        try:
            bmi = bmi_hesapla(float(self.boy.get()), float(self.kilo.get()))
            self.bmi_etiket.config(text=f"BMI: {bmi:.1f}  ({bmi_sinifi(bmi)})")
        except (tk.TclError, ValueError, ZeroDivisionError):
            self.bmi_etiket.config(text="BMI: –")

    def kisi(self, **degisen):
        bolge_en = {v: k for k, v in BOLGE_TR.items()}
        k = {
            "age": int(self.yas.get()),
            "sex": "female" if self.cinsiyet.get() == "Kadın" else "male",
            "bmi": bmi_hesapla(float(self.boy.get()), float(self.kilo.get())),
            "children": int(self.cocuk.get()),
            "smoker": "yes" if self.sigara.get() == "Evet" else "no",
            "region": bolge_en[self.bolge.get()],
        }
        k.update(degisen)
        return pd.DataFrame([k])

    def tahmin_et(self):
        try:
            x = self.kisi()
            yas = int(x.age[0])
            if not 18 <= yas <= 64:
                raise ValueError("Yaş 18–64 arasında olmalı (veri setindeki aralık).")
            if not 10 <= x.bmi[0] <= 60:
                raise ValueError("Boy/kilo değerleri gerçekçi değil (BMI 10–60 arasında olmalı).")
        except (tk.TclError, ValueError) as h:
            messagebox.showwarning("Hatalı giriş", str(h) if isinstance(h, ValueError) else "Lütfen sayıları kontrol edin.")
            return

        # 1. Model tahminleri
        self.model_agaci.delete(*self.model_agaci.get_children())
        tahminler = {}
        for m in self.meta["uygulama_modelleri"]:
            t = float(self.modeller[m["ad"]].predict(x)[0])
            tahminler[m["ad"]] = t
            etiket = m["ad"] + ("  ★ ana model" if m["ad"] == self.meta["ana_model"] else "")
            self.model_agaci.insert("", "end", text=etiket,
                                    values=(para(t), para(m["RMSE"]), f"{m['R2']:.3f}"))

        ana = self.meta["ana_model"]
        ana_meta = next(m for m in self.meta["uygulama_modelleri"] if m["ad"] == ana)
        t = tahminler[ana]
        self.ana_sonuc.config(text=f"Tahmini yıllık sigorta maliyeti: {para(t)}")
        alt = max(0, t + ana_meta["hata_q10"])
        ust = t + ana_meta["hata_q90"]
        self.aralik.config(text=f"Olası aralık (%80): {para(alt)} – {para(ust)}   ·   Model: {ana}")

        # 2. Yüksek maliyet riski (ek sınıflandırma modeli)
        olasilik = float(self.siniflandirici.predict_proba(x)[0, 1])
        esik = self.meta["siniflandirma"]["esik"]
        if olasilik >= 0.5:
            self.risk.config(text=f"⚠ Yüksek maliyet grubu riski: %{olasilik*100:.0f}  (eşik: {para(esik)})", fg=KIRMIZI)
        else:
            self.risk.config(text=f"✓ Yüksek maliyet grubu riski: %{olasilik*100:.0f}  (eşik: {para(esik)})", fg=YESIL)

        # 3. Ne olur? senaryoları
        model = self.modeller[ana]
        senaryolar = []
        if x.smoker[0] == "yes":
            senaryolar.append(("Sigarayı bırakırsa", self.kisi(smoker="no")))
        else:
            senaryolar.append(("Sigaraya başlarsa", self.kisi(smoker="yes")))
        bmi = float(x.bmi[0])
        if bmi >= 25:
            senaryolar.append(("Kilosunu normal aralığa indirirse (BMI 24,9)", self.kisi(bmi=24.9)))
        elif bmi < 18.5:
            senaryolar.append(("Kilosunu normal aralığa çıkarırsa (BMI 18,5)", self.kisi(bmi=18.5)))
        if yas + 10 <= 64:
            senaryolar.append(("10 yıl sonra", self.kisi(age=yas + 10)))
        senaryolar.append(("Bir çocuğu daha olursa", self.kisi(children=min(5, int(x.children[0]) + 1))))
        if x.smoker[0] == "yes" and bmi >= 25:
            senaryolar.append(("Sigarayı bırakır ve kilo verirse", self.kisi(smoker="no", bmi=24.9)))

        self.senaryo_agaci.delete(*self.senaryo_agaci.get_children())
        for ad, xs in senaryolar:
            ts = float(model.predict(xs)[0])
            fark = ts - t
            isaret = "+" if fark >= 0 else "−"
            self.senaryo_agaci.insert("", "end", text=ad, values=(para(ts), f"{isaret}{para(abs(fark))}"))

    # ------------------------------------------------------------- kıyaslama
    def kiyas_sekmesi(self, defter):
        sekme = ttk.Frame(defter)
        defter.add(sekme, text="  Kıyaslama  ")
        ttk.Label(sekme, text=f"{self.meta['kat_sayisi']}-katlı çapraz doğrulama sonuçları (RMSE'ye göre sıralı)",
                  font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(10, 6))
        sutunlar = ("sira", "tur", "mae", "mse", "rmse", "r2")
        agac = ttk.Treeview(sekme, columns=sutunlar, show="tree headings", height=12)
        agac.heading("#0", text="Model")
        for c, b in zip(sutunlar, ("Sıra", "Tür", "MAE", "MSE", "RMSE", "R²")):
            agac.heading(c, text=b)
            agac.column(c, width=110, anchor="e")
        agac.column("#0", width=220)
        agac.tag_configure("ilk3", background="#e6f4ea")
        agac.tag_configure("topluluk", background="#efe9fb")
        tur_tr = {"hoca": "Hocanın verdiği", "ek": "Eklenen", "topluluk": "Topluluk"}
        for _, r in self.tablo.iterrows():
            etiket = "ilk3" if r["Model"] in self.meta["en_iyi_3"] else ("topluluk" if r["Tür"] == "topluluk" else "")
            agac.insert("", "end", text=r["Model"], tags=(etiket,),
                        values=(int(r["Sıra"]), tur_tr.get(r["Tür"], r["Tür"]), para(r["MAE"]),
                                f"{r['MSE']:.3e}", para(r["RMSE"]), f"{r['R2']:.3f}"))
        agac.pack(fill="x")
        ttk.Label(sekme, text="Yeşil: en iyi 3 tekil yöntem   ·   Mor: en iyi 3'ten kurulan topluluk modelleri (Voting, Stacking)",
                  foreground="#52606d").pack(anchor="w", pady=(4, 6))
        baslik, yorum = GRAFIKLER["08_model_karsilastirma.png"]
        self.yorum_kutusu(sekme, yorum).pack(side="bottom", fill="x", pady=(6, 0))
        ResimAlani(sekme, GRAFIK_KLASORU / "08_model_karsilastirma.png").pack(fill="both", expand=True)

    # -------------------------------------------------------------- grafikler
    def grafik_sekmesi(self, defter):
        sekme = ttk.Frame(defter)
        defter.add(sekme, text="  Grafikler  ")
        dosyalar = [d for d in GRAFIKLER if (GRAFIK_KLASORU / d).exists()]
        if not dosyalar:
            ttk.Label(sekme, text="Grafik bulunamadı. Önce grafikler.py ve egitim.py çalıştırılmalı.").pack(pady=20)
            return
        basliklar = [f"{i}. {GRAFIKLER[d][0]}" for i, d in enumerate(dosyalar, 1)]

        ust = ttk.Frame(sekme)
        ust.pack(fill="x", pady=(10, 6))
        secim = tk.StringVar(value=basliklar[0])
        ttk.Button(ust, text="◀ Önceki", command=lambda: kaydir(-1)).pack(side="left")
        kutu = ttk.Combobox(ust, textvariable=secim, values=basliklar, state="readonly",
                            width=55, font=("Segoe UI", 11))
        kutu.pack(side="left", padx=8)
        ttk.Button(ust, text="Sonraki ▶", command=lambda: kaydir(1)).pack(side="left")

        yorum = self.yorum_kutusu(sekme, "")
        yorum.pack(side="bottom", fill="x", pady=(6, 0))
        alan = ResimAlani(sekme)
        alan.pack(fill="both", expand=True)
        uc_boyut = UcBoyutluAlan(sekme)  # 3B grafik seçilince resmin yerine bu gösterilir

        def goster(*_):
            d = dosyalar[basliklar.index(secim.get())]
            yorum.metin.config(text=GRAFIKLER[d][1])
            if d == "07_uc_boyutlu.png":
                alan.pack_forget()
                uc_boyut.goster()
                uc_boyut.pack(fill="both", expand=True)
            else:
                uc_boyut.durdur()
                uc_boyut.pack_forget()
                alan.pack(fill="both", expand=True)
                alan.resim_degistir(GRAFIK_KLASORU / d)

        def kaydir(adim):
            i = (basliklar.index(secim.get()) + adim) % len(basliklar)
            secim.set(basliklar[i])
            goster()

        kutu.bind("<<ComboboxSelected>>", goster)
        goster()

    def yorum_kutusu(self, ebeveyn, metin):
        kutu = tk.Frame(ebeveyn, bg="#fff7e6", highlightbackground="#f0b429", highlightthickness=1)
        tk.Label(kutu, text="Yorum", bg="#fff7e6", fg="#7c5e10", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(8, 0))
        kutu.metin = tk.Label(kutu, text=metin, bg="#fff7e6", fg="#3e2c00", font=("Segoe UI", 11),
                              justify="left", anchor="w", wraplength=1000)
        kutu.metin.pack(fill="x", padx=12, pady=(2, 10))
        kutu.bind("<Configure>", lambda e: kutu.metin.config(wraplength=max(300, e.width - 30)))
        return kutu


class UcBoyutluAlan(tk.Frame):
    """Fareyle döndürülebilen, yakınlaştırılabilen 3 boyutlu grafik (yaş × BMI × ücret)."""

    GORUNUMLER = {"Başlangıç": (20, -60), "Yaş – Ücret (yandan)": (0, -90),
                  "BMI – Ücret (yandan)": (0, 0), "Yaş – BMI (üstten)": (90, -90)}

    # Otomatik tur rotası: (yükseklik açısı, yatay açı, yakınlık, açıklama)
    ROTA = [
        (20, -60, 1.25, "Genel görünüm: mavi = sigara içmeyen, kırmızı = sigara içen"),
        (2, -90, 1.3, "Yandan (yaş – ücret): yaş arttıkça ücret artıyor, sigara içenler üst katlarda"),
        (2, 0, 1.3, "Yandan (BMI – ücret): sigara içenlerde BMI 30'u geçince ücret sıçrıyor"),
        (88, -90, 1.2, "Üstten (yaş – BMI): kişilerin yaş ve BMI'ye göre dağılımı"),
        (30, 135, 1.45, "Arkadan, yakın: en üst kat = sigara içen ve BMI'si yüksek kişiler"),
        (20, 300, 1.25, "Genel görünüm"),
    ]
    GECIS_SN, BEKLE_SN, ADIM_MS = 3.0, 2.2, 15

    def __init__(self, ebeveyn):
        super().__init__(ebeveyn, bg="white")
        self.kuruldu = False
        self._tur = None

    def goster(self):
        if self.kuruldu:
            return
        self.kuruldu = True
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        df = veriyi_yukle()
        ust = tk.Frame(self, bg="white")
        ust.pack(fill="x", pady=(0, 4))
        tk.Label(ust, text="🖱  Sol tık + sürükle: döndür   ·   Sağ tık + sürükle ya da tekerlek: yakınlaştır",
                 bg="white", fg=MAVI, font=("Segoe UI", 10, "bold")).pack(side="left")
        for ad in reversed(list(self.GORUNUMLER)):
            ttk.Button(ust, text=ad, command=lambda a=ad: self.gorunum(a)).pack(side="right", padx=2)
        tk.Label(ust, text="Hazır görünümler:", bg="white", font=YAZI).pack(side="right", padx=(0, 4))
        self.tur_butonu = ttk.Button(ust, text="▶ Otomatik tur", command=self.tur_degistir)
        self.tur_butonu.pack(side="right", padx=(0, 14))
        self.aciklama = tk.Label(self, text="", bg="white", fg=LACIVERT, font=("Segoe UI", 12, "bold"))
        self.aciklama.pack(fill="x")

        import matplotlib
        matplotlib.rcParams["font.family"] = "Segoe UI"
        fig = Figure(figsize=(9, 6), dpi=100, facecolor="white")
        self.ax = fig.add_subplot(projection="3d")
        for s, renk, etiket in (("no", MAVI, "Sigara içmeyen"), ("yes", KIRMIZI, "Sigara içen")):
            alt = df[df.smoker == s]
            self.ax.scatter(alt.age, alt.bmi, alt.charges, s=12, alpha=0.6, color=renk, label=etiket,
                            depthshade=False)
        self.ax.set_xlabel("Yaş", labelpad=8)
        self.ax.set_ylabel("BMI", labelpad=8)
        self.ax.set_zlabel("Ücret ($)", labelpad=14)
        self.ax.set_title("Yaş × BMI × Sigorta ücreti", fontsize=13)
        self.ax.legend(loc="upper left")
        fig.subplots_adjust(left=0, right=1, bottom=0.02, top=0.95)
        self.tuval = FigureCanvasTkAgg(fig, master=self)
        self.tuval.get_tk_widget().pack(fill="both", expand=True)
        self.tuval.mpl_connect("scroll_event", self.tekerlek)
        self.tuval.mpl_connect("button_press_event", lambda _: self.durdur())
        self.gorunum("Başlangıç")

    # ---------------------------------------------------------- otomatik tur
    def tur_degistir(self):
        if self._tur:
            self.durdur()
        else:
            self.baslat()

    def baslat(self):
        import time
        self.tur_butonu.config(text="■ Turu durdur")
        self._saat = time.perf_counter
        self._baslangic = self._saat()
        self._kare()

    def _konum(self, t):
        """Turun t. saniyesindeki görünüm. Süreye göre hesaplandığı için bilgisayar
        yavaş da olsa tur aynı sürede tamamlanır (yalnızca kare sayısı azalır)."""
        parca = self.BEKLE_SN + self.GECIS_SN
        t %= parca * (len(self.ROTA) - 1)  # tur bitince baştan başlar
        i = int(t // parca)
        (e1, a1, z1, metin), (e2, a2, z2, _) = self.ROTA[i], self.ROTA[i + 1]
        k = max(0.0, (t - i * parca - self.BEKLE_SN) / self.GECIS_SN)
        k = k * k * (3 - 2 * k)  # yumuşak hızlanma/yavaşlama
        return e1 + (e2 - e1) * k, a1 + (a2 - a1) * k, z1 + (z2 - z1) * k, metin

    def _kare(self):
        elev, azim, zoom, metin = self._konum(self._saat() - self._baslangic)
        self.ax.view_init(elev=elev, azim=azim)
        self.zoom = zoom
        self.ax.set_box_aspect(None, zoom=zoom)
        if self.aciklama.cget("text") != metin:
            self.aciklama.config(text=metin)
        self.tuval.draw()  # çizim bitince sıradaki kare planlanır (olay kuyruğu şişmez)
        self._tur = self.after(self.ADIM_MS, self._kare)

    def durdur(self):
        if self._tur:
            self.after_cancel(self._tur)
            self._tur = None
        if self.kuruldu:
            self.tur_butonu.config(text="▶ Otomatik tur")
            self.aciklama.config(text="")

    def gorunum(self, ad):
        self.durdur()
        elev, azim = self.GORUNUMLER[ad]
        self.ax.view_init(elev=elev, azim=azim)
        self.zoom = 1.25
        self.ax.set_box_aspect(None, zoom=self.zoom)
        self.tuval.draw_idle()

    def tekerlek(self, olay):
        self.zoom = min(2.5, max(0.5, self.zoom * (1.1 if olay.button == "up" else 1 / 1.1)))
        self.ax.set_box_aspect(None, zoom=self.zoom)
        self.tuval.draw_idle()


class ResimAlani(tk.Frame):
    """Grafiği bulunduğu alana sığacak kadar büyüten (oranı koruyarak) resim alanı."""

    def __init__(self, ebeveyn, yol=None):
        super().__init__(ebeveyn, bg="white")
        self.etiket = tk.Label(self, bg="white")
        self.etiket.pack(fill="both", expand=True)
        self.asil = None
        self.foto = None
        self._bekleyen = None
        self.bind("<Configure>", self._boyut_degisti)
        if yol:
            self.resim_degistir(yol)

    def resim_degistir(self, yol):
        self.asil = Image.open(yol)
        self._ciz()

    def _boyut_degisti(self, _):
        if self._bekleyen:
            self.after_cancel(self._bekleyen)
        self._bekleyen = self.after(80, self._ciz)

    def _ciz(self):
        self._bekleyen = None
        if self.asil is None:
            return
        gen, yuk = self.winfo_width() - 8, self.winfo_height() - 8
        if gen < 50 or yuk < 50:
            return
        oran = min(gen / self.asil.width, yuk / self.asil.height)
        boyut = (max(1, int(self.asil.width * oran)), max(1, int(self.asil.height * oran)))
        self.foto = ImageTk.PhotoImage(self.asil.resize(boyut, Image.LANCZOS))
        self.etiket.config(image=self.foto)


if __name__ == "__main__":
    app = Uygulama()
    if app.hazir:
        app.mainloop()
