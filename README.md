# VibroDiag — Dişli Kutusu Titreşim Analizi ve Arıza Teşhis Sistemi

Krank Mili → Ara Mil → Pervane Şaftı dişli kutusu için **titreşim tabanlı arıza
teşhis uygulaması**. Makine öğrenmesi **kullanılmaz**: her sonuç kinematik
hesaplamalar, sinyal işleme ve açıkça yazılmış kural setleriyle deterministik
olarak üretilir; her bulgu "hangi dişli / hangi şaft" ve "neden" bilgisini taşır.

---

## 1. Hızlı başlangıç

```bash
pip install -r requirements.txt

# Sentetik test verisi üret (Ara Mil dişlisinde lokal çatlak)
python -m vibrodiag.cli simulate --out data/sim.f32 --duration 60 \
       --rpm 1200 --rpm-end 1400 --fault local_crack:Z2:1.2

# Komut satırından analiz + trend CSV
python -m vibrodiag.cli analyze --data data/sim.f32 --rpm data/sim.rpm.csv --csv trend.csv

# Grafik arayüz
python run.py --data data/sim.f32 --rpm data/sim.rpm.csv
```

Arayüzde üstteki gezinti grafiği kaydın **tamamını** gösterir: taralı bölgeyle
analiz aralığını seçer, imleçle hangi bloğun spektrumlarına bakacağınızı
belirlersiniz (§7). Yalnızca bir aralığı komut satırından analiz etmek için:

```bash
python -m vibrodiag.cli analyze --data data/sim.f32 --rpm data/sim.rpm.csv \
       --t-start 12.4 --t-end 88.2

python -m vibrodiag.cli lod --data data/sim.f32   # zaman ekseni piramidini incele
```

Kinematik frekansları görmek için:

```bash
python -m vibrodiag.cli info --rpm 1800
```

---

## 2. Sistem ve kinematik

| Büyüklük | Değer |
|---|---|
| İvmeölçer | 3 eksen (X, Y, Z), $F_s$ = 10 kHz |
| Tahrik | Krank Mili (giriş) → Ara Mil → Pervane Şaftı (çıkış) |
| Z1 (krank dişlisi) | 29 diş |
| Z2 (ara mil dişlisi) | 31 diş |
| Z3 (pervane şaftı dişlisi) | 49 diş |
| Devir girişi | Düşük örnekleme hızlı krank devri (RPM) serisi |

Türetilen frekanslar:

```
f_rot1 = RPM / 60
f_rot2 = f_rot1 · (29/31)
f_rot3 = f_rot2 · (31/49) = f_rot1 · (29/49)
GMF1   = f_rot1 · 29
GMF2   = f_rot2 · 31 = f_rot3 · 49
```

### Dişli düzeni: üç dişlilik ara dişli (idler) treni

Sistemde **üç dişli** vardır: krank üzerinde Z1=29, ara mil üzerinde Z2=31,
pervane şaftı üzerinde Z3=49. Ara mildeki tek dişli **her iki kademeye de**
girer (Z1 ile ve Z3 ile kavraşır) — klasik ara dişli (idler) treni.

Bunun iki kaçınılmaz sonucu vardır:

1. **Devir oranı ara dişliden bağımsızdır**: `f_rot3 = f_rot1 · (29/49)`.
   Ara dişlinin diş sayısı toplam orana girmez, yalnızca kendi devrini
   belirler. Şartnamedeki oran budur ve uygulama bunu birebir üretir.
2. **İki kademenin kavrama frekansı ÇAKIŞIR**: `GMF1 = GMF2 = f_rot1 · 29`.
   Ara dişli her iki kavramada da aynı dişleri kullandığı için fiziksel
   olarak tek bir kavrama frekansı vardır. (Şartnamedeki `GMF2 = f_rot2 · 49`
   ifadesi bir yazım hatasıdır: bir kavrama frekansı daima *o mil üzerindeki*
   dişlinin diş sayısıyla çarpılır; 49 dişli dişli ara milde değil pervane
   şaftındadır. `f_rot2 · 49` hiçbir fiziksel bileşene karşılık gelmez.)

Uygulama bu çakışmayı gizlemez: `gearbox.gmf_degenerate` ile bildirir ve her
rapora not düşer. Kademe ayrımı GMF genliğinden yapılamayacağı için, **hangi
dişlinin hatalı olduğu TSA yalıtımı, yan bant aralığı ve zarf spektrumu payı
ile belirlenir** (bkz. §5) — doğrulama testlerinde üç dişli için de ayrı ayrı
%100 doğru atıf sağlanmıştır.

Farklı bir mimariye (ara milde iki ayrı dişli bulunan bileşik tren) geçilirse
tek parametre yeterlidir; tüm oranlar, order'lar ve kurallar otomatik uyarlanır:

```python
GearboxConfig()                          # üç dişlilik ara dişli treni (varsayılan)
GearboxConfig(stage2_pinion_teeth=17)    # ara milde ayrı 17 dişli çıkış pinyonu
```

---

## 3. Sinyal işleme hattı

```
 memmap ham veri (5–10 GB, diskte kalır)
        │
        ├─▶ blok planı (krank turu cinsinden, örtüşmeli)
        │
        ▼
 [1] Açısal yeniden örnekleme (Order Tracking)
        │   θ(t) = ∫ RPM/60 dt  (tacho serisinde bir kez, PCHIP ile her yere)
        │   eşit açısal ızgara → ters dönüşüm → kübik enterpolasyon
        │   + açısal aliasing öncesi alçak geçiren filtre
        ▼
 [2] TSA — şaft başına (S1, S2, S3)
        │   diğer şaftların artıkları LS ile temizlenir (kritik, bkz. §6)
        ▼
 [3] Ayrıştırma: Regular / Difference / Residual  (tam bin maskeleri)
        ▼
 [4] Sağlık indeksleri: RMS, Peak, Crest, Kurtosis,
        │                FM0, FM4, M6A, M8A, NA4*, SLF, ER
        ▼
 [5] Fast Kurtogram → optimum (f_c, BW) → Hilbert zarfı
        │   zarf krank açısına yeniden örneklenir → ORDER ekseninde zarf spektrumu
        ▼
 [6] Kural tabanlı çıkarım motoru → bulgular + sağlık skoru
```

### Ayrıştırma tanımları

| Sinyal | İçerik |
|---|---|
| **Regular** | f_rot harmonikleri + GMF harmonikleri |
| **Difference** | TSA − Regular |
| **Residual** | Difference − (GMF çevresindeki f_rot aralıklı yan bantlar) |

> Literatürdeki (Zakrajsek/Decker) adlandırmada bu iki ismin yeri değişiktir;
> şartnamedeki adlandırma korunmuş, indeks formülleri (FM4 → difference,
> NA4* → residual) literatürdeki gibi bırakılmıştır.

### Değişken devir (run-up / coast-down / dalgalanma)

Uygulama **sabit devir varsaymaz**; tüm analiz açı tanım bölgesinde yapılır.
Doğrulama, 60 s içinde 600 → 3000 d/dk süpüren bir run-up ile yapıldı:

| Senaryo | Sonuç |
|---|---|
| Run-up 600→3000, sağlıklı | **Hiçbir blokta uyarı yok** |
| Run-up 600→3000, Z1 çatlak | Blokların ≥%90'ında **Krank Dişlisi** işaretlendi |
| Coast-down 2400→700, Z3 çatlak | Blokların ≥%90'ında **Pervane Şaftı Dişlisi** |
| Dalgalı 1200±120 d/dk, Z2 çatlak | Tüm bloklarda **Ara Mil Dişlisi** |
| GMF tepe konumu (658→2981 d/dk) | **Sapma 0.000 order** |

Bunu mümkün kılan iki mekanizma:

* **Order tracking** — bloklar zamana değil *krank turuna* göre kesilir
  (her blok tam 32 tur). Devir değişse de bileşenler spektrumda sabit order'da
  kalır; TSA anlamını korur.
* **Hız kovası bazlı temel çizgiler** — NA4\* ve tüm trend indeksleri, %10
  genişlikteki devir kovalarında ayrı ayrı biriktirilir. Bu olmasaydı devir
  yükseldikçe analiz bandı genişleyeceği için artık varyansı doğal olarak
  büyür, NA4\* paydası "hasar var" sanılarak dondurulur ve **sağlıklı bir
  run-up hasar gibi görünürdü** (ölçüm: 56 bloğun 47'sinde yanlış bulgu →
  düzeltmeden sonra 0).

Ek olarak, güçlü bir lokal hasarın darbeleri komşu dişlilerin TSA'sında da
zayıf iz bırakır (TSA senkron olmayan darbeleri ~1/√N oranında bastırır, yok
etmez). Kural motoru bu ikincil bulguları hasar skoruna göre karşılaştırır;
lider dişlinin yarısının altında kalanları "TSA sızıntısı" olarak işaretleyip
bir kademe düşürür ve gerekçesine lider dişlinin adını yazar.

---

## 4. Sağlık indeksleri

| İndeks | Tanım | Sağlıklı referans | Neyi yakalar |
|---|---|---|---|
| **FM0** | PP(TSA) / Σ A(n·GMF) | ~2–3 | Büyük diş kırığı / kopma |
| **FM4** | kurtosis(difference) | ≈ 3 | Erken lokal diş çatlağı |
| **M6A** | N²·Σd⁶/(Σd²)³ | ≈ 15 | Pitting / mikro çatlak |
| **M8A** | N³·Σd⁸/(Σd²)⁴ | ≈ 105 | Pitting (daha duyarlı, daha gürültülü) |
| **NA4\*** | m₄(residual) / (dondurulmuş temel varyans)² | ≈ 3 | Hasar ilerlemesi trendi |
| **SLF** | Σ yan bant genliği / Σ GMF genliği | < 0.1 | Modülasyon (lokal hasar) |
| **ER** | σ(difference) / σ(regular) | < 0.3 | Genel bozulma |

**NA4\***: standart NA4'ün paydası her blokta güncellenir ve hasar ilerledikçe
indeks doygunlaşır. NA4\* paydayı, hasar belirtisi görüldüğü anda (varyans temel
çizginin 1.5 katını aştığında) **dondurur**; böylece indeks hasar büyüdükçe
artmaya devam eder.

**M6A/M8A tek başına teşhis tetiklemez.** 6. ve 8. dereceden momentlerin örnek
varyansı çok büyüktür ve sağlıklı gürültüde de eşik aşabilirler; bu yüzden
yalnızca **destekleyici kanıt** olarak kullanılırlar (birincil tetikleyiciler
FM4 ve NA4\*).

---

## 5. Kural tabanlı çıkarım motoru

| Kural | Teşhis | Tetikleme koşulu |
|---|---|---|
| **R1** | Şaft Balanssızlığı | Radyal 1x f_rot / toplam RMS > %60 **ve** 2x baskın değil |
| **R2** | Şaft Eğikliği / Kaçıklık | 2x/1x ≥ 0.5 **veya** eksenel/radyal 1x ≥ 0.5 |
| **R3** | Genel Diş Yüzeyi Aşınması | GMF genliği yükseliyor **ve** RMS artıyor **ve** FM4 ≈ 3 |
| **R4** | Lokal Diş Çatlağı | FM4 > 4.5 **veya** NA4\* > 5 (+ M6A/M8A/SLF destekleyici) |
| **R5** | İlerlemiş Diş Kırığı | {FM0 yüksek, SLF > 0.6, zarfta f_rot baskın} → en az 2/3 |
| **R6** | Darbeli titreşim (destekleyici) | Crest / Kurtosis / Spectral Kurtosis yüksek |

### Hangi dişli arızalı?

Teşhis üç bağımsız kanıtı birleştirir:

1. **TSA yalıtımı** — her dişlinin indeksleri, o dişlinin bağlı olduğu şaftın
   TSA sinyalinden hesaplanır. TSA, o şaftla senkron olmayan her şeyi bastırır.
2. **Yan bant aralığı** — GMF çevresindeki yan bantların aralığı
   (f_rot1 / f_rot2 / f_rot3) hangi dişlinin modülasyon ürettiğini söyler.
3. **Zarf spektrumu payı** — her şaftın ilk 4 dönüş harmoniği toplanır ve
   şaftlar arasında normalize edilir; gerçek modülasyonda ilgili şaft belirgin
   şekilde öne geçer (sağlıklı durumda paylar birbirine yakındır).

Örnek çıktı:

```
GENEL DURUM: ALARM  (Sağlık skoru: 53/100)
------------------------------------------------------------
DURUM: ALARM - Ara Mil Dişlisi (ara dişli) (Z=31, GMF1+GMF2): Lokal Diş Çatlağı / Erken Safha Hasar
  Neden: FM4 = 16.54 (eşik > 4.5) | NA4* = 18.49 (eşik > 5.0) | M6A = 425.2 | M8A = 13105.9
  Öneri: İlgili dişlinin diş dibi bölgesi endoskop ile kontrol edilmeli.
```

### Kalıcılık (persistence) filtresi

Titreşim indeksleri blok bazında doğal olarak saçılır; gerçek hasar ise
**kalıcıdır**. Bir bulgu, son 5 bloğun en az 3'ünde görülmediyse şiddeti bir
kademe düşürülür ve raporda "doğrulama bekleniyor" notu eklenir. Bu, tek
bloktaki istatistiksel sıçramaların alarm üretmesini engeller.

Tüm eşikler `vibrodiag/diagnosis/thresholds.py` içindedir ve JSON'dan
yüklenebilir:

```python
from vibrodiag.diagnosis.thresholds import Thresholds
th = Thresholds.load("esikler.json")
```

---

## 6. Büyük dosya mimarisi (5–10 GB)

Ölçüm — **2 GB dosya, 10.850 blok** (bkz. `scripts/benchmark_large.py`):

| Ölçüt | Değer |
|---|---|
| Dosya açma | **0.3 ms** (bellek eşleme) |
| `.tlod` piramidi üretimi | **9.3 s** (tek tarama) → **21 MB** = ham verinin **%1,0**'i |
| Tüm kaydın zaman alanı görünümü | **0,5 ms** → 1.272 nokta (4,6 saatlik kayıt) |
| 1 s'lik pencereye yakınlaşma | **0,4 ms** → 2.000 nokta |
| Blok başına analiz | **126 ms** (3 kanal, tam hat) |
| İşleme hızı | **11,3× gerçek zaman** |
| Özel bellek (Private_Dirty) | **152 MB — blok 0'dan 10.850'ye kadar SABİT** |
| Yerleşik bellek (VmRSS) | **~200 MB — blok sayısıyla artmıyor** |
| Blok özeti (skaler) | **292 B/blok** → 10.850 blok için **3,2 MB** |

Tüm kayıt için toplam **~200 MB**; hedeflenen 1 GB sınırının çok altında.

Mimari kararlar:

* **Veri diskte kalır.** `np.memmap` ile sayfalanır; `read()` yalnızca istenen
  bloğu kopyalar ve istenirse önceden ayrılmış tampona yazar (`out=`) → blok
  döngüsünde sıfır ek tahsis.
* **Hiçbir aşamada tam kayıt boyutunda dizi oluşturulmaz.** θ(t) integrali
  küçük tacho serisinde bir kez alınır; ters dönüşüm sabit boyutlu ızgarada
  yapılır. Blok analizinin belleği O(blok), kayıt boyutundan bağımsızdır.
* **CSV/metin dosyaları akış (streaming) ile dönüştürülür** ve önbelleğe
  alınır (`ensure_binary`); 10 GB CSV bile sabit bellekle işlenir.
* **Trend durumu yalnızca skaler biriktirir** (kayan pencere + NA4\* temel çizgisi).
* **UI'ya giden diziler zaten seyreltilmiştir** — min/max seyreltme kullanılır,
  böylece nokta sayısı sabitken transient darbeler kaybolmaz.
* **Zaman ekseni LOD piramidi (`.tlod`).** Ham veri ilk yüklendiğinde bir kez
  taranır ve yanına çok katmanlı bir min/max piramidi yazılır (§6.1). Gezinti
  grafiği kaydın tamamını bu piramitten çizer; ham veri RAM'e alınmaz.
* **Arayüz tek bir blok sonucunu tutar.** Sıralı taramadan yalnızca *skaler*
  indeksler sütunlu bir depoda biriktirilir (`vibrodiag/summary.py`); ağır
  diziler imleç bir bloğa götürüldüğünde yeniden hesaplanır. Böylece bellek
  blok sayısıyla değil, tek blokla sınırlıdır ve hiçbir blok "bellekte değil"
  durumuna düşmez.
* **Eşlenmiş sayfalar periyodik olarak bırakılır.** Uzun bir tarama boyunca
  memmap'in dokunulan her sayfası sürecin adres alanında kalır; sayfalar temiz
  olduğu için işletim sistemi baskı altında geri alır, ama görev yöneticisinde
  dosya boyutuna yaklaşan bir "kullanım" görünürdü. `SignalSource.release_pages()`
  eşlemeyi 128 blokta bir yeniler → ölçülen bellek blok sayısından bağımsız.
  Piramit üretimi de memmap yerine düz dosya okuma kullanır (aynı sebeple:
  RSS 2.098 MB → 191 MB).
* **Tüm ağır iş QThread'de**; UI hiçbir zaman bloklanmaz.

### 6.1 `.tlod` — zaman ekseni LOD piramidi

10 GB'lık bir kayıtta "kaydın tamamını göster" isteği ham veriyi RAM'e almadan
karşılanamaz: ekranda birkaç bin piksel sütunu olsa da her sütun için
milyonlarca örneğin min/max'ı gerekir. Çözüm, ham veri **ilk yüklendiğinde**
bir kez üretilen çok katmanlı bir min/max piramididir:

```
katman 0 : her   256 örnek -> (min, max)        ~ ham verinin %3'ü
katman 1 : katman 0'ın her 4 kovası -> (min, max)
katman 2 : ...   (her katman 4 kat kabalaşır)
en üst   : tüm kayıt birkaç bin kovada
```

Dosya biçimi (`vibrodiag/io/lod.py`):

```
[0:8]     sihirli sayı  b"VDTLOD\x01\x00"
[8:12]    uint32  başlık uzunluğu
[12:..]   JSON başlık: kaynak damgası (örnek sayısı, boyut, mtime) + katman tablosu
[4096:]   katman verileri: float32, şekil (n_kova, n_kanal, 2)
```

* **Seçim.** İstenen aralık için *yeterli çözünürlükteki en kaba* katman
  seçilir ve yalnızca o katmanın ilgili **dilimi** okunur (memmap → sayfa
  başına maliyet). Katman 0'dan daha yakına inildiğinde doğrudan ham veri
  okunur; o noktada okunacak örnek sayısı zaten küçüktür.
* **Tepe koruma.** Her kovada min *ve* max saklandığı için tek örneklik
  darbeler hiçbir katmanda kaybolmaz (test: `tests/test_lod.py`).
* **Önbellek.** Piramit ham veriden türetilebilir; silinirse yeniden üretilir.
  Başlıktaki kaynak damgası tutmazsa (dosya değişmişse) yok sayılıp yenilenir.
  Yazılabilir dizin yoksa gezinti grafiği ham okumaya düşer.
* **Maliyet.** Toplam boyut ham verinin ~%1'i; üretim tek geçişli ve sabit
  bellekli (2 GB için 9,3 s).

### İki kritik doğruluk düzeltmesi

Sentetik doğrulamada iki sistematik yanlış-alarm kaynağı bulundu ve giderildi:

1. **Pencere sızıntısı → sahte balanssızlık.** Şaft order'ları çok yakındır
   (1.000 / 0.935 / 0.592). Blok çözünürlüğü 1/32 order iken, güçlü bir 1x
   bileşenin Hann sızıntısı komşu şaftın order'ında **8.6 kat** abartılı genlik
   üretiyordu. Çözüm: genlikler FFT bin'inden değil, tüm kinematik order'ların
   **ortak en küçük kareler uydurmasından** okunur (`dsp/harmonic.py`).
2. **TSA artığı → sahte diş çatlağı.** Diğer şaftların bileşenleri, hedef şaftın
   çerçevesinde tam sayı olmayan order'lardadır; TSA bunları tam bastıramaz ve
   kalan artık difference sinyalinde sahte darbe üretir (FM4 ≈ 3 yerine ≈ 11
   ölçülüyordu). Çözüm: bu bileşenler kinematikten bilindiği için TSA öncesinde
   LS ile temizlenir; hedef şaftın kendi bileşenleri modele dahil edilip
   çıkarılmaz (çapraz konuşma 9×10⁻³ → 7×10⁻¹⁴).

---

## 7. Arayüz

![VibroDiag arayüzü](docs/arayuz.png)

*Ara Mil dişlisinde (Z=31) lokal diş çatlağı senaryosu: indeks tablosunda
FM4=17.71 ve NA4\*=20.61 kırmızı, teşhis kutusunda hatalı dişli adıyla
raporlanıyor.*

```
+------------------------------------------------------------------+
| ZAMAN ALANI - TÜM KAYIT   [ analiz aralığı ]   | imleç            |
|  (min/max zarfı, .tlod piramidinden - RAM'e alınmadan)           |
+------------------------------------------------------------------+
| [Tüm Kayıt] [Görüneni Seç]  Aralık: 12.40 - 88.20 s (1.240 blok) |
|                                  ◀ ▶  Blok 37/1240 | t = ... s   |
+---------------------------------------+--------------------------+
| 1. Zaman/Açı dalga formu              | Sağlık skoru (renkli)    |
|    (ham sinyal veya TSA)              | İndeks tablosu           |
+---------------------------------------|  (yeşil/sarı/turuncu/    |
| 2. Order spektrumu                    |   kırmızı hücreler)      |
|    f_rot1/2/3, GMF1/GMF2 + yan bant   |                          |
|    işaretçileri otomatik çizilir      | Teşhis / çıkarım metni   |
+---------------------------------------|                          |
| 3. Fast Kurtogram ısı haritası        | Kinematik frekanslar     |
|    (maksimum SK noktası işaretli)     |                          |
+---------------------------------------| İndeks trend grafiği     |
| 4. Zarf spektrumu (order ekseninde)   |                          |
+---------------------------------------+--------------------------+
```

> Not: `docs/arayuz.png` gezinti grafiği eklenmeden önce alınmıştır; alt
> paneller ve teşhis panosu aynıdır.

**Araç çubuğu seçenekleri**

* **Kanal** — order spektrumunun gösterileceği eksen (X/Y/Z).
* **Dalga formu** — ham zaman sinyali ↔ TSA (açı serisi).
* **Yan bant işaretçileri** — GMF çevresindeki f_rot aralıklı çizgiler.
* **Log ölçek** — spektrum genliklerini logaritmik gösterir; küçük yan bantlar
  ve yapısal rezonans belirginleşir:

![Logaritmik ölçek](docs/arayuz_log.png)

Order spektrumu açısal Nyquist'in %80'ine kadar hesaplanır; varsayılan görünüm
kavrama bölgesine odaklanır, fare tekerleğiyle rezonans bölgesine kadar
uzaklaştırılabilir.

### Gezinti grafiği: aralık seçimi ve imleç

Uygulama **önceden toplanmış** kayıtlarla çalışır; canlı veri toplama ya da
canlı takip yoktur. Ne inceleneceğini üstteki gezinti grafiği belirler:

* **Tüm kayıt görünür.** Zaman alanı min/max zarfı `.tlod` piramidinden çizilir
  (§6.1); saatlerce süren bir kayıt bile milisaniyeler içinde ekrana gelir ve
  RAM'e alınmaz. Fare tekerleğiyle yakınlaşıldıkça daha ince katman seçilir,
  yeterince yakınlaşınca ham veri okunur.
* **Analiz aralığı** — taralı bölge. Kenarlarından tutulup boyutlandırılır,
  ortasından tutulup kaydırılır; *Tüm Kayıt* ve *Görüneni Seç* düğmeleri
  kısayoldur. **Yalnızca bu aralık bloklara bölünür**: 4 saatlik bir kayıttan
  ilgilendiğiniz 3 dakikayı seçmek analiz süresini de o oranda kısaltır.
  (Komut satırında karşılığı: `analyze --t-start 12.4 --t-end 88.2`.)
* **İmleç** — sarı dikey çizgi. Grafikte bir yere tıklamak ya da çizgiyi
  sürüklemek imleci taşır; `◀ ▶` düğmeleri blok blok ilerletir. **Alttaki dört
  panel (dalga formu, order spektrumu, kurtogram, zarf spektrumu) daima
  imlecin bulunduğu bloğun verisini gösterir.** İmlecin düştüğü blok grafikte
  ayrıca vurgulanır.
* **Blok gerektiğinde hesaplanır.** Tüm blok sonuçları bellekte tutulmaz;
  imleç bir bloğa götürüldüğünde o blok arka planda yeniden hesaplanır
  (~130 ms) ve etiketin başındaki `⧗` hesap bitene kadar görünür. Bu yüzden
  hiçbir blok "bellekte değil" durumuna düşmez — kaydın herhangi bir yerine,
  istediğiniz sırada dönebilirsiniz.

### Analiz akışı: duraklat / devam et

Seçili aralık *Analizi Başlat* ile baştan sona taranır; trend eğrisi ve CSV
dışa aktarımı bu taramanın skaler çıktısından beslenir.

* **Duraklat** — işlenen blok tamamlanınca durur. Düğme *"Devam Et (blok N/M)"*
  hâline gelir ve analiz **kaldığı yerden** sürer; trend ve NA4\* temel
  çizgileri korunur. Baştan başlamak için *Baştan Başlat* kullanılır (bu,
  temel çizgileri de sıfırlar).
* **Tarama sürerken imleç serbesttir.** İmleç isteği tarama iş parçacığının
  kendisine bırakılır ve blok sınırında karşılanır; böylece tek `DiagnosticPipeline`
  iki iş parçacığından aynı anda kullanılmaz. İmleç hesabı `update_state=False`
  ile yapılır: trend ve NA4\* temel çizgileri **bozulmaz** (test:
  `tests/test_range_and_summary.py::test_preview_does_not_disturb_sequential_state`).
* **Ekran tazeleme kısıtlaması** — blokların *hepsi* özet deposuna işlenir,
  ancak trend/etiket tazelemesi saniyede en çok 5 kezdir. Ölçüm: çizim blok
  başına ~155 ms, analiz ~139 ms sürüyordu; her bloğu çizmek toplam süreyi
  neredeyse ikiye katlıyordu.
* **Aralık değiştirilirse** tarama durur ve birikim sıfırlanır: gösterilen
  trend her zaman *ekranda seçili olan* aralığa aittir.

---

## 8. Sorun giderme ve kayıt (log)

Uygulama her açılışta bir kayıt dosyası tutar ve yolunu başlangıçta yazar:

| Platform | Konum |
|---|---|
| Windows | `%LOCALAPPDATA%\vibrodiag\vibrodiag.log` |
| Linux / macOS | `~/.local/state/vibrodiag/vibrodiag.log` |

Ayrıntılı kayıt için: `python run.py --debug`. Kayıt dizini
`VIBRODIAG_LOG_DIR` ile değiştirilebilir.

Kayda düşenler: sürüm bilgileri, yüklenen dosyalar, arayüz hataları, Qt'nin
kendi uyarıları ve **süreç seviyesindeki çökmelerde Python çağrı yığını**
(`faulthandler`). Uygulama beklenmedik şekilde kapanırsa bu dosya nedeni
gösterir.

### Uygulama kendiliğinden kapanıyorsa

Grafik arayüzler iz bırakmadan ölebilir; bilinen iki neden ve alınan önlemler:

**1. Arka plan işçisinin erken silinmesi (giderildi).**
`moveToThread()` sahiplik oluşturmaz. İşçi nesnesine Python referansı
tutulmazsa çöp toplayıcı onu iş parçacığı çalışırken siler; iş parçacığı
serbest bırakılmış belleğe erişir ve süreç `SIGABRT` ile ölür
(`QThread: Destroyed while thread is still running`). Artık tüm işçiler
`MainWindow._jobs` içinde tutulur ve referans ancak iş parçacığı gerçekten
bittikten sonra bırakılır. Regresyon testi: `test_worker_survives_garbage_collection`.

**2. Yerel Windows dosya diyaloğuna yüklenen shell uzantıları.**
Windows'un yerel "Dosya Aç" diyaloğu, kurulu shell uzantılarını (DLP /
sınıflandırma araçları, antivirüs, bulut senkronizasyonu) doğrudan uygulamanın
sürecine yükler. Bu uzantılar Qt'nin boyama döngüsüne müdahale edip
`QBackingStore::endPaint() called with active painter` gibi hatalarla çökmeye
yol açabilir. Konsolda uygulamanızla ilgisiz üçüncü taraf günlükleri
(ör. `log4net: ...`) görüyorsanız tam olarak bu olmuştur.

Uygulama bu yüzden Windows'ta **Qt'nin kendi dosya diyaloğunu** kullanır.
Yerel diyalog gerekiyorsa:

```cmd
set VIBRODIAG_NATIVE_DIALOGS=1
python run.py
```

**3. Arayüz nesnelerine işçi iş parçacığından dokunulması (giderildi).**
PySide6'da bir sinyal **QObject olmayan** bir çağrılabilire (lambda, closure,
düz fonksiyon) bağlanırsa alıcının iş parçacığı bilinemediği için bağlantı
**doğrudan** kurulur: slot, sinyali yayan **işçi iş parçacığında** çalışır.
`Qt.QueuedConnection` verilse bile bu değişmez. Böyle bir slot arayüz
nesnelerine dokunuyorsa (ilerleme çubuğu, eksen etiketi, renk skalası) süreç
rastgele çöker.

Kodda `worker.progress.connect(lambda i, n: self.progress.setValue(i))`
biçiminde iki bağlantı vardı. Ölçüm: bu hâliyle stres testi 4 koşunun 2'sinde
segfault veriyordu; bağlantılar gerçek `@Slot` metotlarına çevrildikten sonra
5 koşunun 5'i temiz geçti. Çökme izi her seferinde `paintEvent` içinde
(`ColorBarItem.setLevels → AxisItem.setRange → LabelItem.setText`) beliriyordu.

Kural olarak sabitlendi: `test_worker_signals_never_connect_to_lambdas`
kaynak dosyaları tarar, `test_plain_function_connection_is_direct_and_must_be_avoided`
ise PySide6'nın bu davranışını doğrudan ölçer.

**4. Analiz sürerken pencerenin kapatılması.**
Kapanışta bellek eşlemesi, yalnızca tüm iş parçacıkları gerçekten durduktan
sonra serbest bırakılır. Durmayan bir iş parçacığı varsa eşleme bilinçli
olarak açık bırakılır (süreç zaten sonlanmaktadır) — okuma sırasında eşlemeyi
kaldırmak erişim ihlali üretirdi.

Ayrıca çizim sırasında oluşan hatalar yutulur, kayda yazılır ve durum
çubuğunda bildirilir; analiz kesilmez.

---

## 9. Proje yapısı

```
vibrodiag/
├── config.py              # dişli kutusu / edinim / analiz konfigürasyonu
├── kinematics.py          # frekans ve order hesapları, spektrum işaretçileri
├── indicators.py          # FM0, FM4, M6A, M8A, NA4*, SLF + trend takibi
├── pipeline.py            # blok bazlı analiz hattı (orkestrasyon, aralık desteği)
├── summary.py             # blok başına SKALER indeks deposu (sütunlu)
├── simulate.py            # sentetik veri üreteci (hata enjeksiyonlu)
├── cli.py                 # komut satırı arayüzü
├── io/
│   ├── sources.py         # bellek eşlemeli sinyal kaynakları (+ sayfa bırakma)
│   ├── lod.py             # .tlod zaman ekseni min/max piramidi
│   ├── ingest.py          # CSV/metin → memmap akış dönüşümü
│   └── tacho.py           # devir profili, açı entegrasyonu
├── dsp/
│   ├── order_tracking.py  # açısal yeniden örnekleme
│   ├── tsa.py             # zaman senkron ortalama
│   ├── decomposition.py   # regular / difference / residual
│   ├── harmonic.py        # LS harmonik kestirimi (sızıntısız genlik)
│   ├── kurtogram.py       # fast kurtogram / spectral kurtosis
│   ├── envelope.py        # Hilbert zarfı, zarf spektrumu
│   ├── spectrum.py        # order spektrumu, min/max seyreltme
│   └── filters.py         # SOS filtre yardımcıları
├── diagnosis/
│   ├── thresholds.py      # tüm eşikler (JSON'a kaydedilebilir)
│   └── rules.py           # R1–R6 kural setleri + kalıcılık filtresi
└── ui/
    ├── main_window.py     # ana pencere
    ├── navigator.py       # tüm kaydın zaman alanı + aralık seçimi + imleç
    ├── plots.py           # 4 grafik paneli
    ├── panels.py          # teşhis panosu
    └── workers.py         # arka plan iş parçacıkları (yükleme/tarama/önizleme)
```

---

## 10. Test

```bash
python -m pytest tests -q                      # 152 test (Qt yoksa arayüz testleri atlanır)
python scripts/benchmark_large.py --size-gb 2  # bellek/hız kıyaslaması
```

Test kapsamı: kinematik doğrulama, akış dönüşümü, devir entegrasyonu, order
tracking (devir rampasında order kilitlenmesi), TSA bastırma oranı, ayrıştırma
tamlığı, LS kestirim doğruluğu, kurtogram/zarf, indeks referans değerleri,
kural motoru, arayüz duman testleri ve **uçtan uca hata → doğru dişli**
senaryoları (her dişli ve her şaft için ayrı ayrı doğrulanır).

Bellek/gezinti tarafında ayrıca: `.tlod` piramidinin tek örneklik tepeleri
koruduğu, kaba katmanın gerçek min/max ile örtüştüğü, önbelleğin gereksiz yere
yeniden üretilmediği ve bozuk/eskimiş piramidin yenilendiği
(`tests/test_lod.py`); aralık seçiminin blok planını daralttığı, imleç
önizlemesinin sıralı tarama durumlarını bozmadığı ve skaler özet deposunun
sütun başına sabit bellek kullandığı (`tests/test_range_and_summary.py`);
eşleme yenilenirken eşzamanlı okumanın çökmediği (`tests/test_io.py`).

Arayüz testleri Qt kurulu değilse otomatik atlanır — çekirdek analiz katmanının
Qt bağımlılığı yoktur, başsız (headless) sunucuda da çalışır.

---

## 11. Yardımcı araç: tdms2csv

Depoda, TDMS (NI LabVIEW / DEWESoft) dosyalarını CSV'ye çeviren **bağımsız**
bir araç da bulunur. Kendi arayüzü ve komut satırı vardır, bu uygulamaya
bağlı değildir:

```bash
python tdms2csv.py                             # grafik arayüz
python tdms2csv.py --cli kayit.tdms -o cikti/  # komut satırı
```

Ayrıntılar: [`tdms2csv/README.md`](tdms2csv/README.md)

---

## 12. Veri formatları

> **Canlı veri toplama yoktur.** Uygulama yalnızca kaydedilmiş dosyaları
> okur; donanım/DAQ bağlantısı, seri port veya soket erişimi içermez.

### CSV içe aktarma

CSV/TXT dosyaları desteklenen ana giriş formatıdır. Dosya seçildiğinde içe
aktarma diyaloğu açılır: kolon düzeni otomatik tanınır, tahmin edilen eşleme
gösterilir ve gerekirse elle düzeltilir.

![CSV içe aktarma diyaloğu](docs/csv_import.png)

* **Zaman / sıra no kolonu otomatik tanınır ve atlanır.** `Time, X, Y, Z`
  düzenindeki 4 kolonlu bir dosya doğrudan 3 eksene eşlenir.
* **Örnekleme frekansı zaman kolonundan doğrulanır**; ayarlanan değerden
  %2'den fazla saparsa uyarı verilir.
* Kolon adlarındaki boşluklar korunur (`AccX [g]` tek kolon olarak okunur).
* Ayırıcı (`,` `;` sekme, boşluk) otomatik bulunur.
* Dönüştürme **akış (streaming) ile** yapılır ve önbelleğe alınır: 10 GB'lık
  bir CSV bile sabit bellekle işlenir, ikinci açılış anlıktır.
* Komut satırında kolonlar `--usecols 1,2,3` ile açıkça verilebilir.

### İkili format (büyük kayıtlar için önerilir)

En hızlı yol ham `float32` interleaved ikili dosya (`.f32`) +
`.meta.json` yan dosyası:

```json
{"sample_rate": 10000.0, "channels": ["X","Y","Z"], "dtype": "float32",
 "n_samples": 166666666, "layout": "interleaved"}
```

`.npy` ve CSV/TXT de desteklenir; CSV ilk açılışta akışla `.f32`'ye çevrilip
önbelleğe alınır (`~/.vibrodiag/cache`).

**`.tlod` yan dosyası** — ham veri ilk yüklendiğinde yanına zaman ekseni LOD
piramidi yazılır (§6.1); gezinti grafiği kaydın tamamını bundan çizer. Ham
veriden türetilebilir bir önbellektir: silinebilir, ikinci açılışta yeniden
üretilmez, dosya değişirse kendiliğinden yenilenir. Veri dizini yazılabilir
değilse `~/.vibrodiag/cache` altına düşer.

**Devir verisi** — iki kolonlu CSV:

```csv
time_s,rpm
0.000,1198.4
0.050,1201.7
```

Tacho darbe zamanları varsa `rpm_from_tacho_pulses()` kullanılabilir.
