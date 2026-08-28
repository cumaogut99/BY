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
| Blok başına analiz | **140 ms** (3 kanal, tam hat) |
| İşleme hızı | **10.2× gerçek zaman** |
| Özel bellek (Private_Dirty) artışı | **+76 MB — blok 0'dan 10.850'ye kadar SABİT** |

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
* **Arayüz halka tamponda (ring buffer) son 240 bloğu tutar**; saatlerce süren
  kayıtlarda bile arayüz belleği sabit kalır.
* **Tüm ağır iş QThread'de**; UI hiçbir zaman bloklanmaz.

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

Arayüz iki sekmeye ayrılmıştır (hepsi tek pencereye sığmaz):

**Sekme 1 — Genel Bakış**

![VibroDiag arayüzü](docs/arayuz.png)

```
+-------------------------------+-------------------------------+
| 1. Zaman/Açı dalga formu      | 2. Order spektrumu            |
|                               |    f_rot1/2/3, GMF + yan bant |
+-------------------------------+-------------------------------+
| 3. Fast Kurtogram (ısı harit.)| 4. Zarf spektrumu (Hilbert)   |
+-------------------------------+-------------------------------+
```

**Sekme 2 — Blok FFT'si ve Trend**

![Blok FFT'si](docs/arayuz_fft.png)

İmlecin bulunduğu bloğun **frekans spektrumu (Hz)** ve indeks trendi. Order
spektrumundan farkı: burada eksen fiziksel frekanstır, dolayısıyla **yapısal
rezonanslar** ve devirle ölçeklenmeyen kaynaklar sabit kalır; dişli
bileşenleri ise devir değiştikçe kayar. Yukarıdaki görüntüde 2200–2600 Hz
civarındaki tümsek, diş çatlağı darbelerinin uyardığı yapı rezonansıdır.

Sağ panel her iki sekmede de görünür: sağlık skoru, dişli bazlı indeks
tablosu, teşhis metni ve anlık kinematik.

### Hangi eksen kullanılıyor?

Araç çubuğunda **iki ayrı** kanal seçimi vardır:

| Seçim | Etkisi |
|---|---|
| **Analiz kanalı** | Dişli teşhisinin hesaplandığı eksen: TSA, FM0/FM4/M6A/M8A/NA4\*/SLF, kurtogram ve zarf spektrumu **yalnızca** bu kanaldan üretilir. Varsayılan: en darbeli radyal kanal otomatik seçilir. Değiştirilirse analiz baştan başlatılmalıdır. |
| **Gösterim** | Yalnızca grafiklerde hangi eksenin çizileceğini belirler. **Teşhis sonucunu değiştirmez.** |

**Şaft kuralları bu seçimden bağımsızdır.** Balanssızlık (R1) ve kaçıklık (R2),
her zaman *tüm radyal eksenleri* (1x genliği en yüksek olanı seçerek) ve
*eksenel ekseni* birlikte kullanır. Yani:

* R1/R2 → 3 eksen birlikte
* R3/R4/R5 (dişli kuralları) → yalnızca analiz kanalı
* Teşhis metninin başlığında hangi kanalın kullanıldığı yazar.

### Analiz aralığı

Alt çubuktaki **Analiz aralığı** kutuları hangi blokların işleneceğini
belirler; yanındaki etiket seçimin karşılığını saniye cinsinden gösterir
(`11 / 39 blok • t = 14.23 – 31.19 s ⟵ daraltıldı`). Aralık daraltıldığında:

* analiz **yalnızca** o blokları işler (tüm kayıt taranmaz),
* blok imleci aralığın dışına çıkamaz — sınıra kenetlenir,
* *Tümü* düğmesi aralığı tüm kayda döndürür.

### Analiz akışı: duraklat / devam et / dondur

Analiz **canlı veri toplama değildir** — kayıt bloklara bölünür ve bloklar
sırayla işlenirken sonuçlar geldikçe ekrana yansır. Ekranda değerlerin akması
işlemin ilerlemesidir, benzetim değildir.

* **Duraklat** — işlenen blok tamamlanınca durur. Düğme *"Devam Et (blok N/M)"*
  hâline gelir ve analiz **kaldığı yerden** sürer; trend ve NA4\* temel
  çizgileri korunur. Baştan başlamak için *Baştan Başlat* kullanılır (bu,
  temel çizgileri de sıfırlar).
* **Canlı takip** — kapatıldığında ekran o anki blokta **dondurulur**, analiz
  arka planda sürmeye devam eder. Blok etiketi sarıya döner ve
  `DONDURULDU ▸ Blok 12/37 | t = 18.36 – 19.82 s | 1315 d/dk` biçiminde
  **hangi ana ait olduğunu** yazar. Kaydırıcıyla geçmiş bloklara bakmak canlı
  takibi kendiliğinden kapatır.
* **Ekran tazeleme kısıtlaması** — sonuçların *hepsi* biriktirilir, ancak ekran
  saniyede en çok 5 kez tazelenir. Ölçüm: çizim blok başına ~155 ms, analiz
  ~139 ms sürüyordu; her bloğu çizmek toplam süreyi neredeyse ikiye
  katlıyordu. Son blok her hâlükârda çizilir.

### Order spektrumu ile zarf spektrumu genlikleri neden farklı?

İkisi de order ekseninde çizilir ama **farklı büyüklükleri** gösterir:

| | Order spektrumu | Zarf spektrumu |
|---|---|---|
| Girdi | Ham ivme sinyali (tüm bant) | Yalnızca kurtogramın seçtiği dar bant (ör. 3438–4062 Hz) |
| Gösterdiği | Titreşimin kendi genliği [g] | O banttaki **genlik modülasyonunun** derinliği |
| Tipik değer | GMF'de ~2 g | ~0.01 g |

Zarf spektrumu, taşıyıcı (rezonans) bileşenin *zarfını* analiz eder; oradaki
tepe "bu bandın genliği turda bir bu kadar salınıyor" demektir. Ayrıca zarfın
DC bileşeni çıkarılır ve bandın dışındaki enerji hiç girmez. Bu yüzden mutlak
değerler bir–iki mertebe küçüktür ve **iki grafiğin genlikleri doğrudan
kıyaslanmaz**; zarf spektrumunda önemli olan tepelerin *konumu* (hangi şaftın
dönüş frekansı) ve *birbirlerine göre* büyüklüğüdür.

Aynı şekilde blok FFT'si (Hz) ile order spektrumu arasında da küçük genlik
farkları görülür: order spektrumu açısal yeniden örneklenmiş sinyalden
hesaplandığı için bileşenler tam bin merkezine oturur, Hz spektrumunda ise
bileşen iki bin arasına düşerse Hann penceresinin *scalloping* kaybı
genliği %15'e kadar düşürebilir.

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
├── pipeline.py            # blok bazlı analiz hattı (orkestrasyon)
├── simulate.py            # sentetik veri üreteci (hata enjeksiyonlu)
├── cli.py                 # komut satırı arayüzü
├── io/
│   ├── sources.py         # bellek eşlemeli sinyal kaynakları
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
    ├── plots.py           # 4 grafik paneli
    ├── panels.py          # teşhis panosu
    └── workers.py         # arka plan iş parçacıkları
```

---

## 10. Test

```bash
python -m pytest tests -q                      # 168 test (Qt yoksa 134 geçer, 7 atlanır)
python scripts/benchmark_large.py --size-gb 2  # bellek/hız kıyaslaması
```

Test kapsamı: kinematik doğrulama, akış dönüşümü, devir entegrasyonu, order
tracking (devir rampasında order kilitlenmesi), TSA bastırma oranı, ayrıştırma
tamlığı, LS kestirim doğruluğu, kurtogram/zarf, indeks referans değerleri,
kural motoru, arayüz duman testleri ve **uçtan uca hata → doğru dişli**
senaryoları (her dişli ve her şaft için ayrı ayrı doğrulanır).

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

**Devir verisi** — iki kolonlu CSV:

```csv
time_s,rpm
0.000,1198.4
0.050,1201.7
```

Tacho darbe zamanları varsa `rpm_from_tacho_pulses()` kullanılabilir.
