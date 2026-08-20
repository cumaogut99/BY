# tdms2csv — TDMS → CSV Dönüştürücü

TDMS (NI LabVIEW / DEWESoft) dosyalarını CSV'ye çeviren **bağımsız** araç.
Kendi arayüzü ve kendi komut satırı vardır; bu depodaki titreşim analizi
uygulamasına bağlı değildir — klasörü tek başına kopyalayıp kullanabilirsiniz.

![Arayüz](../docs/tdms2csv.png)

## Kurulum

```bash
pip install numpy nptdms PySide6      # PySide6 yalnızca arayüz için
```

## Kullanım

```bash
python tdms2csv.py                                   # grafik arayüz
python tdms2csv.py --cli kayit.tdms --list           # içeriği göster
python tdms2csv.py --cli kayit.tdms -o cikti/        # dönüştür
```

### Arayüz

1. **Dosya Ekle / Klasör Ekle** — birden çok TDMS aynı anda işlenebilir.
   Klasör eklendiğinde içindeki tüm `.tdms` dosyaları listeye girer.
2. **Kanal seçimi** — seçili dosyanın grup/kanal ağacı gösterilir.
   İşareti kaldırılan **ad**, listedeki *tüm* dosyalarda hariç tutulur
   (toplu işlemede aynı kanalı her dosyada tek tek kapatmak gerekmez).
3. **CSV ayarları** — hazır biçimler: Standart (`,` + `.`),
   **Türkçe Excel** (`;` + `,`), Sekme. Seyreltme ve satır sınırı ile hızlı
   önizleme alınabilir.
4. **Çıktı klasörü** — boş bırakılırsa CSV'ler kaynak TDMS'in yanına yazılır.

Dönüşüm arka planda çalışır; ilerleme çubuğu ve günlük penceresi anlık durumu
gösterir, **Durdur** ile sıradaki dosyalar atlanabilir.

### Komut satırı

```bash
# Türkçe Excel uyumlu
python tdms2csv.py --cli kayit.tdms -o cikti/ --excel-tr

# Sadece belirli grup ve kanallar
python tdms2csv.py --cli kayit.tdms --group "Titresim" --channels AccX AccY -o o.csv

# Hızlı önizleme: her 100. örnek
python tdms2csv.py --cli kayit.tdms -o onizleme/ --decimate 100

# Toplu: klasördeki tüm dosyalar
python tdms2csv.py --cli olcumler/ -o cikti/
```

Tüm seçenekler için: `python tdms2csv.py --cli --help`

## Davranış ayrıntıları

| Konu | Nasıl ele alınır |
|---|---|
| **Büyük dosyalar** | Akış (streaming) ile parça parça okunur; bellek kullanımı dosya boyutundan bağımsızdır (varsayılan parça 262.144 örnek). |
| **Gruplar** | Her grubun örnekleme hızı farklı olabileceği için grup başına ayrı CSV yazılır: `<dosya>_<grup>.csv`. Tek grup seçiliyse `-o` doğrudan dosya yolu olabilir. |
| **Zaman sütunu** | Kanal özelliklerindeki `wf_increment` / `wf_start_offset` değerlerinden türetilir. Bu özellik yoksa uyarı verilir ve sütun yazılmaz. |
| **Zaman hassasiyeti** | Ondalık basamak sayısı örnekleme artımından hesaplanır. `%g` gibi biçimler uzun kayıtlarda (10 kHz'de ~28 saat) tüm damgaları aynı değere yuvarlayıp sütunu bozardı. |
| **Farklı uzunluktaki kanallar** | CSV dikdörtgen olmak zorunda olduğundan en kısa kanala kırpılır ve uyarı verilir. |
| **Sayısal olmayan kanallar** | Otomatik atlanır (ağaçta gri görünür). |
| **Bozuk dosya** | Listede kırmızı işaretlenir, sebebi günlüğe yazılır; toplu işlem durmaz. |

## Notlar

Üretilen CSV'ler bu depodaki titreşim analizi uygulamasına doğrudan
yüklenebilir: zaman sütunu otomatik tanınır ve örnekleme frekansı oradan
doğrulanır. Ancak araç bu uygulamadan bağımsızdır, tek başına çalışır.
