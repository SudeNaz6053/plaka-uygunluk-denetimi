# Türk Tescil Plakalarında Görsel Standart Uygunluk Denetimi

**YZM209 Sayısal Görüntü İşleme – Bireysel Proje** · Samsun Üniversitesi, Yazılım Mühendisliği

Bir araç fotoğrafındaki plakanın, yönetmelikte (Araçların Satış, Devir ve Tescil Hizmetlerinin Yürütülmesi Hakkında Yönetmelik, Ek-5) tanımlanan görsel ölçülere uyup uymadığını **özellik özellik ve milimetre cinsinden** ölçen sistem.

> Sistem sınıflandırma yapmaz; plakaya "APP" ya da "standart dışı" gibi genel bir etiket koymaz. Her özellik için **ölçülen değer, referans değer ve uygunluk durumu** (uygun / uygun değil / sınırda / ölçülemedi) raporlanır.

![Sistem şeması](docs/sistem_semasi.png)
*Sistemin adımları. Örnek, bilgisayarda üretilmiş sentetik bir plakadır.*

![Prototip ekranı (sentetik plaka)](docs/prototip_ekrani.png)
*Prototip ekranı. Görseldeki plaka bilgisayarda üretilmiş sentetik bir plakadır.*

## Yöntem

1. **Tespit:** YOLOv8s ile plaka, TR şeridi ve karakterler bulunur.
2. **Köşe bulma ve düzeltme:** Köşe adayları: YOLO plaka kutusu; plaka yüzeyi maskesi (HSV eşikleme, bağlı bileşenler, dışbükey zarf, kenar doğrusu uydurma). Karakter üst/alt çizgileri en tutarlı olan aday seçilir; TR şeridini düzeltilmiş plakanın sol bölgesi dışında bırakan aday reddedilir. İkisi de güvenilir değilse, eğik plakalar için YOLO kutusunu karakter dizisinin eğimine göre döndüren yedek aday (**döndürülmüş kutu**) denenir. Plaka perspektif dönüşümüyle 520 × 110 mm'lik önden görünüme getirilir (1 mm = 4 piksel).
3. **Karakter ayrıştırma:** Otsu eşikleme, morfolojik açma, bağlı bileşen analizi.
4. **Altı özelliğin ölçümü:**

| Özellik | Yöntem | Referans (Ek-5) |
|---|---|---|
| TR şeridi | HSV mavi bölge, sütun/satır oranı | 40 × 100 mm |
| Zemin–yazı kontrastı | Lab-L üzerinde Michelson kontrastı | ≥ 0,60 |
| Karakter yüksekliği | Sıkı kutu yüksekliği (ortanca) | 77 ± 4 mm |
| Harf kalınlığı | Mesafe dönüşümü (iskelet sırtı × 2) | 10 ± 2,5 mm |
| Karakter / grup aralıkları | Karakter merkezleri arası mesafe, plaka düzenine göre (Ek-5/A–F) | 10 mm; düzene göre |
| Yazı tipi | Ek-5 karakter şablonlarıyla şablon eşleme (TM_CCOEFF_NORMED); karşılaştırmadan önce harf ±0,20 yatay kesmeyle hizalanır | ≥ 0,70 |

5. **Karar:** Ölçülen değer tolerans sınırına ölçüm belirsizliği (yarım orijinal piksel) kadar yakınsa **sınırda**; plaka düzeltmesi güvenilir değilse (karakter üst/alt çizgi dağılımı > 6 mm) **ölçülemedi**. Döndürülmüş kutu perspektifi düzeltmediği için bu adayda yatay ölçeğe bağlı ölçümler (TR şeridi, aralıklar, yazı tipi) raporlanmaz.

Harf kalınlığı referansı yönetmelikte sayısal olarak verilmediğinden Ek-5 harf çiziminden türetilmiş ve aynı ölçüm yöntemiyle doğrulanmıştır (34 şablonun ortancası 10,0 mm; karakterlere göre 9–14,5 mm).

## Modeller

Üç model de aynı mimaridir: **YOLOv8s** (~11 milyon parametre, önceden eğitilmiş ağırlıklardan transfer öğrenme).

| Ad | Eğitim verisi | Görevi |
|---|---|---|
| **Model E50** | İlk 50 elle etiketlenmiş görüntü (80 epoch) | Kalan görüntüleri ön-etiketleme |
| **Model G** | Gerçek veri: CD-LP + 197 etiketli görüntü (80 epoch) | Ana model, H2 testleri |
| **Model GS** | Model G'den devam: gerçek + 600 sentetik plaka (40 epoch) | Son model, prototipte kullanılır |

## Sonuçlar (son sürüm, v4)

| Hedef | Ölçüt | Sonuç |
|---|---|---|
| H2 – Tespit | Plaka mAP@0,5 ≥ 0,90 (CD-LP test, 600) · TR şeridi ve karakter mAP@0,5 ≥ 0,85 (Roboflow test, 42) | 0,99 · 1,00 · 0,99 ✓ |
| H3 – Karakter kutulama | Doğru kutulanan karakter oranı ≥ 0,95 (300 sentetik test plakası) | 0,992 ✓ |
| H4 – Ölçüm hatası | Ortalama mutlak hata ≤ 1 px | yükseklik 0,77 · kalınlık 0,30 · grup içi 0,39 · grup arası 0,92 ✓ |
| H4 – Karar doğruluğu | Her özellikte ≥ 0,85 | TR 0,91 · kontrast 0,92 · yükseklik 0,91 · kalınlık 0,99 · aralık 0,91 · yazı tipi 0,91 ✓ |
| H5 – Gerçek plakalar | 50 gerçek plakada işaretli görüntü + özellik tablosu, insan kontrolü | 50/50 işlendi · karakter kutuları 48/50 doğru · yükseklik/kalınlık ölçülemeyen 6 → 1 · 84 gerçek fotoğrafta köşe hatası ortanca 2,8 px (elle düzeltilmiş köşe etiketleriyle) |

`sonuclar/` klasöründe her sürümün tabloları vardır: `h3_h4_model_G.csv` (Model G), `h3_h4_model_GS_v1.csv` (Model GS, ilk ölçüm kodu), `h3_h4_model_GS_v3.csv` (köşe iyileştirmesi), `h3_h4_model_GS_v4.csv` (son sürüm), `yazi_tipi_yakalama_v4.csv`, `kose_dogrulugu_gercek.csv`, `kose_test_model_K.csv`, `esik_analizi.csv` ve `h3_h4_model_GS_esik3.csv` (güvenilirlik eşiği denemesi). İyileştirmeler test kümelerinden ayrı ayar kümelerinde (300 sentetik plaka, seed 2001; Roboflow doğrulama/test ayrımındaki 84 görüntü) ayarlanmıştır; test kümeleri her ana sürümün sonunda bir kez çalıştırılmış ve tüm sürümlerin sonuçları tutulmuştur.

**Köşe modeli denemesi (Model K):** 281 Roboflow fotoğrafının köşeleri elle etiketlenip (sistemin ön etiketlerinden başlanarak) bir YOLOv8s-pose modeli eğitilmiştir (`notebooks/09_kose_modeli.ipynb`). Test fotoğraflarında köşe hatası ortanca 5,2 piksel çıkmış, aynı fotoğraflarda mevcut yöntemin hatası 3,1 piksel olduğundan model kullanılmamıştır.

**Sınırlılıklar:** Gerçek fotoğraflarda en zayıf adım plaka kenarlarının bulunmasıdır (köşe hatası ortanca 2,8–3,9 piksel ≈ 6–8 mm); kenar kaydığında özellikle gruplar arası aralık ve TR şeridi ölçümleri sapar. Yazı tipi karar doğruluğu yüksek olsa da sistem farklı yazı tipli sentetik plakaların yalnızca %9'unu yakalar (yanlış alarm %0,8). Gerçek plakaların fiziksel (cetvelle) ölçümü yapılmamış, ölçüm doğruluğu değerleri bilinen sentetik plakalarda ölçülmüştür.

## Klasör yapısı

```
src/          ölçüm kodu (olcum.py), sentetik plaka üretimi, değerlendirme, kontrol sayfası
notebooks/    01–08 Google Colab defterleri (çalıştırma sırası numaralıdır)
araclar/      ONNX ile GPU'suz çalıştırma ve son sürüm sonuçlarını yeniden üretme betikleri
templates/    Ek-5 karakter şablonları, referans ve tolerans tabloları, plaka düzenleri
synthetic.zip 300 sentetik test plakası (görüntü, YOLO etiketi, doğru değerler); Drive'a açılarak kopyalanır
sonuclar/     H2–H5 sonuç tabloları, eşik analizi
models/       eğitilmiş Model GS ağırlıkları (plaka_yolov8s_GS.pt)
docs/         README görselleri
```

| Defter | İçerik |
|---|---|
| 01 – 02 | Kurulum, veri kümelerinin çözünürlük analizi |
| 03 – 04 | Etiketleme aday seçimi, Model E50 ve ön-etiketleme |
| 05 | Model G eğitimi ve H2 testleri |
| 06 | Ölçüm hattı, H3/H4 (sentetik) ve H5 (gerçek) değerlendirmesi |
| 06b | Güvenilirlik eşiği analizi (eşik 3 mm) |
| 07 | Model GS: sentetik plakalarla ince ayar ve H2 tekrarı |
| 08 | **Prototip:** fotoğraf seç → özet, işlem adımları ve özellik tablosu |
| 09 | Köşe modeli denemesi (Model K, YOLOv8s-pose) ve test kümesinde köşe hatası |

## Çalıştırma (Google Colab)

1. Google Drive'da `MyDrive/plaka_uygunluk/` klasörü oluşturun; `src/`, `templates/`, `models/` klasörlerini ve açılmış `synthetic.zip` içeriğini (`synthetic/`) içine kopyalayın.
2. `notebooks/08_prototip.ipynb` dosyasını Colab'da açın → **1. Hazırlık** → **2. Uygulamayı aç** → bilgisayardan ya da Drive'dan fotoğraf seçin → **Analiz et**.
3. Son sürüm sonuçlarını tekrar üretmek için: `python araclar/degerlendir_onnx.py MODEL.onnx synthetic GERCEK_KLASOR CIKIS` (GPU gerekmez). `06` ve `06b` defterleri ilk sürümün (v1) sonuçlarını üretir ve içlerinde o sürümün ölçüm kodu gömülüdür; çalıştırıldıklarında Drive'daki `src/olcum.py` dosyasının üzerine yazarlar, bu yüzden sonrasında `08` defteri bir kez çalıştırılarak güncel kod geri yüklenmelidir.

## Veri

Gerçek plaka görüntüleri bu depoya **eklenmemiştir**. Kullanılan açık veri kümeleri (CC BY 4.0):

- M. S. Beratoglu, B. U. Töreyin, "CD-LP: Compressed domain license plate detection database," IEEE DataPort, 2022, doi: [10.21227/2511-ym76](https://doi.org/10.21227/2511-ym76).
- plakatanima, "Turkish Number Plates dataset," Roboflow Universe: <https://universe.roboflow.com/plakatanima-vnt3k/turkish-number-plates>. Bu kümeden seçilen 281 görüntü TR şeridi ve karakter sınıflarıyla yeniden etiketlenmiştir.

`synthetic.zip` içindeki plakalar `src/sentetik.py` ile Ek-5 ölçülerine göre üretilmiştir; plaka metinleri rastgeledir ve gerçek bir araca ait değildir.

## Lisans

Bu proje [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0) kullandığı için **GNU AGPL-3.0** lisansı ile yayımlanmıştır (bkz. `LICENSE`).

Referans: Araçların Satış, Devir ve Tescil Hizmetlerinin Yürütülmesi Hakkında Yönetmelik, Resmî Gazete 31.01.2018/30318 (son değişiklik RG 09.04.2026/33219), md. 33, Ek-5/A–F, Ek-5/M.
