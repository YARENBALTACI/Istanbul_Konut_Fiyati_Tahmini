# İstanbul Konut İlan Fiyatı Tahmini

## Proje Bilgileri

- Ad Soyad: Yaren Baltacı
- Öğrenci No: 2609131004
- Ders: Makine Öğrenmesi Prensipleri
- Proje Türü: Dönem Projesi

## 1. Projenin Amacı

Bu projenin amacı, İstanbul'daki konutların fiziksel ve konumsal
özelliklerini kullanarak makine öğrenmesi yöntemleriyle ilan
fiyatlarını tahmin etmektir.

Üç farklı regresyon modeli karşılaştırılmış ve en başarılı model
Streamlit tabanlı bir web uygulamasına aktarılmıştır.

## 2. Veri Seti

- Veri dönemi: 2023
- Başlangıç kayıt sayısı: 25.908
- Temizleme sonrası kayıt sayısı: 25.283
- Bağımsız değişken sayısı: 13
- İlçe sayısı: 39
- Farklı mahalle adı sayısı: 577
- Hedef değişken: Konut ilan fiyatı (TL)

Veri kaynağı:
https://github.com/senanurbalcioglu/ev_fiyat_tahmini

## 3. Kullanılan Teknolojiler

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Visual Studio Code

## 4. Veri Analizi ve Ön İşleme

- Eksik veri analizi
- Eksik değerlerin doldurulması
- Gereksiz sütunların kaldırılması
- Tekrarlanan kayıtların temizlenmesi
- Betimsel istatistikler
- IQR ile aykırı değer analizi
- Pearson korelasyon analizi
- One-Hot Encoding
- Grup temelli eğitim ve test ayrımı
- Üç katlı grup temelli çapraz doğrulama

## 5. Kullanılan Makine Öğrenmesi Modelleri

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## 6. Model Performans Sonuçları

| Model | MAE (TL) | RMSE (TL) | R² | Çapraz Doğrulama R² |
|---|---:|---:|---:|---:|
| Linear Regression | 843.616,52 | 1.271.270,92 | 0,7732 | 0,7635 |
| Decision Tree | 999.003,02 | 1.491.436,35 | 0,6878 | 0,6766 |
| Random Forest | 776.206,36 | 1.183.863,42 | 0,8033 | 0,7906 |

Deneysel sonuçlara göre Random Forest modeli seçilmiştir.

### Veri Setinin İndirilmesi

Veri seti aşağıdaki GitHub deposundan temin edilebilir:

https://github.com/senanurbalcioglu/ev_fiyat_tahmini

Depoda bulunan istanbul.csv dosyasını indirerek
proje klasörüne yerleştirin.

## 7. Kurulum

Projeyi çalıştırmak için Python 3.14 ve gerekli Python
kütüphaneleri bulunmalıdır.

Terminal üzerinden aşağıdaki komutu çalıştırın:

```bash
py -m pip install -r requirements.txt
```

Windows dışında py komutu bulunmuyorsa python veya python3
komutu kullanılabilir.

## 8. Uygulamanın Çalıştırılması

Terminalde proje klasörüne geçin.

Veri setinin ve eğitilmiş model dosyasının proje klasöründe
bulunduğundan emin olun.

Aşağıdaki komutu çalıştırın:

```bash
py -m streamlit run app.py
```

Uygulama varsayılan olarak aşağıdaki yerel adreste açılır:

http://localhost:8501

## 9. Modelin Yeniden Eğitilmesi

Modeli yeniden eğitmek veya veri analizi sonuçlarını
oluşturmak için aşağıdaki komutu çalıştırın:

```bash
py veri_analizi.py
```

Analiz sırasında açılan grafik pencerelerini kapatarak
sonraki işlemlere geçebilirsiniz.

## 10. Proje Dosyaları

| Dosya | Açıklama |
|---|---|
| app.py | Streamlit web uygulaması |
| veri_analizi.py | Veri analizi ve model eğitimi |
| istanbul.csv | Konut ilanları veri seti |
| ev_fiyati_modeli.joblib | Eğitilmiş model ve veri dönüştürücü |
| model_karsilastirma.csv | Model performans sonuçları |
| requirements.txt | Gerekli Python kütüphaneleri |
| Proje_Raporu.pdf | Akademik proje raporu |
| README.md | Proje açıklaması ve çalıştırma talimatları |

## 11. Veri Analizi Grafikleri

### Konut Fiyatlarının Dağılımı

![Fiyat Dağılımı](fiyat_dagilimi.png)

### Metrekare ve Fiyat İlişkisi

![Metrekare Fiyat İlişkisi](metrekare_fiyat_iliskisi.png)

### Korelasyon Isı Haritası

![Korelasyon Analizi](korelasyon_isı_haritasi.png)

### İlçelere Göre Medyan Fiyatlar

![İlçe Fiyatları](ilce_medyan_fiyatlari.png)

### Model Performans Karşılaştırması

![Model Karşılaştırması](model_r2_karsilastirmasi.png)

### Gerçek ve Tahmin Edilen Fiyatlar

![Tahmin Sonuçları](gercek_tahmin_karsilastirmasi.png)

## 12. Projenin Sınırlılıkları

Model 2023 yılına ait konut ilanlarıyla eğitilmiştir.
Üretilen tahminler güncel piyasa değerini veya gerçekleşmiş
satış fiyatını temsil etmemektedir.

R² değeri bir doğruluk yüzdesi değildir. Modelin tahminleri
profesyonel gayrimenkul değerlemesi yerine kullanılmamalıdır.

## 13. Proje Raporu

[Proje Raporu](Proje_Raporu.pdf)