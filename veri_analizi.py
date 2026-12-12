import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
import joblib

df = pd.read_csv("istanbul.csv")

print(df.head())

print(df.shape)

print(df.columns)

df.info()

print(df.isnull().sum())

print((df.isnull().sum() / len(df) * 100).round(2))

df = df.drop(columns=["Unnamed: 0"])

print(df.shape)

df = df.drop(columns=[
    "Yapı Durumu",
    "Tapu Durumu",
    "Yatırıma Uygunluk",
    "WC Sayısı",
    "Balkon Sayısı"
])

print(df.shape)
print(df.columns)

print("\nKrediye Uygunluk Dağılımı:")
print(df["Krediye Uygunluk"].value_counts(dropna=False))

print("\nEşya Durumu Dağılımı:")
print(df["Eşya Durumu"].value_counts(dropna=False))

df["Krediye Uygunluk"] = df["Krediye Uygunluk"].fillna("Bilinmiyor")

df["Eşya Durumu"] = df["Eşya Durumu"].fillna("Bilinmiyor")

print("\nVeri Temizleme Sonrası Eksik Değerler:")
print(df.isnull().sum())

print("\nTekrarlanan Kayıt Sayısı:")
print(df.duplicated().sum())

print("\nTekrarlanan Kayıt Örnekleri:")
print(df[df.duplicated()].head(10))

orijinal_df = pd.read_csv("istanbul.csv")

orijinal_df = orijinal_df.drop(columns=["Unnamed: 0"])

print("\nOrijinal Veri Setindeki Tekrar Sayısı:")
print(orijinal_df.duplicated().sum())

df = df[~orijinal_df.duplicated()]

print("\nTekrarlar Kaldırıldıktan Sonraki Boyut:")
print(df.shape)

pd.set_option("display.float_format", "{:.2f}".format)

print("\nBetimsel İstatistikler:")
print(df.describe())

print("\nEn Büyük 10 Konut:")

print(df.nlargest(10, "Brüt Metrekare")[
    ["Fiyat", "Brüt Metrekare", "Oda Sayısı", "Ilce"]
])

print("\nEn Yüksek Katlı 10 Bina:")

print(df.nlargest(10, "Binanın Kat Sayısı")[
    ["Fiyat", "Binanın Kat Sayısı", "Bulunduğu Kat", "Ilce"]
])

Q1 = df["Brüt Metrekare"].quantile(0.25)
Q3 = df["Brüt Metrekare"].quantile(0.75)

IQR = Q3 - Q1

alt_sinir = Q1 - 1.5 * IQR
ust_sinir = Q3 + 1.5 * IQR

print("\nMetrekare IQR Analizi:")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Alt Sınır:", alt_sinir)
print("Üst Sınır:", ust_sinir)

aykiri_degerler = df[
    (df["Brüt Metrekare"] < alt_sinir) |
    (df["Brüt Metrekare"] > ust_sinir)
]

print("\nMetrekare Aykırı Değer Sayısı:")
print(len(aykiri_degerler))

aykiri_oran = len(aykiri_degerler) / len(df) * 100

print("Aykırı Değer Oranı (%):", round(aykiri_oran, 2))

hatali_kat = df[
    df["Bulunduğu Kat"] > df["Binanın Kat Sayısı"]
]

print("\nTutarsız Kat Bilgisi Sayısı:")
print(len(hatali_kat))

print(hatali_kat[
    ["Bulunduğu Kat", "Binanın Kat Sayısı", "Ilce"]
].head(10))

df["Metrekare Fiyatı"] = df["Fiyat"] / df["Brüt Metrekare"]

print("\nMetrekare Fiyatı İstatistikleri:")
print(df["Metrekare Fiyatı"].describe())

print("\nBina Yaşı Kategorileri:")
print(df["Binanın Yaşı"].unique())

print("\nBina Yaşı Dağılımı:")
print(df["Binanın Yaşı"].value_counts())

print("\nŞehirler:")
print(df["Sehir"].unique())

print("\nFarklı İlçe Sayısı:")
print(df["Ilce"].nunique())

print("\nFarklı Mahalle Sayısı:")
print(df["Mahalle"].nunique())

df = df.drop(columns=["Sehir"])

print("\nŞehir Sütunu Kaldırıldıktan Sonraki Boyut:")
print(df.shape)

plt.figure(figsize=(10, 6))

plt.hist(df["Fiyat"] / 1000000, bins=30, edgecolor="black")

plt.title("İstanbul Konut İlan Fiyatlarının Dağılımı")

plt.xlabel("Konut Fiyatı (Milyon TL)")

plt.ylabel("Konut Sayısı")
plt.savefig("fiyat_dagilimi.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nFiyat Dağılımının Çarpıklık Katsayısı:")
print(df["Fiyat"].skew())

plt.figure(figsize=(10, 6))

plt.scatter(df["Brüt Metrekare"], df["Fiyat"] / 1000000,
            alpha=0.3, s=10)

plt.title("Brüt Metrekare ile Konut Fiyatı Arasındaki İlişki")

plt.xlabel("Brüt Metrekare (m²)")

plt.ylabel("Konut Fiyatı (Milyon TL)")

plt.savefig("metrekare_fiyat_iliskisi.png", dpi=300, bbox_inches="tight")

plt.show()

korelasyon = df["Brüt Metrekare"].corr(df["Fiyat"])

print("\nMetrekare ve Fiyat Arasındaki Korelasyon:")
print(round(korelasyon, 4))

sayisal_veriler = df.select_dtypes(include="number")

sayisal_veriler = sayisal_veriler.drop(columns=["Metrekare Fiyatı"])

korelasyon_matrisi = sayisal_veriler.corr()

print("\nKorelasyon Matrisi:")
print(korelasyon_matrisi.round(4))

plt.figure(figsize=(10, 8))

sns.heatmap(
    korelasyon_matrisi,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Konut Özellikleri Korelasyon Isı Haritası")

plt.tight_layout()

plt.savefig("korelasyon_isı_haritasi.png", dpi=300, bbox_inches="tight")

plt.show()

ilce_ortalama_fiyat = df.groupby("Ilce")["Fiyat"].mean()

ilce_ortalama_fiyat = ilce_ortalama_fiyat.sort_values(ascending=False)

print("\nİlçelerin Ortalama Fiyat Sıralaması:")
print(ilce_ortalama_fiyat)

ilce_istatistikleri = df.groupby("Ilce")["Fiyat"].agg(
    ["count", "mean", "median"]
)

ilce_istatistikleri.columns = [
    "İlan Sayısı",
    "Ortalama Fiyat",
    "Medyan Fiyat"
]

ilce_istatistikleri = ilce_istatistikleri.sort_values(
    by="Medyan Fiyat",
    ascending=False
)

print("\nİlçelere Göre Detaylı Fiyat İstatistikleri:")
print(ilce_istatistikleri)

plt.figure(figsize=(12, 12))

plt.barh(
    ilce_istatistikleri.index,
    ilce_istatistikleri["Medyan Fiyat"] / 1000000
)

plt.gca().invert_yaxis()

plt.title("İlçelere Göre Medyan Konut İlan Fiyatları")

plt.xlabel("Medyan Fiyat (Milyon TL)")
plt.ylabel("İlçeler")

plt.tight_layout()

plt.savefig("ilce_medyan_fiyatlari.png", dpi=300, bbox_inches="tight")

plt.show()

X = df.drop(columns=["Fiyat", "Metrekare Fiyatı"])

y = df["Fiyat"]

print("\nBağımsız Değişkenlerin Boyutu:")
print(X.shape)

print("\nBağımlı Değişkenin Boyutu:")
print(y.shape)

print("\nAynı Konut Özelliklerine Sahip Tekrarlanan Kayıt Sayısı:")
print(X.duplicated().sum())

gruplar = pd.util.hash_pandas_object(X, index=False)

ayirici = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

egitim_indeksleri, test_indeksleri = next(
    ayirici.split(X, y, groups=gruplar)
)

X_train = X.iloc[egitim_indeksleri]
X_test = X.iloc[test_indeksleri]

y_train = y.iloc[egitim_indeksleri]
y_test = y.iloc[test_indeksleri]

print("\nEğitim ve Test Verilerinin Boyutları:")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

ortak_gruplar = set(gruplar.iloc[egitim_indeksleri]) & set(
    gruplar.iloc[test_indeksleri]
)

print("\nOrtak Grup Sayısı:", len(ortak_gruplar))

sayisal_sutunlar = X_train.select_dtypes(
    include="number"
).columns.tolist()

kategorik_sutunlar = X_train.select_dtypes(
    exclude="number"
).columns.tolist()

print("\nSayısal Sütunlar:")
print(sayisal_sutunlar)

print("\nKategorik Sütunlar:")
print(kategorik_sutunlar)

print("\nSayısal Sütun Sayısı:", len(sayisal_sutunlar))

print("Kategorik Sütun Sayısı:", len(kategorik_sutunlar))

donusturucu = ColumnTransformer(
    transformers=[
        ("kategorik", OneHotEncoder(handle_unknown="ignore"), kategorik_sutunlar),
        ("sayisal", "passthrough", sayisal_sutunlar)
    ]
)

X_train_encoded = donusturucu.fit_transform(X_train)

X_test_encoded = donusturucu.transform(X_test)

print("\nKodlama Öncesi Eğitim Verisi:")
print(X_train.shape)

print("\nKodlama Sonrası Eğitim Verisi:")
print(X_train_encoded.shape)

print("\nKodlama Öncesi Test Verisi:")
print(X_test.shape)

print("\nKodlama Sonrası Test Verisi:")
print(X_test_encoded.shape)

# Doğrusal Regresyon Modeli

linear_model = LinearRegression()

linear_model.fit(X_train_encoded, y_train)

print("\nDoğrusal Regresyon Modeli Eğitildi.")

y_pred_linear = linear_model.predict(X_test_encoded)

karsilastirma = pd.DataFrame({
    "Gerçek Fiyat": y_test.to_numpy(),
    "Tahmin Edilen Fiyat": y_pred_linear
})

print("\nDoğrusal Regresyon Tahminleri:")
print(karsilastirma.head(10))

# Doğrusal Regresyon Performans Değerlendirmesi

mae_linear = mean_absolute_error(y_test, y_pred_linear)

mse_linear = mean_squared_error(y_test, y_pred_linear)

rmse_linear = root_mean_squared_error(y_test, y_pred_linear)

r2_linear = r2_score(y_test, y_pred_linear)

print("\nDoğrusal Regresyon Performans Sonuçları:")

print("MAE:", round(mae_linear, 2))
print("MSE:", round(mse_linear, 2))
print("RMSE:", round(rmse_linear, 2))
print("R2:", round(r2_linear, 4))

# Karar Ağacı Regresyon Modeli

tree_model = DecisionTreeRegressor(
    max_depth=10,
    random_state=42
)

tree_model.fit(X_train_encoded, y_train)

print("\nKarar Ağacı Modeli Eğitildi.")

y_pred_tree = tree_model.predict(X_test_encoded)

mae_tree = mean_absolute_error(y_test, y_pred_tree)

mse_tree = mean_squared_error(y_test, y_pred_tree)

rmse_tree = root_mean_squared_error(y_test, y_pred_tree)

r2_tree = r2_score(y_test, y_pred_tree)

print("\nKarar Ağacı Performans Sonuçları:")

print("MAE:", round(mae_tree, 2))
print("MSE:", round(mse_tree, 2))
print("RMSE:", round(rmse_tree, 2))
print("R2:", round(r2_tree, 4))

# Random Forest Regresyon Modeli

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_encoded, y_train)

print("\nRandom Forest Modeli Eğitildi.")

y_pred_rf = rf_model.predict(X_test_encoded)

mae_rf = mean_absolute_error(y_test, y_pred_rf)

mse_rf = mean_squared_error(y_test, y_pred_rf)

rmse_rf = root_mean_squared_error(y_test, y_pred_rf)

r2_rf = r2_score(y_test, y_pred_rf)

print("\nRandom Forest Performans Sonuçları:")

print("MAE:", round(mae_rf, 2))
print("MSE:", round(mse_rf, 2))
print("RMSE:", round(rmse_rf, 2))
print("R2:", round(r2_rf, 4))

model_sonuclari = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "MAE": [
        mae_linear,
        mae_tree,
        mae_rf
    ],
    "MSE": [
        mse_linear,
        mse_tree,
        mse_rf
    ],
    "RMSE": [
        rmse_linear,
        rmse_tree,
        rmse_rf
    ],
    "R2": [
        r2_linear,
        r2_tree,
        r2_rf
    ]
})

print("\nModel Karşılaştırma Tablosu:")
print(model_sonuclari)

model_sonuclari.to_csv(
    "model_karsilastirma.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.bar(
    model_sonuclari["Model"],
    model_sonuclari["R2"]
)

plt.title("Makine Öğrenmesi Modellerinin R² Karşılaştırması")

plt.xlabel("Makine Öğrenmesi Modelleri")
plt.ylabel("R² Değeri")

plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    "model_r2_karsilastirmasi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Grup Temelli Çapraz Doğrulama

egitim_gruplari = gruplar.iloc[egitim_indeksleri]

cv = GroupKFold(n_splits=3)

modeller = {
    "Linear Regression": linear_model,
    "Decision Tree": tree_model,
    "Random Forest": rf_model
}

print("\nÇapraz Doğrulama Sonuçları:")

for model_adi, model in modeller.items():

    pipeline = Pipeline([
        ("donusturucu", donusturucu),
        ("model", model)
    ])

    skorlar = cross_val_score(
        pipeline,
        X_train,
        y_train,
        groups=egitim_gruplari,
        cv=cv,
        scoring="r2"
    )

    print("\nModel:", model_adi)
    print("R2 Skorları:", skorlar)
    print("Ortalama R2:", round(skorlar.mean(), 4))
    print("Standart Sapma:", round(skorlar.std(), 4))

# Gerçek ve Tahmin Edilen Fiyatların Karşılaştırılması

plt.figure(figsize=(10, 7))

plt.scatter(
    y_test / 1000000,
    y_pred_rf / 1000000,
    alpha=0.3,
    s=10
)

minimum = min(y_test.min(), y_pred_rf.min()) / 1000000

maksimum = max(y_test.max(), y_pred_rf.max()) / 1000000

plt.plot(
    [minimum, maksimum],
    [minimum, maksimum],
    color="red",
    linestyle="--",
    label="İdeal Tahmin"
)

plt.title("Random Forest - Gerçek ve Tahmin Edilen Konut Fiyatları")

plt.xlabel("Gerçek Fiyat (Milyon TL)")

plt.ylabel("Tahmin Edilen Fiyat (Milyon TL)")

plt.legend()

plt.tight_layout()

plt.savefig(
    "gercek_tahmin_karsilastirmasi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

nihai_model = Pipeline([
    ("donusturucu", donusturucu),
    ("model", rf_model)
])

joblib.dump(nihai_model, "ev_fiyati_modeli.joblib")

print("\nRandom Forest modeli başarıyla kaydedildi.")

yuklenen_model = joblib.load("ev_fiyati_modeli.joblib")

ornek_konut = X_test.head(1)

tahmin = yuklenen_model.predict(ornek_konut)

print("\nKaydedilen Modelin Testi:")
print("Gerçek Fiyat:", y_test.iloc[0])
print("Tahmin Edilen Fiyat:", round(tahmin[0], 2))
print("Önceki Model Tahmini:", round(y_pred_rf[0], 2))