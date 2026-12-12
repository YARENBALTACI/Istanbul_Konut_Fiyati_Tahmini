import streamlit as st
import pandas as pd
import joblib

# Sayfa ayarları

st.set_page_config(
    page_title="İstanbul Konut Fiyat Tahmini",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 İstanbul Konut Fiyat Tahmini")

st.write(
    "Makine öğrenmesi ile konut özelliklerine göre "
    "tahmini ilan fiyatı hesaplama uygulaması."
)

st.info(
    "Bu uygulama 2023 yılına ait konut ilanlarıyla "
    "eğitilmiş bir Random Forest modeli kullanmaktadır."
)

# Modelin yüklenmesi

@st.cache_resource
def model_yukle():
    return joblib.load("ev_fiyati_modeli.joblib")

model = model_yukle()

# Veri setinin yüklenmesi

@st.cache_data
def veri_yukle():
    return pd.read_csv("istanbul.csv")

df = veri_yukle()

# Konum bilgileri

st.divider()

st.subheader("Konum Bilgileri")

ilce = st.selectbox(
    "İlçe",
    sorted(df["Ilce"].dropna().unique())
)

mahalleler = df[df["Ilce"] == ilce]["Mahalle"]

mahalle = st.selectbox(
    "Mahalle",
    sorted(mahalleler.dropna().unique())
)

# Fiziksel konut özellikleri

st.divider()

st.subheader("Konut Özellikleri")

metrekare = st.number_input(
    "Brüt Metrekare (m²)",
    min_value=27,
    max_value=1000,
    value=110,
    step=1
)

oda_sayisi = st.number_input(
    "Oda Sayısı",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)

bina_yasi = st.selectbox(
    "Binanın Yaşı",
    [
        "0 (Yeni)",
        "1",
        "2",
        "3",
        "4",
        "5-10",
        "11-15",
        "16-20",
        "21 Ve Üzeri"
    ]
)

bulundugu_kat = st.number_input(
    "Bulunduğu Kat",
    min_value=-4,
    max_value=40,
    value=2,
    step=1
)

bina_kat_sayisi = st.number_input(
    "Binanın Kat Sayısı",
    min_value=1,
    max_value=99,
    value=5,
    step=1
)

banyo_sayisi = st.number_input(
    "Banyo Sayısı",
    min_value=1,
    max_value=5,
    value=1,
    step=1
)

# Diğer konut özellikleri

st.divider()

st.subheader("Diğer Konut Özellikleri")

isitma_tipi = st.selectbox(
    "Isıtma Tipi",
    sorted(df["Isıtma Tipi"].dropna().unique())
)

kredi_durumu = st.selectbox(
    "Krediye Uygunluk",
    [
        "Krediye Uygun",
        "Krediye Uygun Değil",
        "Bilinmiyor"
    ]
)

esya_durumu = st.selectbox(
    "Eşya Durumu",
    ["Boş", "Eşyalı", "Bilinmiyor"]
)

site_durumu = st.selectbox(
    "Site İçerisinde",
    sorted(df["Site İçerisinde"].dropna().unique())
)

kullanim_durumu = st.selectbox(
    "Kullanım Durumu",
    sorted(df["Kullanım Durumu"].dropna().unique())
)

# Fiyat tahmini

st.divider()

if st.button(
    "Fiyatı Tahmin Et",
    type="primary",
    width="stretch"
):

    # Girdi doğrulaması

    if bulundugu_kat > bina_kat_sayisi:

        st.error(
            "Konutun bulunduğu kat, binanın toplam "
            "kat sayısından büyük olamaz."
        )

    else:

        # Kullanıcı bilgilerinin DataFrame'e dönüştürülmesi

        konut_bilgileri = pd.DataFrame({
            "Oda Sayısı": [oda_sayisi],
            "Bulunduğu Kat": [bulundugu_kat],
            "Isıtma Tipi": [isitma_tipi],
            "Krediye Uygunluk": [kredi_durumu],
            "Eşya Durumu": [esya_durumu],
            "Site İçerisinde": [site_durumu],
            "Brüt Metrekare": [metrekare],
            "Binanın Yaşı": [bina_yasi],
            "Binanın Kat Sayısı": [bina_kat_sayisi],
            "Kullanım Durumu": [kullanim_durumu],
            "Banyo Sayısı": [banyo_sayisi],
            "Ilce": [ilce],
            "Mahalle": [mahalle]
        })

        # Random Forest modeli ile fiyat tahmini

        tahmin = model.predict(konut_bilgileri)[0]

        # Tahmin sonucunun gösterilmesi

        st.success("Fiyat tahmini başarıyla tamamlandı.")

        st.metric(
            "Tahmini Konut İlan Fiyatı",
            f"{tahmin:,.0f} TL".replace(",", ".")
        )

        st.caption(
            "Bu tahmin 2023 yılına ait verilere dayanmaktadır. "
            "Güncel piyasa değerini temsil etmez."
        )

# Model hakkında bilgiler

st.divider()

with st.expander("Model Hakkında"):

    st.write("**Kullanılan Algoritma:** Random Forest Regressor")

    st.write("**Veri Seti:** İstanbul Konut İlanları - 2023")

    st.metric("Analiz Edilen İlan Sayısı", "25.283")

    st.metric("Eğitim Verisi Sayısı", "20.243")

    st.metric("Test Verisi Sayısı", "5.040")

    st.metric("Test R² Değeri", "0,8033")

    st.metric("Çapraz Doğrulama R²", "0,7906")

    st.metric("Ortalama Mutlak Hata (MAE)", "776.206 TL")

    st.metric("Kök Ortalama Kare Hata (RMSE)", "1.183.863 TL")

    st.caption(
        "Performans değerleri proje kapsamında "
        "gerçekleştirilen model değerlendirmelerine aittir. "
        "Her konut için aynı tahmin başarısını garanti etmez."
    )