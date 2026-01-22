import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer #KELİME SAYACI
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# --- ADIM 1: Verileri Bilgisayara Tanıtalım ---
# İnternetten SMS listesini indiriyoruz
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
veri = pd.read_csv(url, sep='\t', header=None, names=['durum', 'mesaj'])

print("Veriden ilk 5 satır:")
print(veri.head())

# --- ADIM 2: Veriyi 'Eğitim' ve 'Test' Olarak İkiye Bölelim ---
# Mesajları ve bunların spam olup olmadığı bilgisini ayırıyoruz
mesajlar = veri['mesaj']
etiketler = veri['durum']

mesaj_egitim, mesaj_test, etiket_egitim, etiket_test = train_test_split(
    mesajlar, etiketler, test_size=0.20, random_state=42
)

# --- ADIM 3: Kelimeleri Sayılara Dönüştürdüm(Bilgisayarın Anlaması İçin) ---
kelime_sayici = CountVectorizer()
egitim_sayilari = kelime_sayici.fit_transform(mesaj_egitim)
test_sayilari = kelime_sayici.transform(mesaj_test)

# --- ADIM 4: Yapay Zekayı Eğitelim ---
# Naive Bayes modeli oluşturdum
model = MultinomialNB()
print("\nModel eğitiliyor...")
model.fit(egitim_sayilari, etiket_egitim)
print("Eğitim tamamlandı!")

# --- ADIM 5: Modelin Testi ve Sonucu ---
tahminler = model.predict(test_sayilari)
basari_orani = accuracy_score(etiket_test, tahminler)

print(f"\nModelin Doğruluk Oranı: %{basari_orani * 100:.2f}")

# --- BONUS: Kendi Mesajımızı Test Edelim ---
yeni_mesaj = ["Congratulations! You won a 1000 dollar gift card. Call now!"]
yeni_mesaj_sayi = kelime_sayici.transform(yeni_mesaj)
sonuc = model.predict(yeni_mesaj_sayi)

print(f"\nÖrnek Mesaj: {yeni_mesaj[0]}")
print(f"Sistemin Tahmini: {sonuc[0]}")