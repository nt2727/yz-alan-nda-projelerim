import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# --- ADIM 1: Veri Setini İndiriyoruz ---
# MNIST, el yazısı rakamların olduğu en ünlü başlangıç veri setidir.
print("Veriler yükleniyor...")
mnist = tf.keras.datasets.mnist
(resim_egitim, etiket_egitim), (resim_test, etiket_test) = mnist.load_data()

# --- ADIM 2: Veriyi Hazırlama (Normalizasyon) ---
# Resimler 0-255 arası değerlerden oluşur. 
# Bilgisayarın daha hızlı öğrenmesi için bunları 0 ile 1 arasına çekiyoruz.
resim_egitim = resim_egitim / 255.0
resim_test = resim_test / 255.0

# --- ADIM 3: Basit Bir Yapay Sinir Ağı Kuruyorum ---
modelim = models.Sequential([
    # 28x28 boyutundaki resmi tek bir liste haline getiriyorum (Düzleştirme)
    layers.Flatten(input_shape=(28, 28)),
    
    # İlk katman: 128 nöronlu, 'relu' aktivasyonlu (Öğrenmenin kalbi burası)
    layers.Dense(128, activation='relu'),
    
    # Çıkış katmanı: 10 nöron (0'dan 9'a kadar olan rakamlar için)
    layers.Dense(10, activation='softmax')
])

# Modeli derleyelim
modelim.compile(optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy'])

# --- ADIM 4: Modeli Eğitme ---
print("\nEğitim başlıyor (Lütfen bekleyin)...")
modelim.fit(resim_egitim, etiket_egitim, epochs=5) # 5 tur eğitim yeterli

# --- ADIM 5: Test ve Sonuç ---
test_kaybi, test_dogrulugu = modelim.evaluate(resim_test, etiket_test)
print(f"\nTest Sonucu - Doğruluk Oranı: %{test_dogrulugu * 100:.2f}")

# --- ADIM 6: Kenar Durumlar (Edge-Cases) ve Hataları İnceleme ---
# Modelin "yanlış anladığı" veya zorlandığı bir resmi bulup ekrana basalım.
tahminler = modelim.predict(resim_test)
tahmin_edilen_rakamlar = np.argmax(tahminler, axis=1)

# Yanlış tahmin edilenlerin listesini bulalım
hatali_indeksler = np.where(tahmin_edilen_rakamlar != etiket_test)[0]

print(f"Toplam {len(resim_test)} test verisinde {len(hatali_indeksler)} hata yapıldı.")

# İlk hatalı tahmini görselleştirelim (Bulanık veya kötü yazılmış olabilir)
indeks = hatali_indeksler[0]
plt.imshow(resim_test[indeks], cmap='gray')
plt.title(f"Gerçek: {etiket_test[indeks]} | Modelin Tahmini: {tahmin_edilen_rakamlar[indeks]}")
plt.show()

# --- BONUS: Kendi Rakamımızı Tahmin Ettirelim ---
# (Sistemden rastgele bir resim seçip deniyoruz)
ornek_no = 15
tahmin = modelim.predict(resim_test[ornek_no].reshape(1, 28, 28))
print(f"\nSeçilen {ornek_no}. resim için tahmin: {np.argmax(tahmin)}")