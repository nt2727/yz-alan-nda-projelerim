import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# --- ADIM 1: Veri Setini Yükleyelim ---
# MovieLens veri setinin küçük bir versiyonunu kullandım
print("Film verileri yükleniyor...")
movies = pd.read_csv('https://raw.githubusercontent.com/sidooms/MovieLens-100k-dataset/master/ml-100k/u.item', 
                     sep='|', encoding='latin-1', header=None, names=['movie_id', 'title'], usecols=[0, 1])

ratings = pd.read_csv('https://raw.githubusercontent.com/sidooms/MovieLens-100k-dataset/master/ml-100k/u.data', 
                      sep='\t', header=None, names=['user_id', 'movie_id', 'rating', 'timestamp'])

# İki tabloyu birleştirdim (Hangi kullanıcı hangi filme kaç puan verdi?)
veri = pd.merge(ratings, movies, on='movie_id')
print("Veri başarıyla birleştirildi.")

# --- ADIM 2: Veriyi Düzenleyelim (Pivot Table) ---
# Satırlarda kullanıcılar, sütunlarda filmler olacak şekilde bir tablo yaptım.
# Çok fazla film olduğu için sadece en çok oylanan filmleri alalım (Hata payını azaltır)
film_matrisi = veri.pivot_table(index='user_id', columns='title', values='rating')

# NaN (boş) değerleri 0 ile dolduralım (Puan verilmeyen filmler 0 olsun)
film_matrisi_dolu = film_matrisi.fillna(0)

# --- ADIM 3: Benzerlikleri Hesaplayalım ---
# Filmler arasındaki benzerliği 'Kosinüs Benzerliği' ile buluyoruz.
# Tabloyu ters çeviriyoruz (transpose) çünkü filmleri birbirleriyle kıyaslamak istiyoruz.
film_benzerlikleri = cosine_similarity(film_matrisi_dolu.T)
benzerlik_df = pd.DataFrame(film_benzerlikleri, index=film_matrisi.columns, columns=film_matrisi.columns)

# --- ADIM 4: Tavsiye Fonksiyonu ---
def film_onerisi_yap(film_adi, onerilecek_sayi=5):
    if film_adi not in benzerlik_df.columns:
        return "Maalesef bu film veri setimizde yok."
    
    # Seçilen filme en benzer filmleri sıraladım
    benzer_filmler = benzerlik_df[film_adi].sort_values(ascending=False)
    # Kendisini listeden çıkarıp ilk n tanesini döndürüyoruz
    return benzer_filmler.iloc[1:onerilecek_sayi+1]

# --- ADIM 5: Kenar Durum (Cold Start Problem) ---
# Eğer kullanıcı yeniyse ve hiç film izlemediyse, ona en popüler filmleri öneririz.
def yeni_kullanici_onerisi():
    print("\n[Cold Start] Yeni kullanıcı tespit edildi! En popüler filmler öneriliyor...")
    # En çok oylanan ve puanı yüksek olanları bulalım
    populer_filmler = veri.groupby('title')['rating'].agg(['count', 'mean'])
    # En az 100 kişinin oyladığı, puanı en yüksek 5 film
    return populer_filmler[populer_filmler['count'] > 100].sort_values(by='mean', ascending=False).head(5)

# --- TEST EDELİM ---
secilen_film = "Star Wars (1977)"
print(f"\n'{secilen_film}' filmini sevdiyseniz şunları da sevebilirsiniz:")
print(film_onerisi_yap(secilen_film))

# Yeni kullanıcı durumu testi
print(yeni_kullanici_onerisi())