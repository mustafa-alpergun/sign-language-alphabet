import os # Dosya yolları için
import cv2 # Görüntü işleme ve kamera için
import numpy as np # Matris işlemleri için
from sklearn.model_selection import train_test_split # Veriyi bölmek için
from tensorflow.keras import layers, models # Yapay zeka katmanları için

# --- 1. AYARLAR ---
IMG_SIZE = 64
# archive (3) içindeki 'Pre-Processed' klasörünü kullanıyoruz
VERI_YOLU = r"C:\Users\muham\Downloads\archive (3)\Gesture Image Pre-Processed Data"

def veri_yukle(yol):
    X, Y = [], []
    if not os.path.exists(yol):
        print("HATA: Veri yolu bulunamadı!")
        return None, None, None
        
    etiketler = sorted(os.listdir(yol)) 
    for i, harf in enumerate(etiketler):
        harf_yolu = os.path.join(yol, harf)
        if os.path.isdir(harf_yolu):
            print(f"'{harf}' harfi yükleniyor...")
            # Eğitim hızı için her harften 500 örnek alıyoruz
            dosyalar = os.listdir(harf_yolu)[:500] 
            for resim_adi in dosyalar:
                try:
                    img = cv2.imread(os.path.join(harf_yolu, resim_adi), cv2.IMREAD_GRAYSCALE)
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    X.append(img)
                    Y.append(i)
                except: continue
    return np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0, np.array(Y), etiketler

# --- 2. VERİ HAZIRLIĞI VE EĞİTİM ---
X, Y, harf_listesi = veri_yukle(VERI_YOLU)
if X is not None:
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(len(harf_listesi), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, Y_train, epochs=8, validation_data=(X_test, Y_test))

    # --- 3. CANLI KAMERA VE YAZICI ---
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) # Kamerayı başlat
    kelime = ""

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1) # Ayna görüntüsü
        
        # Mavi Tahmin Kutusu
        cv2.rectangle(frame, (350, 50), (600, 300), (255, 0, 0), 2)
        roi = frame[50:300, 350:600]
        
        # Görüntü İşleme
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Tahmin
        resized = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE)).reshape(1, 64, 64, 1) / 255.0
        tahmin = model.predict(resized, verbose=0)
        harf = harf_listesi[np.argmax(tahmin)]
        guven = np.max(tahmin)

        # Bilgileri Ekrana Yaz
        cv2.putText(frame, f"Harf: {harf} %{int(guven*100)}", (350, 40), 1, 1.5, (0, 255, 0), 2)
        cv2.putText(frame, f"Kelime: {kelime}", (20, 450), 1, 2, (255, 255, 255), 2)

        cv2.imshow("Isaret Dili Yazici", frame)
        cv2.imshow("Filtre", thresh) # Yapay zekanın ne gördüğünü gösteren pencere

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '): # Space ile harf ekle
            kelime += harf
        elif key == ord('c'): # C ile temizle
            kelime = ""
        elif key == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()