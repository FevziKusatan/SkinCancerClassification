import os
import matplotlib.pyplot as plt
import tensorflow as tf
from keras import layers, models, optimizers, callbacks


train_path = r"C:\Users\Fevzi\OneDrive\Desktop\DerinÖğrenmeProje\train"
test_path = r"C:\Users\Fevzi\OneDrive\Desktop\DerinÖğrenmeProje\test"

IMAGE_SIZE = (224,224)
BATCH_SIZE = 32
EPOCHS = 20

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    validation_split=0.2, # Eğitim verisinin %20'sini validasyon için ayır
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary' 
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    validation_split=0.2, # Eğitim verisinin %20'sini validasyon için ayır
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

data_augmentation = tf.keras.Sequential([
  layers.RandomFlip("horizontal_and_vertical"), # Hem yatay hem dikey çevir
  layers.RandomRotation(0.2),                   # %20 oranında rastgele döndür
  layers.RandomZoom(0.1),                       # %10 oranında rastgele yakınlaş
  layers.RandomContrast(0.2)                    # Kontrastı %20 oranında değiştir
])

# veri setinin modele yüklenme aşamasının optimizasyonu
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


model=models.Sequential() # Sequential model oluşturuyoruz
model.add(layers.Input(shape=(224, 224, 3)))
model.add(data_augmentation)
model.add(layers.Rescaling(1./255)) # Slaytlardaki rescale=1./255 işleminin karşılığı

# Evrişim Katmanları
model.add(layers.Conv2D(32, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(128, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

model.add(layers.Conv2D(128, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

# Sınıflandırıcı Katmanlar
model.add(layers.Flatten())
model.add(layers.Dense(512, activation='relu'))

# AŞIRI ÖĞRENMEYİ (OVERFITTING) ÖNLEMEK İÇİN EKLENDİ (Slayt 339)
model.add(layers.Dropout(0.5)) 

# Çıktı Katmanı
model.add(layers.Dense(1, activation='sigmoid'))

model.summary()

# --- 5. DERLEME VE EĞİTİM ---
# Sınıflandırma tıbbi olduğu için Accuracy yanına Recall (Duyarlılık) metriğini de ekledik.
model.compile(
    loss="binary_crossentropy",
    optimizer=optimizers.RMSprop(learning_rate=1e-4),
    metrics=["accuracy", tf.keras.metrics.Recall(name='recall')]
)

# Eğitimi Başlat
print("Eğitim başlatılıyor...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(12, 5))

# Başarı (Accuracy) Grafiği
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, 'bo-', label='Eğitim Başarısı (Training Acc)')
plt.plot(epochs_range, val_acc, 'b-', label='Doğrulama Başarısı (Validation Acc)')
plt.title('Eğitim ve Doğrulama Başarısı')
plt.legend()

# Kayıp (Loss) Grafiği
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, 'ro-', label='Eğitim Kaybı (Training Loss)')
plt.plot(epochs_range, val_loss, 'r-', label='Doğrulama Kaybı (Validation Loss)')
plt.title('Eğitim ve Doğrulama Kaybı')
plt.legend()

plt.show()