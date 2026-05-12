# 🔬 Skin Cancer Classification

> Dermoskopik görüntüler üzerinde **sıfırdan tasarlanmış özel CNN mimarileri** ile iyi huylu **(benign)** ve kötü huylu **(malignant)** cilt kanseri sınıflandırması.
> Bu repoda 4 farklı mimari denenmiş, en iyi sonucu veren model commit edilmiştir.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?logo=python" />
  <img src="https://img.shields.io/badge/Keras-3.x-red?logo=keras" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Task-Binary%20Classification-green" />
  <img src="https://img.shields.io/badge/Best%20Accuracy-%2584%25-brightgreen" />
</p>

---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Veri Seti Yapısı](#-veri-seti-yapısı)
- [Ortak Ayarlar](#-ortak-ayarlar)
- [Deneme 1 — Temel CNN](#-deneme-1--temel-cnn)
- [Deneme 2 — Derin CNN + GlobalAvgPool](#-deneme-2--derin-cnn--globalavgpool)
- [Deneme 3 — Genişletilmiş CNN + Dense(256)](#-deneme-3--genişletilmiş-cnn--dense256)
- [Deneme 4 — Genişletilmiş CNN + Dense(512)](#-deneme-4--genişletilmiş-cnn--dense512)
- [Genel Karşılaştırma](#-genel-karşılaştırma)
- [Kurulum ve Kullanım](#-kurulum-ve-kullanım)
- [Gereksinimler](#-gereksinimler)

---

##  Proje Hakkında

Bu proje, cilt kanseri görüntülerini **Benign (İyi Huylu)** ve **Malignant (Kötü Huylu)** olarak sınıflandırmak amacıyla geliştirilmiştir. Hiçbir önceden eğitilmiş model (transfer learning) kullanılmadan, **sıfırdan 4 farklı CNN mimarisi** tasarlanmış ve her birinin performansı ölçülmüştür. En iyi sonucu veren mimari projenin son hali olarak commit edilmiştir.

###  Özellikler

-  Transfer learning kullanılmadan sıfırdan 4 farklı CNN mimarisi
-  Keras `image_dataset_from_directory` API ile dizin tabanlı veri yükleme
-  Model içi Data Augmentation (eğitimde aktif, inference'ta otomatik devre dışı)
-  `cache()` + `shuffle()` + `prefetch(AUTOTUNE)` ile optimize veri pipeline
-  Her denemede Accuracy/Loss grafikleri, Confusion Matrix ve Classification Report
-  Binary sınıflandırma: Benign / Malignant

---

##  Veri Seti Yapısı

```
dataset/
├── train/
│   ├── benign/           # İyi huylu cilt lezyonu görüntüleri
│   └── malignant/        # Kötü huylu cilt lezyonu görüntüleri
└── test/
    ├── benign/           # 360 görüntü
    └── malignant/        # 300 görüntü
```

> Toplam test seti: **660 görüntü** (360 benign + 300 malignant)

---

## ⚙️ Ortak Ayarlar

Tüm denemelerde aşağıdaki sabit ayarlar kullanılmıştır:

| Parametre | Değer |
|-----------|-------|
| Görüntü Boyutu | 224 × 224 |
| Batch Size | 32 |
| Epoch | 25 |
| Optimizer | RMSprop (lr=1e-4) |
| Loss Function | Binary Crossentropy |
| Çıkış Aktivasyonu | Sigmoid |
| Validation Split | %20 |
| Karar Eşiği | 0.5 |

### Veri Artırma (Data Augmentation)

```python
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.2)
])
```

---

##  Deneme 1 — Temel CNN

### Mimari

```
Input (224×224×3)
       │
  Augmentation + Rescaling(÷255)
       │
Conv2D(32, 3×3) → ReLU → MaxPool(2×2)
       │
Conv2D(64, 3×3) → ReLU → MaxPool(2×2)
       │
Conv2D(128, 3×3) → ReLU → MaxPool(2×2)
       │
Conv2D(128, 3×3) → ReLU → MaxPool(2×2)
       │
    Flatten
       │
Dense(512) → ReLU → Dropout(0.5)
       │
Dense(1) → Sigmoid
```

```python
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Flatten())
model.add(layers.Dense(512, activation='relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation='sigmoid'))
```

### Eğitim Grafikleri
![Deneme 1 Accuracy Loss](Sonuçlar/DerinÖğrenme1_DenemeAccuracyLoss.png)

### Classification Report

| Sınıf | Precision | Recall | F1-Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| Benign | 0.90 | 0.81 | 0.85 | 360 |
| Malignant | 0.79 | 0.89 | 0.84 | 300 |
| **Accuracy** | | | **0.84** | **660** |
| Macro Avg | 0.84 | 0.85 | 0.84 | 660 |
| Weighted Avg | 0.85 | 0.84 | 0.84 | 660 |

### Confusion Matrix

![Deneme 1 Confusion Matrix](Sonuçlar/DerinÖğrenme1_DenemeConfusion.png)

| | Tahmin: Benign | Tahmin: Malignant |
|--|:-:|:-:|
| **Gerçek: Benign** | ✅ 291 | ❌ 69 |
| **Gerçek: Malignant** | ❌ 34 | ✅ 266 |

###  Değerlendirme
-  **En yüksek genel doğruluk: %84** — 4 deneme arasında en iyi accuracy
-  Malignant Recall **0.89**: Kötü huylu vakaların büyük çoğunluğu yakalandı
-  Benign Precision **0.90**: Benign tahminlerin %90'ı doğru
-  Flatten kullanıldığı için parametre sayısı diğerlerine göre yüksek

---

## 🧪 Deneme 2 — Derin CNN + GlobalAvgPool

### Mimari

```
Input (224×224×3)
       │
  Augmentation + Rescaling(÷255)
       │
Conv2D(32) → ReLU
Conv2D(32) → ReLU → MaxPool(2×2)
       │
Conv2D(64) → ReLU
Conv2D(64) → ReLU → MaxPool(2×2)
       │
Conv2D(128) → ReLU → MaxPool(2×2)
       │
Conv2D(256) → ReLU → MaxPool(2×2)
       │
GlobalAveragePooling2D            ← Flatten yerine GAP
       │
Dense(512) → ReLU → Dropout(0.5)
       │
Dense(1) → Sigmoid
```

```python
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(256, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.GlobalAveragePooling2D())
model.add(layers.Dense(512, activation='relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation='sigmoid'))
```

>  **Deneme 1'den farkı:** Her blokta çift Conv2D, Flatten → `GlobalAveragePooling2D`, derinlik 256 filtreye çıkarıldı

### Eğitim Grafikleri
![Deneme 2 Accuracy Loss](Sonuçlar/DerinÖğrenmeProje2_DenemeAccuracy.png)

### Classification Report

| Sınıf | Precision | Recall | F1-Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| Benign | 0.95 | 0.66 | 0.78 | 360 |
| Malignant | 0.70 | 0.96 | 0.81 | 300 |
| **Accuracy** | | | **0.80** | **660** |
| Macro Avg | 0.83 | 0.81 | 0.80 | 660 |
| Weighted Avg | 0.84 | 0.80 | 0.79 | 660 |

### Confusion Matrix

![Deneme 2 Confusion Matrix](Sonuçlar/DerinÖğrenmeProje2_DenemeConfusionMatrix.png)

| | Tahmin: Benign | Tahmin: Malignant |
|--|:-:|:-:|
| **Gerçek: Benign** | ✅ 238 | ❌ 122 |
| **Gerçek: Malignant** | ❌ 12 | ✅ 288 |

###  Değerlendirme
-  Genel doğruluk **%80** — Deneme 1'den düşük
-  Malignant Recall **0.96** — 4 deneme arasında en yüksek, sadece 12 malignant kaçırıldı
-  Benign Recall **0.66** — 122 benign görüntü yanlış malignant tahmin edildi (yüksek FP)
-  Model malignant'a eğilimli; medikal açıdan yüksek sensitivity avantajlı ancak FP oranı yüksek

---

##  Deneme 3 — Genişletilmiş CNN + Dense(256)

### Mimari

```
Input (224×224×3)
       │
  Augmentation + Rescaling(÷255)
       │
Conv2D(32) → ReLU
Conv2D(32) → ReLU
Conv2D(32) → ReLU → MaxPool(2×2)   ← İlk blokta 3 katman
       │
Conv2D(64) → ReLU
Conv2D(64) → ReLU → MaxPool(2×2)
       │
Conv2D(128) → ReLU → MaxPool(2×2)
       │
Conv2D(256) → ReLU → MaxPool(2×2)
       │
GlobalAveragePooling2D
       │
Dense(256) → ReLU → Dropout(0.5)   ← 512 → 256
       │
Dense(1) → Sigmoid
```

```python
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(256, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.GlobalAveragePooling2D())
model.add(layers.Dense(256, activation='relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation='sigmoid'))
```

>  **Deneme 2'den farkı:** İlk blokta 3. Conv2D(32) eklendi, Dense 512 → 256'ya küçültüldü

### Eğitim Grafikleri
![Deneme 3 Accuracy Loss](Sonuçlar/AccuracyLoss.png)

### Classification Report

| Sınıf | Precision | Recall | F1-Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| Benign | 0.85 | 0.79 | 0.82 | 360 |
| Malignant | 0.77 | 0.84 | 0.80 | 300 |
| **Accuracy** | | | **0.81** | **660** |
| Macro Avg | 0.81 | 0.81 | 0.81 | 660 |
| Weighted Avg | 0.81 | 0.81 | 0.81 | 660 |

### Confusion Matrix

![Deneme 3 Confusion Matrix](Sonuçlar/ConfusionMatrix_3.png)

| | Tahmin: Benign | Tahmin: Malignant |
|--|:-:|:-:|
| **Gerçek: Benign** | ✅ 283 | ❌ 77 |
| **Gerçek: Malignant** | ❌ 48 | ✅ 252 |

###  Değerlendirme
-  Genel doğruluk **%81** — Deneme 2'den iyi, Deneme 1'den düşük
-  Benign ve Malignant arasında daha dengeli performans
-  Dense küçültülünce (256) model kapasitesi azaldı, daha dengeli ama peak performans düştü

---

##  Deneme 4 — Genişletilmiş CNN + Dense(512)

>  **Bu deneme en dengeli sonucu vermiş ve repoya commit edilmiştir.**

### Mimari

```
Input (224×224×3)
       │
  Augmentation + Rescaling(÷255)
       │
Conv2D(32) → ReLU
Conv2D(32) → ReLU
Conv2D(32) → ReLU → MaxPool(2×2)
       │
Conv2D(64) → ReLU
Conv2D(64) → ReLU → MaxPool(2×2)
       │
Conv2D(128) → ReLU → MaxPool(2×2)
       │
Conv2D(256) → ReLU → MaxPool(2×2)
       │
GlobalAveragePooling2D
       │
Dense(512) → ReLU → Dropout(0.5)   ← 256 → 512 geri büyütüldü
       │
Dense(1) → Sigmoid
```

```python
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.Conv2D(32, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(256, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.GlobalAveragePooling2D())
model.add(layers.Dense(512, activation='relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation='sigmoid'))

model.compile(
    loss="binary_crossentropy",
    optimizer=optimizers.RMSprop(learning_rate=1e-4),
    metrics=["accuracy", tf.keras.metrics.Recall(name='recall')]
)
```

>  **Deneme 3'ten farkı:** Dense katmanı 256 → 512'ye büyütüldü

### Eğitim Grafikleri
![Deneme 4 Accuracy Loss](Sonuçlar/Figure_1.png)

### Classification Report

| Sınıf | Precision | Recall | F1-Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| Benign | 0.93 | 0.72 | 0.81 | 360 |
| Malignant | 0.73 | 0.93 | 0.82 | 300 |
| **Accuracy** | | | **0.82** | **660** |
| Macro Avg | 0.83 | 0.82 | 0.81 | 660 |
| Weighted Avg | 0.84 | 0.82 | 0.81 | 660 |

### Confusion Matrix

![Deneme 4 Confusion Matrix](Sonuçlar/ConfusionMatrix_4.png)

| | Tahmin: Benign | Tahmin: Malignant |
|--|:-:|:-:|
| **Gerçek: Benign** | ✅ 259 | ❌ 101 |
| **Gerçek: Malignant** | ❌ 21 | ✅ 279 |

###  Değerlendirme
-  Genel doğruluk **%82**
-  Malignant Recall **0.93** — Kötü huylu vakaların %93'ü yakalandı, sadece 21 kaçırıldı
-  Benign Precision **0.93** — Benign tahminlerin %93'ü doğru
-  İki sınıf arasında en dengeli F1-Score dağılımı (0.81 / 0.82)
-  Accuracy ile Malignant Recall dengesi açısından en başarılı mimari

---

## 📊 Genel Karşılaştırma

| | Deneme 1 | Deneme 2 | Deneme 3 | Deneme 4  |
|--|:-:|:-:|:-:|:-:|
| **Son Pooling** | Flatten | GlobalAvgPool | GlobalAvgPool | GlobalAvgPool |
| **Conv Blokları** | 32→64→128→128 | 32×2→64×2→128→256 | 32×3→64×2→128→256 | 32×3→64×2→128→256 |
| **Dense** | 512 | 512 | 256 | 512 |
| **Accuracy** | **%84** | %80 | %81 | %82 |
| **Benign Precision** | 0.90 | **0.95** | 0.85 | 0.93 |
| **Benign Recall** | 0.81 | 0.66 | 0.79 | 0.72 |
| **Malignant Precision** | 0.79 | 0.70 | 0.77 | 0.73 |
| **Malignant Recall** | 0.89 | **0.96** | 0.84 | 0.93 |
| **Macro F1** | **0.84** | 0.80 | 0.81 | 0.81 |
| **Commit Edildi?** | ❌ | ❌ | ❌ | ✅ |

###  Genel Çıkarımlar

- **En yüksek accuracy:** Deneme 1 (%84) — Flatten tabanlı basit mimari
- **En yüksek Malignant Recall:** Deneme 2 (0.96) — Medikal açıdan en az tümör kaçırma
- **En dengeli mimari:** Deneme 4 (%82 accuracy + 0.93 malignant recall) → **Commit edildi**
- `GlobalAveragePooling2D`, `Flatten`'a kıyasla parametre sayısını önemli ölçüde azaltır ve overfitting'e karşı daha dayanıklıdır
- İlk blokta 3 adet Conv2D(32) kullanımı, düşük seviye görsel özellik öğrenimini güçlendirdi

---

##  Kurulum ve Kullanım

### 1. Repoyu Klonlayın

```bash
git clone https://github.com/FevziKusatan/SkinCancerClassification.git
cd SkinCancerClassification
```

### 2. Sanal Ortam Oluşturun

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Gereksinimleri Yükleyin

```bash
pip install tensorflow keras numpy matplotlib seaborn scikit-learn
```

### 4. Veri Setini Yerleştirin

Veri setinizi `dataset/` klasörü altına yukarıdaki yapıya uygun şekilde koyun.

### 5. Modeli Eğitin

```bash
python SkinCancerClassification.py
```

Çalıştırıldığında sırasıyla:
1. Veri seti yüklenir ve ön işleme yapılır
2. Model oluşturulur ve derlenir
3. 25 epoch boyunca eğitim yapılır
4. Accuracy ve Loss grafikleri gösterilir
5. Test seti üzerinde Classification Report ve Confusion Matrix çıktısı alınır

### 6. Yeni Görüntü Tahmini

```python
import tensorflow as tf
import numpy as np

# Modeli yükle
model = tf.keras.models.load_model('model.keras')

# Görüntüyü işle ve tahmin yap
img = tf.keras.utils.load_img('goruntu.jpg', target_size=(224, 224))
img_array = tf.keras.utils.img_to_array(img)
img_array = tf.expand_dims(img_array, 0)

prediction = model.predict(img_array)
result = "Malignant 🔴" if prediction[0][0] > 0.5 else "Benign 🟢"
confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]

print(f"Tahmin  : {result}")
print(f"Güven   : {confidence * 100:.2f}%")
```

---

##  Gereksinimler

```
tensorflow >= 2.x
keras >= 3.x
numpy
matplotlib
seaborn
scikit-learn
```

Python: **3.8+**

---

##  Geliştirici

**Fevzi Kusatan**
- GitHub: [@FevziKusatan](https://github.com/FevziKusatan)

---

## 📄 Lisans

Bu proje MIT Lisansı ile lisanslanmıştır.

---

<div align="center">

⭐ Projeyi beğendiyseniz star vermeyi unutmayın!

</div>
