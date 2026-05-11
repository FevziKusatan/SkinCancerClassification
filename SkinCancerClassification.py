import os
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from keras import layers, models, optimizers, callbacks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train_path = os.path.join(BASE_DIR, "dataset", "train")
test_path  = os.path.join(BASE_DIR, "dataset", "test")

IMAGE_SIZE = (224,224)
BATCH_SIZE = 32
EPOCHS = 25

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    validation_split=0.2, 
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary' 
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    validation_split=0.2, 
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
  layers.RandomFlip("horizontal_and_vertical"), 
  layers.RandomRotation(0.2),                   
  layers.RandomZoom(0.1),                       
  layers.RandomContrast(0.2)                    
])


AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Model architecture
model=models.Sequential() 
model.add(layers.Input(shape=(224, 224, 3)))
model.add(data_augmentation)
model.add(layers.Rescaling(1./255)) #Normalization

#BLOCK 1
model.add(layers.Conv2D(32, (3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.Conv2D(32, (3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Dropout(0.25))

# BLOCK 2
model.add(layers.Conv2D(64, (3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.Conv2D(64, (3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Dropout(0.25))

# BLOCK 3
model.add(layers.Conv2D(128, (3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.Conv2D(128, (3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Dropout(0.3))

# BLOCK 4
model.add(layers.Conv2D(256, (3,3), padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Dropout(0.3))

# CLASSIFIER
model.add(layers.GlobalAveragePooling2D())
model.add(layers.Dense(256))
model.add(layers.BatchNormalization())
model.add(layers.Activation('relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation='sigmoid'))
model.summary()

model.compile(
    loss="binary_crossentropy",
    optimizer=optimizers.RMSprop(learning_rate=1e-4),
    metrics=["accuracy", tf.keras.metrics.Recall(name='recall')]
)

# Model training
print("Eğitim başlatılıyor...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)
# Accuracy and Loss Graphs
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(12, 5))


plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, 'bo-', label='Eğitim Başarısı (Training Acc)')
plt.plot(epochs_range, val_acc, 'b-', label='Doğrulama Başarısı (Validation Acc)')
plt.title('Eğitim ve Doğrulama Başarısı')
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, 'ro-', label='Eğitim Kaybı (Training Loss)')
plt.plot(epochs_range, val_loss, 'r-', label='Doğrulama Kaybı (Validation Loss)')
plt.title('Eğitim ve Doğrulama Kaybı')
plt.legend()

plt.show()


y_true = []
y_pred_probs = []

for images, labels in test_ds:
    preds = model.predict(images, verbose=0) 
    y_true.extend(labels.numpy())           
    y_pred_probs.extend(preds)               

y_true = np.array(y_true)
y_pred_probs = np.array(y_pred_probs)

y_pred = (y_pred_probs > 0.5).astype(int)
class_names = test_ds.class_names

# CLASSIFICATION REPORT
print("\n" + "="*50)
print("SINIFLANDIRMA RAPORU (CLASSIFICATION REPORT)")
print("="*50)
print(classification_report(y_true, y_pred, target_names=class_names))

# CONFUSION MATRIX
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, 
            yticklabels=class_names,
            annot_kws={"size": 16}) 

plt.title('Confusion Matrix', fontsize=16)
plt.ylabel('True Label', fontsize=14)
plt.xlabel('Predicted Label', fontsize=14)
plt.show()

