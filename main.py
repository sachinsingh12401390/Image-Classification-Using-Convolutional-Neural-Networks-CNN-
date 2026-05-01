import tensorflow as tf
from tensorflow.keras import layers

dataset = tf.keras.utils.image_dataset_from_directory(
    r"C:\Users\Sachin\Desktop\Enginow_Project1_Dogs_ cats\Dataset",
    image_size=(150, 150),
    batch_size=32
)

train_size = int(0.8 * len(dataset))
train_data = dataset.take(train_size)
test_data = dataset.skip(train_size)

normalization_layer = layers.Rescaling(1./255)

train_data = train_data.map(lambda x, y: (normalization_layer(x), y))
test_data = test_data.map(lambda x, y: (normalization_layer(x), y))

print("Data preprocessing done")

from tensorflow.keras import models

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(2, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Model built successfully")

history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=10
)

print("Model training completed")

import matplotlib.pyplot as plt

loss, accuracy = model.evaluate(test_data)
print("Test Accuracy:", accuracy)

acc = history.history.get('accuracy', [])
val_acc = history.history.get('val_accuracy', [])
loss_values = history.history.get('loss', [])
val_loss = history.history.get('val_loss', [])

plt.plot(acc, label='train')
plt.plot(val_acc, label='val')
plt.legend()
plt.title("Accuracy")
plt.show()

plt.plot(loss_values, label='train')
plt.plot(val_loss, label='val')
plt.legend()
plt.title("Loss")
plt.show()

model.save("dog_vs_cat_cnn.h5")
print("Model saved successfully")