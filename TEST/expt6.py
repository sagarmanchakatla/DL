import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

model = models.Sequential([
    # Encoder
    layers.Dense(128, activation="relu", input_shape=(784, )),
    layers.Dense(32, activation="relu"),
    
    # Decoder
    layers.Dense(128, activation="relu"),
    layers.Dense(784, activation="sigmoid")
])

model.compile(optimizer="adam", loss="mse", metrics=['mae'])

model.fit(x_train, x_train, epochs=5, validation_data=(x_test, x_test))

preds = model.predict(x_test)

plt.figure(figsize=(10, 4))

for i in range(5):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
    
    plt.subplot(2, 5, i + 6)
    plt.imshow(preds[i].reshape(28, 28), cmap="gray")
plt.show()