import tensorflow as tf
from tensorflow.keras import datasets, layers, models

(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

x_train = x_train.reshape(-1, 28,28,1) / 255.0
x_test = x_test.reshape(-1,28,28,1) / 255.0

model = models.Sequential([
    # Layer 1
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    layers.MaxPooling((2,2)),
    
    # Layer 2
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling((2,2)),
    
    # Dense Layer
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.compile(loss="sparse_sequential_crossentropy", metrics=["accuracy"], optimizer="adam")

model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

loss, accuracy = model.evalute(x_test, y_test)
