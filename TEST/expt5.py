import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import datasets, layers, models

time = np.linspace(0, 100, 1000)
data = np.sin(time)

X = []
y = []
sequence_length = 50

for i in range(len(data) - sequence_length):
    X.append(data[i : i + sequence_length])
    y.append(data[i + sequence_length])

X = np.array(X).reshape(-1, sequence_length, 1)
y = np.array(y)

split = int(0.8 * len(X)) 
x_train, x_test = X[: split], X[split:]
y_train, y_test = y[: split], y[split:]

model = models.Sequential([
    layers.LSTM(50, input_shape=(sequence_length, 1)),
    layers.Dense(1)
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])

model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

preds = model.predict(x_test)

plt.plot(y_test[: 100], label="Actual")
plt.plot(preds[: 100], label="Predicted")
plt.legend()
plt.show()