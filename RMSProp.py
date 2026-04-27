# Vanilla + RMS
import math
w = 0
lr = 0
G = 0
eps = 1e-8
beta = 0.9

for i in range(10):
    grad = 2 * (w- 5)
    G = beta * G + (1 - beta) * grad**2
    w = w - (lr / math.sqrt(G + eps)) * grad
    print(i+1, w)
    
# SGD + RMS

import random
w = 0
lr = 0.1
beta = 0.9
G = 0
eps = 1e-8
data = [5,5,5,5]

for i in range(10):
    x = random.choice(data)
    grad = 2 * (w - x)
    G = beta * G + (1 - beta) * grad
    w = w - (lr / math.sqrt(G + eps)) * grad
    print(i+1, w)

# Mini_Batch + RMS

w = 0
G = 0
beta = 0.9
lr = 0.1
data = [5,5,5,5]
batch_size = 2

for i in range(10):
    x = data[: batch_size]
    grad = sum([2 * (w - i) for i in x]) / batch_size
    G = beta * G + (1 - beta) * grad
    w = w - (lr / math.sqrt(G + eps)) * grad
    print(i+1, w)