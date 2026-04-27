# Vanilla + NAG

w = 0
m = 0
lr = 0.1
beta = 0.9

for i in range(10):
    look_ahead = w - beta * m
    g = 2 * (look_ahead - 5)
    m = beta * m + lr * g
    w = w - m
    print(i+1, w)

# SGD + NAG

import random
w = 0
m = 0 
lr = 0.1
beta = 0.9
data = [5,5,5,5]

for i in range(10):
    x = random.choice(data)
    look_ahead = w - beta * m
    g = 2 * (look_ahead - x)
    m = beta * m + lr * g
    w = w - m
    print(i+1, w)

# Mini-Batch + NAG

w = 0
m = 0
beta = 0.9
lr = 0.1
data = [5,5,5,5]
batch_size = 2

for i in range(10):
    x = data[: batch_size]
    look_ahead  = w  - beta * m
    g = sum([2 * (look_ahead - i) for i in x]) / batch_size
    m = beta * m + lr * g
    w = w - m
    print(i + 1, w)