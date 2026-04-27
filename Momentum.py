# Vanilla + Momentum

w = 0
m = 0
beta = 0.9
lr = 0.1

for i in range(10):
    g = 2 * (w - 5)
    m = beta * m + lr * g
    w = w - m
    print(i + 1, w)
    
# SGD + Momentum

import random
w = 0 
m = 0
lr = 0.1
beta = 0.9
data = [5,5,5,5]

for i in range(10):
    x = random.choice(data)
    g = 2 * (w - x)
    m = beta * m + lr * g
    w = w - m
    print(i+1, w)
    
# Mini-Batch + Momentum

w = 0
m = 0
beta = 0.9
lr = 0.1
data = [5,5,5,5]
batch_size = 2

for i in range(10):
    x = data[: batch_size]
    g = sum([2 * (w - i) for i in x]) / batch_size
    m = beta * m + lr * g
    w = w - m
    print(i+1, w)