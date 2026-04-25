# FNN using discreate perceptron algorithm

import numpy as np

def step(z):
    return 1 if z >= 0 else 0

X = np.array([[0,0], [0,1], [1,0], [1,1]])
T = np.array([0, 0, 0, 1])

w = np.zeros(2)
b = 0
eta = 0.1

for epoch in range(10):
    for i in range(len(X)):
        x = X[i]
        t = T[i]
        
        z = np.dot(w, x) + b
        y = step(z)
        
        e = (t - y)
        
        w = w + eta * e * x
        b = b + eta * e
        

print("Final Weights:", w)
print("Final Bias:", b)