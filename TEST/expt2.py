import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(y):
    return y * (1 - y)

X = np.array([[0,0], [0,1], [1,0], [1,1]])
T = np.array([0, 0, 0, 1])

eta = 0.1 
w = np.random.rand(2)
b = np.random.rand()

for _ in range(10):
    for i in range(len(X)):
        x = X[i]
        t = T[i]
        
        z = np.dot(x, w) + b
        y = sigmoid(z)
        
        e = (t - y)
        
        w = w + eta * e * sigmoid_derivative(y) * x
        b = b + eta * e * sigmoid_derivative(y) 
        

print("Final Weights:", w)
print("Final Bias:", b)