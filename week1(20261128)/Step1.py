import numpy as np

Y1=np.array([[2],[3],[4]],dtype=np.float64)
X1=np.array([[1,2],[3,4],[5,6]],dtype=np.float64)
W1=np.array([[0.5],[-0.5]],dtype=np.float64)
b1=np.array([[1.0]],dtype=np.float64)

np.random.seed(1)
Y2=np.random.uniform(1,10,(2,1))
X2=np.random.uniform(1,10,(2,3))
W2=np.random.uniform(-1,1,(3,1))
b2=np.random.uniform(1,10,(1,1))

Y3=np.array([[1.0]],dtype=np.float64)
X3=np.array([[2, 3]],dtype=np.float64)
W3=np.array([[0.1], [0.2]],dtype=np.float64)
b3=np.array([[0.5]],dtype=np.float64)

Y4_bad = np.array([2, 3, 4], dtype=np.float64)

X5 = np.random.randn(8, 5).astype(np.float64)
W5 = np.random.randn(5, 1).astype(np.float64)
b5 = np.random.randn(1, 1).astype(np.float64)
Y5 = np.random.randn(8, 1).astype(np.float64)

print(Y2)
print(X2)
print(W2)
print(b2)

def forward(X,W,b):
    Y_guess=X@W+b
    return Y_guess

def mse(Y_guess,Y):
    assert(Y_guess.shape == Y.shape)
    return np.sum((Y-Y_guess)**2)/Y.shape[0]

print(forward(X1,W1,b1))
print(mse(forward(X1,W1,b1),Y1))
print(forward(X2,W2,b2))
print(mse(forward(X2,W2,b2),Y2))
print(forward(X3,W3,b3))
print(mse(forward(X3,W3,b3),Y3))
try:
    mse(forward(X1,W1,b1), Y4_bad)
except AssertionError:
    print("AssertionError 拦截")
print(forward(X5,W5,b5))
print(mse(forward(X5,W5,b5),Y5))