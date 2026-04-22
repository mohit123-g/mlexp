import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split


class Perceptron:
    def __init__(self,lr=0.01,iters=100):
        self.lr=lr
        self.iters=iters
        self.weight=None
        self.bias=None
        
    def activation(self,x):
        return np.where(x>=0,1,0)
    
    def train(self,X,y):
        n_samples,n_feature=X.shape
        self.weights=np.zeros(n_feature)
        self.bias=0
        
        for _ in range(self.iters):
            for idx, x_i in enumerate(X):
                linear_output=np.dot(x_i,self.weights)+self.bias
                y_pred=self.activation(linear_output)
                
                update=self.lr*(y[idx]-y_pred)
                self.weights+=update*x_i
                self.bias+=update
    
    def predict(self,X):
        output=np.dot(X,self.weights)+self.bias
        return self.activation(output)
    
    
X, y = make_blobs(n_samples=500, centers=2, random_state=123)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                    random_state=123)
# Initial Visualization
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=y,cmap='winter')
plt.title("Dataset")
plt.xlabel("First feature")
plt.ylabel("Second feature")
plt.show()


# Execute
p = Perceptron(lr=0.1, iters=50)
p.train(X_train, y_train)
predictions = p.predict(X_test)


# Boundary Plot
x0_1 = np.min(X[:, 0])
x0_2 = np.max(X[:, 0])
# Equation: w0*x0 + w1*x1 + b = 0  => x1 = -(w0*x0 + b) / w1
x1_1 = -(p.weights[0] * x0_1 + p.bias) / p.weights[1]
x1_2 = -(p.weights[0] * x0_2 + p.bias) / p.weights[1]

plt.scatter(X[:, 0], X[:, 1], c=y, cmap='winter')
plt.plot([x0_1, x0_2], [x1_1, x1_2], 'r', label="Decision Boundary")
plt.legend()
plt.show()