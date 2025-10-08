import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1/(1+np.exp(-x))

class Logistic_Regrassion:
    def __init__(self,learning_rate,epochs):
        self.learning_rate=learning_rate
        self.epochs=epochs
        self.weights=None
        self.bias=None
        

    def train(self,X,y):
        n_samples,n_features=X.shape
        self.weights=np.zeros(n_features)
        self.bias=0
        
        for _ in range(self.epochs):
            linear_model=np.dot(X,self.weights) + self.bias
            y_predicted=sigmoid(linear_model)
            
            dw=(1/n_samples)*np.dot(X.T,(y_predicted-y))
            db=(1/n_samples)*np.sum(y_predicted-y)
            self.weights -=self.learning_rate*dw
            self.bias -=self.learning_rate*db
        
    def predict(self,X):
        linear_model=np.dot(X,self.weights)+self.bias
        y_predicted=sigmoid(linear_model)
        output_class=[1 if i>0.5 else 0 for i in y_predicted]
        return output_class

X=np.array([
    [20,3],
    [22,4],
    [25,5],
    [40,15],
    [45,18],
    [50,20]
])
y=np.array([0,0,0,1,1,1])
plt.scatter(X[:,0][y==0],X[:,1][y==0],color='blue',label='Cats')
plt.scatter(X[:,0][y==1],X[:,1][y==1],color='red',label='Dogs')
# plt.show()
model=Logistic_Regrassion(learning_rate=0.01,epochs=1000)
model.train(X,y)

bias=model.bias
weights=model.weights
x_values=np.linspace(13,55,100)
y_values=-(bias + weights[0]*x_values)/weights[1]
plt.plot(x_values,y_values, color='green',label='boundray')

plt.xlabel('Height')
plt.ylabel('Weight')
plt.legend()
plt.grid(True)
plt.show()
exmple_input=np.array([
    [37,20],
    [30,5]
])

example_predict=model.predict(exmple_input)

print(example_predict)