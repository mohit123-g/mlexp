#pip install numpy pandas skit-learn tenserflow

import numpy as np

score=np.array([30,40,50,60,70,80,90])

print("Avg:",score.mean())
print("Highest:",score.max())

scaled_score=score+5
print("Scaled Score:",scaled_score)



import pandas as pd
data={
    "Name":["Alice","Bob","Charlie","David"],
    "Age":[25,30,35,40],
    "Salary":[50000,60000,70000,80000]
}

df=pd.DataFrame(data)
df["Age"]=df["Age"].fillna(df["Age"].mean())
print(df)
print("Average Age:",df["Salary"].mean())



from sklearn.linear_model import LinearRegression

x=[[500],[1000],[1500],[2000]]
y=[100000,200000,300000,400000]

model=LinearRegression()
model.fit(x,y)

predict=model.predict([[12000]])
print("preediction:",predict[0])
print(model.coef_)
print(model.intercept_)


import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Input

X=np.array([[1],[2],[3],[4],[5]])
y=np.array([30000,35000,40000,45000,50000,])

model=Sequential([
    Input(shape=(1,)),
    Dense(10,activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam',loss='mse')

model.fit(X,y,epochs=100,verbose=0)

prediction=model.predict(np.array([[6]]))
print("predict:",prediction[0][0])



import torch

x=torch.tensor([[1.0],[2.0],[3.0],[4.0],])
y=torch.tensor([[2.0],[4.0],[6.0],[8.0],])

model=torch.nn.Linear(1,1)
opt=torch.optim.SGD(model.parameters(),lr=0.01)
loss_fn=torch.nn.MSELoss()

for _ in range(1000):
    pred=model(x)
    loss=loss_fn(pred,y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    
print(model(torch.tensor([[5.0]])).item())