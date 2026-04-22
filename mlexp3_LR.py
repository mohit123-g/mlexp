import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score


np.random.seed(42)
x=2*np.random.rand(100,1)
y=4+3*x+np.random.rand(100,1)


x_train,x_test,y_train,y_test=train=train_test_split(x,y,test_size=0.25,random_state=100)


model=LinearRegression()
model.fit(x_train,y_train)


y_pred=model.predict(x_test)
mse=mean_squared_error(y_test,y_pred)
print("mse:",mse)

plt.scatter(x_test,y_test,color="black")
plt.plot(x_test,y_pred,color="red",linewidth=3)
plt.title("Linear reg")
plt.xlabel("x")
plt.ylabel("y")


#using dataset
data=pd.read_csv("experience_salaryLR.csv")
data[["Salary"]]


data=data.dropna()
x=data["YearsExperience"].astype(float).values.reshape(-1,1)
y=data["Salary"].astype(float).values.reshape(-1,1)

x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.25,random_state=100)


model=LinearRegression()
model.fit(x_train,y_train)


y_pred=model.predict(x_test)
pred_all=model.predict(x)
plt.scatter(x,y,label="Actual",color="black")
plt.plot(x,pred_all,label="Predicted",color="red",linewidth=3)
plt.title("Experience vs Salary")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")


print("Slope:",model.coef_)
print("intercept:",model.intercept_)
print("mean square error:",mean_squared_error(y_test,y_pred))
print("r^2 Score:",r2_score(y_test,y_pred))
