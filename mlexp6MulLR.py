import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

df=pd.read_csv('Real-estateMLR.csv')
df.drop(['No'],inplace=True,axis=1)
df.head()
df.columns


# 2. Correlation Heatmap (Impressive for Multiple Regression exams)
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='RdYlGn')
plt.title("Correlation between Features")
plt.show()

X=df.drop(['Y house price of unit area'],axis=1)
Y=df['Y house price of unit area']
X

x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.30,random_state=100)
model=LinearRegression()
model.fit(x_train,y_train)


y_predict=model.predict(x_test)
print("mse:",mean_squared_error(y_test,y_predict))
print("mae:",mean_absolute_error(y_test,y_predict))
print("r2 score:",r2_score(y_test,y_predict))


new_house_data = [[2013.0, 2, 100, 6, 24.98, 121.54]]
new_house_df = pd.DataFrame(new_house_data, columns=X.columns)
pred = model.predict(new_house_df)
print(f"Predicted House Price: {pred[0]:.2f}")



plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_predict, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted (Multiple Regression)")
plt.show()