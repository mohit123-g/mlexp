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



#3d scatter plot
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Define features and target based on your dataset
X = df[['X2 house age', 'X3 distance to the nearest MRT station']]
Y = df['Y house price of unit area']

# 2. Fit the model to determine the plane's orientation
model = LinearRegression().fit(X, Y)

# 3. Create a meshgrid to represent the "floor" of the plot
x_m, y_m = np.meshgrid(np.linspace(X.iloc[:,0].min(), X.iloc[:,0].max(), 20), 
                       np.linspace(X.iloc[:,1].min(), X.iloc[:,1].max(), 20))

# 4. Predict the Price (Z-axis) for every point on the meshgrid
z_m = model.predict(np.c_[x_m.ravel(), y_m.ravel()]).reshape(x_m.shape)

# 5. Plotting
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': '3d'})

# Plot actual data points
sc = ax.scatter(X.iloc[:,0], X.iloc[:,1], Y, c=Y, cmap='magma', alpha=0.7)

# Plot the regression surface (the plane)
ax.plot_surface(x_m, y_m, z_m, color='cyan', alpha=0.3)

# Labels and colorbar
ax.set(xlabel='House Age', ylabel='Distance to MRT', zlabel='Price', title='3D Scatter Plot with Regression Plane')
fig.colorbar(sc, label='Price Range')

plt.show()