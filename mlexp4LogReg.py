import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

np.random.seed(42)
hour_studied=np.random.normal(5,2,100)
pass_exam=np.random.choice([0,1],size=100,p=[0.3,0.7])
pd.DataFrame({"hour":hour_studied,"pass":pass_exam})


x_train,x_test,y_train,y_test= train_test_split(hour_studied.reshape(-1,1),pass_exam.reshape(-1,1),
                                                test_size=0.25,random_state=42)


model=LogisticRegression()
model.fit(x_train,y_train)


y_predict=model.predict(x_test)
print("accuracy:",accuracy_score(y_test,y_predict)*100,"%")
print("confusion_matrix:\n",confusion_matrix(y_test,y_predict))
print("classification_report:\n",classification_report(y_test,y_predict))


#using dataset
dib=pd.read_csv("diabetesLogReg.csv")
dib.head(10)

x=dib.drop(["Outcome"],axis=1)
y=dib["Outcome"]
xtrain,xtest,ytrain,ytest=train_test_split(x,y,train_size=0.25,random_state=42)


model=LogisticRegression()
model.fit(xtrain,ytrain)

y_pred=model.predict(xtest)
print("accuracy:",accuracy_score(ytest,y_pred))
print("confusion_matrix:\n",confusion_matrix(ytest,y_pred))
print("classification_report",classification_report(ytest,y_pred,target_names=["withoutDib","withDib"]))