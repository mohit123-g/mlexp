import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.svm import SVC
from sklearn import datasets
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix


iris=datasets.load_iris()
x=iris.data
y=iris.target

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.30,
                                               random_state=42)

svm_classifier=SVC(kernel='linear',C=1.0)
svm_classifier.fit(x_train,y_train)


y_predi=svm_classifier.predict(x_test)
print("classification_report:\n",classification_report(y_test,y_predi))


#using data set
colnames=['sepal_length_in_cm',"sepal_width_in_cm",
        'petal_length_in_cm','petal_width_in_cm','class']
dataset=pd.read_csv('iris.data',header=None,names=colnames)
le=LabelEncoder()
dataset['class']=le.fit_transform(dataset['class'])



x=dataset.iloc[:, :-1].values
y=dataset.iloc[:, -1].values

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,
                                                random_state=0)
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)



svm_classifier2=SVC(kernel='rbf',random_state=0,gamma='scale')
svm_classifier2.fit(x_train,y_train)


y_predict=svm_classifier2.predict(x_test)
cm=confusion_matrix(y_test,y_predict)

plt.figure(figsize=(8,6))
sns.heatmap(cm,annot=True, fmt='d',cmap='Greens',xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.title("SVM conclusion matrix")
plt.xlabel("predicted label")
plt.ylabel("True Label")



print("classification_report:\n",classification_report(y_test,y_predict,target_names=le.classes_))
accuracies=cross_val_score(estimator=svm_classifier2,X=x_train,y=y_train,cv=10)
print("accuracies:",accuracies.mean()*100)
print("SD:",accuracies.std()*100)