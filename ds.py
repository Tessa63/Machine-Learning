import pandas as pd
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,confusion_matrix

#load dataset
df = pd.read_csv('C:/Users/mutho/OneDrive/Desktop/Tessa/Breast_Cancer.csv')
print(df.head())
#Display the number of rows & columns in dataframe
print(df.describe())
print(df.isnull().sum())
df.drop(['Unnamed: 32', 'id'], axis=1, inplace=True)
x=df.drop("diagnosis",axis=1)
y=df["diagnosis"]
#Perform Train Test Split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
#Construct decission tree classifier with criterion='entropy' with min_samples_split to 50.
#Default value is 2
dt_model=DecisionTreeClassifier(criterion="entropy",min_samples_split=2)
dt_model.fit(x_train,y_train)
pred_values=dt_model.predict(x_test)
print(pred_values)
#Display Accuracy on test data
cm=confusion_matrix(y_test,pred_values)
plt.figure(figsize=(15,15))
tree.plot_tree(dt_model,filled=True,fontsize=10)
plt.show()