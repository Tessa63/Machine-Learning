#import Modules

import graphviz
import pandas as pd
import numpy as np
from PIL.Image import Image
from sklearn import tree
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.metrics import accuracy_score, confusion_matrix

#load dataset
df=pd.read_csv('https://raw.githubusercontent.com/Tessa63/Ml-dataset/refs/heads/main/IRIS.csv')
print(df.head)

x=df.drop('species', axis=1)
y=df['species']

#perform train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)


#construct decision tree classifier with criterion='entropy'
df_model=DecisionTreeClassifier(criterion="entropy",random_state=42, max_depth=3)

df_model.fit(x_train,y_train)


pred_values=df_model.predict(x_test)
print(pred_values)

#Accuracy and Confusion matrix
print("Accuracy:",accuracy_score(y_test,pred_values))
cm=confusion_matrix(y_test,pred_values)
plt.figure(figsize=(8,5))
sns.heatmap(cm,annot=True)
plt.show()
#plot the figure
plt.figure(figsize=(15,15))
tree.plot_tree(df_model,filled=True,fontsize=10)
plt.show()

