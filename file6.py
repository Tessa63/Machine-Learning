import pandas as pd
import seaborn as sns
from sklearn import tree
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix



df=pd.read_csv("C:/Users/mutho/OneDrive/Desktop/Tessa/Breast_Cancer.csv")
print(df)

x=df.drop('diagnosis', axis=1)
y=df['diagnosis']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3)

df_model=DecisionTreeClassifier(criterion="entropy", min_samples_split=15)

df_model.fit(x_train,y_train)

pred_values=df_model.predict(x_test)
print(pred_values)

print("Accuracy:",accuracy_score(y_test,pred_values))
cn=confusion_matrix(y_test,pred_values)
plt.figure(figsize=(8,5))
sns.heatmap(cn,annot=True)
plt.show()