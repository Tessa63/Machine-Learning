import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


dfn = pd.read_csv("C:/Users/mutho/OneDrive/Desktop/Tessa/Social_Network_Ads.csv")
print(dfn.head())


print("Missing Values")
print(dfn.isnull().sum())


x = dfn.drop(['User ID','Purchased'], axis=1)
y = dfn['Purchased']
print("X features")
print(x)
print("Y features")
print(y)
x = pd.get_dummies(x, columns=['Gender'], drop_first=True)

# Display info about the features
x.info()



X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print("shape of x",x.shape)
print("shape of y",y.shape)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)


y_pretrain = model.predict(X_train)
y_pretest = model.predict(X_test)


print("Accuracy on training set:", accuracy_score(y_train, y_pretrain))
print("Accuracy on test set:", accuracy_score(y_test, y_pretest))
print("Classification Report Of Test")
print(classification_report(y_test, y_pretest))

print("Classification Report Of Train")
print(classification_report(y_train, y_pretrain))
