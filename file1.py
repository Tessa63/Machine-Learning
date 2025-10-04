import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

dfi=pd.read_csv("C:/Users/mutho/OneDrive/Desktop/Tessa/insurance_dataset (1).csv")
print(dfi.head())

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, root_mean_squared_error

print("Missing values")
print(dfi.isnull().sum())
plt.figure(figsize=(6,5))
sns.regplot(x='age', y='charges', data=dfi, color='blue',line_kws={"color":"yellow"})

plt.title('Charges vs Age')
#plt.legend()
plt.grid(True)
plt.show()
x=dfi['age'].values.reshape(-1,1)
y=dfi['charges'].values.reshape(-1,1)
print("shape of x",x.shape)
print("shape of y",y.shape)

X_train,X_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=10)

model=LinearRegression()
model.fit(X_train,y_train)
def charge_prediction(spend_charges):
    return model.predict([[spend_charges]])



print("intercept (c): ",model.intercept_)
print("Coefficient (m):",model.coef_[0])
y_pred=model.predict(X_test)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
mea=mean_absolute_error(y_test,y_pred)
rmse=root_mean_squared_error(y_test,y_pred)
print("mean_square_error:",mse)
print("R-squared:",r2)
print("Mean_Absolute_Error:",mea)
print("RMSE:",rmse)
n=int(input("Age:"))
print(charge_prediction(n))
plt.show()

