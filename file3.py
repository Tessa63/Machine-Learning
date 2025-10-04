#implemet multiple linear regression using company data set, mse, rmse, mea, r2s

import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

dfc=pd.read_csv("C:/Users/mutho/OneDrive/Desktop/Tessa/Company_data.csv")
print(dfc.head())

print("Missing Values")
print(dfc.isnull().sum())


x=dfc.drop('Sales',axis=1)
y=dfc['Sales']
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.7,random_state=42)

model=LinearRegression()
model.fit(x_train,y_train)

print("Intercept(c):",model.intercept_)


print("Coefficients(m):")
features=x.columns
Coefficients=model.coef_
coef_dfc=pd.DataFrame({
    'Features':features,
    'Coefficients':Coefficients
})
print(coef_dfc)

s_pred=model.predict(x_test)

mse=mean_squared_error(y_test,s_pred)
r2=r2_score(y_test,s_pred)
mea=mean_absolute_error(y_test,s_pred)
rmse=root_mean_squared_error(y_test,s_pred)

print("mean_square_error:",mse)
print("R-squared:",r2)
print("Mean_Absolute_Error:",mea)
print("RMSE:",rmse)