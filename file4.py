import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error,root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df_co=pd.read_csv("C:/Users/mutho/OneDrive/Desktop/Tessa/Company_data.csv")
print(df_co.head())

print("Missing values")
print(df_co.isnull().sum())

x=df_co.drop('Sales', axis=1)
y=df_co['Sales']

x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.7,random_state=42)

model=StandardScaler()
scaled_features=model.fit_transform(x)
x_scaled=pd.DataFrame(scaled_features)
x_scaled.columns=x.columns
print(x_scaled)

model1=KNeighborsRegressor(n_neighbors=3)
model1.fit(x_train,y_train)

s_pred=model1.predict(x_test)

mse=mean_squared_error(y_test,s_pred)
r2=r2_score(y_test,s_pred)
mea=mean_absolute_error(y_test,s_pred)
rmse=root_mean_squared_error(y_test,s_pred)

print("mean_square_error:",mse)
print("R-squared:",r2)
print("Mean_Absolute_Error:",mea)
print("RMSE:",rmse)
