# Import modules
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, root_mean_squared_error

# Load the dataset
dfh=pd.read_csv("C:/Users/mutho/OneDrive/Desktop/DataSet/Housing_Price.csv")

# Print first five rows using head() function
print(dfh.head())

# Check if there are any null values. If any column has null values, treat them accordingly
print("Null Values")
print(dfh.isnull().sum())

# Replace all non-numeric values with numeric values.
dfh.replace(to_replace="yes",value=1,inplace=True)
dfh.replace(to_replace="no",value=0,inplace=True)
dfh.replace(to_replace="unfurnished",value=0,inplace=True)
dfh.replace(to_replace="semi-furnished",value=1,inplace=True)
dfh.replace(to_replace="furnished",value=2,inplace=True)
print(dfh.head())

# Split the DataFrame into the training and test sets.
from sklearn.model_selection import train_test_split
x=dfh.drop('price',axis=1)
y=dfh['price']
x_train,x_test,Y_train,Y_test=train_test_split(x,y,train_size=0.7,random_state=42)

# Create two-dimensional NumPy arrays for the target variable
#Y_train_2d=np.array(Y_train).reshape(-1,1)
#Y_test_2d=np.array(Y_test).reshape(-1,1)
#print(Y_train.shape)

# Build linear regression model
model=LinearRegression()
model.fit(x_train,Y_train)

print("Intercept:",model.intercept_)
#print("Coefficient:",model.coef_[0])

# Print the names of the features along with the values of their corresponding coefficients.
#for item in list (zip(x.columns.values, model.coef_)):
 #   print(f"{item[0]}".ljust(15, " " ),f"{item[1][0]:.6f}")
print("Coefficient")
features=x.columns
coefficients=model.coef_
coef_df=pd.DataFrame({
    'Features':features,
    'Coefficients':coefficients
})
print(coef_df)
# Print the value of the intercept
p_pred=model.predict(x_test)
print(p_pred)



mse=mean_squared_error(Y_test,p_pred)
r2=r2_score(Y_test,p_pred)
mea=mean_absolute_error(Y_test,p_pred)

print("mean_square_error:",mse)
print("R-squared:",r2)
print("Mean_Absolute_Error:",mea)
