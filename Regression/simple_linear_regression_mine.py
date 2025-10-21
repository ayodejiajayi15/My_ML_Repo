#data preprocessing

#importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#importing the dataset
dataset=pd.read_csv("Salary_Data.csv")

X=dataset.iloc[:,:-1].values
Y=dataset.iloc[:,1].values

# Spliting the dataset into the training set and test set
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size = 1/3,random_state=0)

# Fitting Simple Linear Regression Model to the Training set
from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(X_train, Y_train)

# Predicting the test set Results
y_pred = regressor.predict(X_test)
plt.scatter(X_train, Y_train, color='red')
plt.plot(X_train, regressor.predict(X_train), color='green')
plt.title('Salary Vs Experince(Training Set)')
plt.xlabel('Years of Experience')
plt.xlabel('Salary')
plt.show()

# Visualizing the test set Results
y_pred = regressor.predict(X_test)
plt.scatter(X_test, Y_test, color='red')
plt.plot(X_train, regressor.predict(X_train), color='blue')
plt.title('Salary Vs Experince(Training Set)')
plt.xlabel('Years of Experience')
plt.xlabel('Salary')
plt.show()