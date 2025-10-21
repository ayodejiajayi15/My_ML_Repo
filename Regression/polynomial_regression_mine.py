#Polynomial Regression
#data preprocessing

#importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#importing the dataset
dataset=pd.read_csv("Position_Salaries.csv")
X=dataset.iloc[:,1:2].values
Y=dataset.iloc[:,2].values

# No Need for dividing the dataset into the training set and test set because of the size of the dataset
# No need for feature scaling


# Fitting Linear Regression to the dataset
from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression()
lin_reg.fit(X,Y)

# Fitting Polynomial Regression to the dataset
from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree=4)
X_poly = poly_reg.fit_transform(X)

# Fitting the new Matrix X poly in the linear regression model
lin_reg_2 = LinearRegression()
lin_reg_2.fit(X_poly,Y)

#Visualizing the linear regression results
plt.scatter(X,Y,color='red')
plt.plot(X,lin_reg.predict(X),color='blue')
plt.title('Truth or Bluff (Linear Regression)')
plt.xlabel('Position Level')
plt.xlabel('Salary')
plt.show()

# Visualizing the polynomial Regression Results
X_grid = np.arange(min(X),max(X), 0.1)
X_grid = X_grid.reshape((len(X_grid),1))
plt.scatter(X,Y,color='black')
plt.plot(X,lin_reg_2.predict(poly_reg.fit_transform(X)),color='blue')
plt.title('Truth or Bluff (Linear Regression)')
plt.xlabel('Position Level')
plt.xlabel('Salary')
plt.show()

# Predicting a new result with linear regression
lin_reg.predict(np.array(6.5).reshape(-1, 1))

# Predictin a new result with the polynomial regression model
lin_reg_2.predict(poly_reg.fit_transform(np.array(6.5).reshape(-1, 1)))
