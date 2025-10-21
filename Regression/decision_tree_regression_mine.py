# Desision Tree Regression

#data preprocessing

#importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#importing the dataset
dataset=pd.read_csv("Position_Salaries.csv")
X=dataset.iloc[:,1:2].values
Y=dataset.iloc[:,2].values

# Fitting Decision Tree Model to the dataset
from sklearn.tree import DecisionTreeRegressor
regressor= DecisionTreeRegressor(random_state= 0)
regressor.fit(X,Y)

# Predicting a new result
y_pred = regressor.predict(np.array([[6.5]]))

# Visualizing the Decision Tree Regression Results
X_grid = np.arange(min(X),max(X),0.01)
X_grid = X_grid.reshape((len(X_grid),1))
plt.scatter(X,Y,color='black')
plt.plot(X_grid,regressor.predict(X_grid),color='blue')
plt.title('Truth or Bluff (Decision TreeW)')
plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.show()