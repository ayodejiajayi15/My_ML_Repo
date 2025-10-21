# SVR Support Vector Regression

#data preprocessing

#importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#importing the dataset
dataset=pd.read_csv("Position_Salaries.csv")
X=dataset.iloc[:,1:2].values
Y=dataset.iloc[:,2].values

# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc_X = StandardScaler()
sc_Y = StandardScaler()
X = sc_X.fit_transform(X)
Y = sc_Y.fit_transform(Y.reshape(-1, 1)).ravel()

# Fitting SVR to the dataset
from sklearn.svm import SVR
regressor= SVR(kernel='rbf')
regressor.fit(X,Y)


# Transform the input for prediction
X_test = np.array([[6.5]])
X_test_scaled = sc_X.transform(X_test)

# Predict and inverse transform the prediction
Y_pred_scaled = regressor.predict(X_test_scaled)
Y_pred = sc_Y.inverse_transform(Y_pred_scaled.reshape(-1, 1))

print(Y_pred)

# Visualizing the polynomial Regression Results
plt.scatter(X,Y,color='black')
plt.plot(X,regressor.predict(X),color='blue')
plt.title('Truth or Bluff (SVR)')
plt.xlabel('Position Level')
plt.xlabel('Salary')
plt.show()