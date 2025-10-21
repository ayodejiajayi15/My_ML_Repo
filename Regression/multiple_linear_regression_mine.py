# Multiple Linear Regression

#importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#importing the dataset
dataset=pd.read_csv("50_Startups.csv")
X=dataset.iloc[:, :-1].values
Y=dataset.iloc[:,4].values

#Enconding Categorical Variables
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.compose import ColumnTransformer
labelencoder_X = LabelEncoder()
X[:,3]=labelencoder_X.fit_transform(X[:,3])

#Dummy Encoding (So the equation doesn't think the categorical data are in a particular order)
column_transformer = ColumnTransformer(transformers=[('cat', OneHotEncoder(), [3])],remainder='passthrough')
X=column_transformer.fit_transform(X)

# Avoiding the Dummy Variable Trap (Removing One of The double variables, so the dataset doesn't Contain redundant variables)
X =X[:,1:]

# Splitting the dataset into the training set and test set
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size = 0.2,random_state=0)

# Fitting Multiple Linear Regression to the training set
from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(X_train, Y_train)

# Predicting the Test set Results
y_pred = regressor.predict(X_test)

# Building the optimal model using backward elimination
import statsmodels.api as sm
X = np.append(arr=np.ones((50,1)).astype(int),values=X,axis=1)
# Backward Elimination Step 1
X_opt = X[:, [0,1,2,3,4,5]]
X_opt = X_opt.astype(np.float64)
Y = Y.astype(np.float64)
regressor_OLS = sm.OLS(endog=Y,exog=X_opt).fit()
regressor_OLS.summary()
# Step 2
X_opt = X[:, [0,1,3,4,5]]
X_opt = X_opt.astype(np.float64)
Y = Y.astype(np.float64)
regressor_OLS = sm.OLS(endog=Y,exog=X_opt).fit()
regressor_OLS.summary()
# Step 3
X_opt = X[:, [0,3,4,5]]
X_opt = X_opt.astype(np.float64)
Y = Y.astype(np.float64)
regressor_OLS = sm.OLS(endog=Y,exog=X_opt).fit()
regressor_OLS.summary()
# Step 4
X_opt = X[:, [0,3,5]]
X_opt = X_opt.astype(np.float64)
Y = Y.astype(np.float64)
regressor_OLS = sm.OLS(endog=Y,exog=X_opt).fit()
regressor_OLS.summary()
# Step 4
X_opt = X[:, [0,3]]
X_opt = X_opt.astype(np.float64)
Y = Y.astype(np.float64)
regressor_OLS = sm.OLS(endog=Y,exog=X_opt).fit()
regressor_OLS.summary()