import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Importing the dataset
dataset = pd.read_csv('Churn_Modelling.csv')

# Encoding the gender column 
dataset['Gender'].replace({'Female':1,'Male':0},inplace=True)

#Encoding the geography column
one_hot=pd.get_dummies(dataset['Geography'])


# Removing irrelevant columns and Geography
dataset=dataset.drop('RowNumber', axis=1)
dataset=dataset.drop('Surname', axis=1)
dataset=dataset.drop('CustomerId', axis=1)
dataset=dataset.drop('Geography', axis=1)

# Replacing geography with the dummy variables
dataset=one_hot.join(dataset)

# Splitting the data set into the dependent variables
X = dataset.iloc[:,:-1].values
y = dataset.iloc[:,-1].values

# Spliting the dataset into the training set and test set
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,y,test_size = 0.2,random_state=0)

# Neural Network
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense
model=Sequential()
model.add(Dense(30,activation='relu'))
model.add(Dense(15,activation='relu'))
model.add(Dense(1,activation='sigmoid'))
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
model.fit(X_train, Y_train, epochs=100)


# Predicting the Test set Results
y_pred=model.predict(X_test)

# Predicting the Test set results
y_pred = model(X_test)
y_pred = (y_pred > 0.5)


# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(Y_test, y_pred)
print(cm)
accuracy_score(Y_test, y_pred)