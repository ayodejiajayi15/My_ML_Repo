# Artificial Neural Network

# Importing the libraries
import numpy as np
import pandas as pd

'''
# Importing the dataset
dataset = pd.read_csv('Churn_Modelling.csv')
X = dataset.iloc[:, 3:-1].values
y = dataset.iloc[:, -1].values

# Encoding categorical data
# Label Encoding the "Gender" column
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
X[:, 2] = le.fit_transform(X[:, 2])

# One Hot Encoding the "Geography" column
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
ct = ColumnTransformer(transformers=[('encode', OneHotEncoder(), [1])], remainder='passthrough')
X = ct.fit_transform(X)
X=X[:,1:]
'''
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

X=X[:,1:]
# Spliting the dataset into the training set and test set
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,y,test_size = 0.2,random_state=0)

#Feature Scaling
from sklearn.preprocessing import StandardScaler
sc_X = StandardScaler()
X_train=sc_X.fit_transform(X_train)
X_test=sc_X.transform(X_test)

# Making the ANN

# Importing the keras libraries and packages
from keras.models import Sequential
from keras.layers import Dense

# Initializing the ANN
classifier = Sequential()

# Adding the input layer and the first hidden layer
classifier.add(Dense(units=6, kernel_initializer='uniform', activation='relu', input_dim=11))

# Adding the second hidden layer
classifier.add(Dense(units=6, kernel_initializer='uniform', activation='relu'))

# Adding the output layer
classifier.add(Dense(units=1, kernel_initializer='uniform', activation='sigmoid'))

# compiling the ANN
classifier.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


# Training the ANN on the Training set
classifier.fit(X_train, Y_train, epochs=100, batch_size=5, validation_data=(X_test, Y_test))

# Predicting the Test set Results
y_pred=classifier.predict(X_test)

# Predicting the Test set results
y_pred = classifier(X_test)
y_pred = (y_pred > 0.5)


# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(Y_test, y_pred)
print(cm)
accuracy_score(Y_test, y_pred)