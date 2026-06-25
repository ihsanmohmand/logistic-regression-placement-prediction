import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

data=pd.read_csv('modified_placement_data.csv')
print(data.head())

data.info()
data['cgpa'] = data['cgpa'].str.replace(',', '.').astype(float)
data['cgpa'] = data['cgpa'].fillna(data['cgpa'].mean(), inplace=True)

fig, ax = plt.subplots(figsize=(10, 6))
data['placement'] = data['placement'].map({'No': 0, 'Yes': 1})
ax.scatter(data['cgpa'], data['iq'], c=data['placement'])
ax.set_xlabel('CGPA')
ax.set_ylabel('IQ')
ax.set_title('CGPA vs IQ colored by Placement Status')
# plt.show()

print(data.info())

X=data[['cgpa', 'iq']]
Y=data.iloc[:, -1]

print(X.head())
print(Y.head())

from sklearn.model_selection import train_test_split

X_train , X_test, Y_train ,Y_test = train_test_split(X,Y , test_size=0.2, random_state=42)
print(X_train.head())
print(X_train.shape)
print(Y_train.shape)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train= scaler.fit_transform(X_train)
print(X_train[:5]) 

X_test= scaler.transform(X_test)
print(X_test[:5])

from sklearn.linear_model import LogisticRegression
clf = LogisticRegression()
clf.fit(X_train,Y_train)

print(clf.predict(X_test))
print(Y_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(Y_test, clf.predict(X_test))
print(f"Accuracy: {accuracy}")

import pickle
pickle.dump(clf, open('model.pkl', 'wb'))