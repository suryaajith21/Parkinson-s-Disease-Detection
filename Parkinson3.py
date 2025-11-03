import numpy as np
import pandas as pd
import os, sys
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from multiprocessing import Pool
import time
import tensorflow as tf

import warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
df=pd.read_csv('Co_final.csv',nrows=500000)
df.dropna(thresh=19)


df1=pd.read_csv('Pt_final.csv',nrows=500000)
df1.dropna(thresh=19)


df1 = df1.apply(pd.to_numeric, errors='coerce')
df1 = df1.dropna(how='all')

df_co_len = df.shape[0]
df_pt_len = df1.shape[0]

X = pd.concat([df, df1])


y1 = pd.Series([0]*df_co_len)


y2 = pd.Series([1]*df_pt_len, index = range(df_co_len-1,(df_co_len + df_pt_len)-1))



y = pd.concat([y1,y2])

X_train, X_test, y_train1, y_test1 = train_test_split(X, y)
y_train = pd.DataFrame(y_train1)
y_test = pd.DataFrame(y_test1)



scaler = MinMaxScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)


start = time.time()
# XGBoost
model=XGBClassifier(eval_metric='mlogloss')
model.fit(X_train,y_train)


X_test_prediction = model.predict(X_test)
score1 = accuracy_score(y_test, X_test_prediction)
print("XGBoost model trained successfully")


random_forest = RandomForestClassifier(n_estimators=30, max_depth=10, random_state=1)
random_forest.fit(X_train, y_train)
X_test_prediction = random_forest.predict(X_test)
score2 = accuracy_score(y_test, X_test_prediction)
print("Random Forest model trained successfully")

model = Sequential()
model.add(Dense(32, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='sigmoid'))
model.compile(loss='binary_crossentropy', optimizer=Adam(lr=0.001), metrics=['accuracy'])
X_test_prediction = model.predict(X_test)
model.fit(X_train, y_train, epochs=5, batch_size=32)
_,score3 = model.evaluate(X_test, y_test, verbose=0)
print("Neural Network model trained successfully")

end = time.time()


print("Time taken to train models: {:.2f} seconds".format(end-start))

print("XGBoost accuracy: {:.2f}".format(score1))
# print("SVM accuracy: {:.2f}".format(svm_score))
print("Random Forest accuracy: {:.2f}".format(score2))
print("Neural Network accuracy: {:.2f}".format(score3))
