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

def train_model(X_train, y_train):
    model = Sequential()
    model.add(Dense(32, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer=Adam(lr=0.001), metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=5, batch_size=16)
    return model

if __name__ == '__main__':
    physical_devices = tf.config.list_physical_devices('GPU')
    tf.config.experimental.set_memory_growth(physical_devices[0],True)
    df=pd.read_csv('Co_final.csv',nrows=2000)
    df.dropna(thresh=20)

    df1=pd.read_csv('Pt_final.csv',nrows=2000)
    df1.dropna(thresh=20)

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

    # create a multiprocessing Pool
    with Pool(2) as pool:
        # train the model on multiple processes
        models = pool.starmap(train_model, [(X_train, y_train)] * 5)

    end = time.time()
    print(f"Time taken to train the model on multiple processes: {end - start} seconds")
