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
import multiprocessing
from multiprocessing import Pool
import time

import warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
def load_data():
    df=pd.read_csv('Co_final.csv',nrows=500000)
    df.dropna(thresh=20)
    df1=pd.read_csv('Pt_final.csv',nrows=500000)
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
    return X_train, X_test, y_train, y_test

def train_xgboost(x_train, y_train, x_test, y_test):
    model=XGBClassifier(eval_metric='mlogloss')
    model.fit(x_train,y_train)
    X_test_prediction = model.predict(x_test)
    score = accuracy_score(y_test, X_test_prediction)
    return score

# def train_svm(x_train, y_train, x_test, y_test):
#     classifi2 = SVC()
#     classifi2.fit(x_train,y_train)
#     X_test_prediction = classifi2.predict(x_test)
#     score = accuracy_score(y_test, X_test_prediction)
#     return score
#
def train_random_forest(x_train, y_train, x_test, y_test):
    random_forest = RandomForestClassifier(n_estimators=30, max_depth=10, random_state=1)
    random_forest.fit(x_train, y_train)
    X_test_prediction = random_forest.predict(x_test)
    score = accuracy_score(y_test, X_test_prediction)
    return score

def train_neural_network(x_train, y_train, x_test, y_test):
    model = Sequential()
    model.add(Dense(32, input_dim=x_train.shape[1], activation='relu'))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer=Adam(lr=0.001), metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=5, batch_size=32)
    _, score = model.evaluate(x_test, y_test, verbose=0)
    return score

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_data()
    num_processes = 8
    num_cpus = multiprocessing.cpu_count()
    print("Number of CPUs available: ", num_cpus)
    with Pool(num_processes) as pool:
        start = time.time()
        xgb_score = pool.apply(train_xgboost, args=(X_train, y_train, X_test, y_test,))
        print("XGBoost model trained successfully")
        # # svm_score = pool.apply(train_svm, args=(X_train, y_train, X_test, y_test,))
        rf_score = pool.apply(train_random_forest, args=(X_train, y_train, X_test, y_test,))
        print("Random Forest model trained successfully")
        nn_score = pool.apply(train_neural_network, args=(X_train, y_train, X_test, y_test,))
        print("Neural Network model trained successfully")
        end = time.time()

        print("Time taken to train models: {:.2f} seconds".format(end-start))

    print("XGBoost accuracy: {:.2f}".format(xgb_score))
    # print("SVM accuracy: {:.2f}".format(svm_score))
    print("Random Forest accuracy: {:.2f}".format(rf_score))
    print("Neural Network accuracy: {:.2f}".format(nn_score))
