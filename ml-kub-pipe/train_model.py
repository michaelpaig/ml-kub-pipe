from transformers import pipeline
import torch
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
import joblib

def get_data():
    df = pd.read_csv('iris.data')
    return df

def train_model(df: pd.DataFrame):
    model = LogisticRegression()
    model.fit(df.iloc[:, :-1], df.iloc[:, -1])
    return model

def main():
    df = get_data()
    model = train_model(df)
    filename = 'trained_model.joblib'
    joblib.dump(model, filename)

if __name__ == '__main__':
    main()
