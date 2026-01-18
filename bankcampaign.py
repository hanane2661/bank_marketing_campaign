# Importing packages needed
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Fixing a future change
pd.set_option('future.no_silent_downcasting', True)

columns = [
    'age',
    'job',
    'balance',
    'housing',
    'poutcome',
    'campaign'     
]
df = pd.read_csv('./dataset/bank.csv')
clean_df = df.drop(columns='duration')

# print(clean_df.head())


#Encoding (convert categorical to numeric)
clean_df = pd.get_dummies(clean_df, columns=['job', 'marital', 'education', 'contact' , 'month', 'poutcome'], dtype=int)
clean_df = clean_df.replace({'yes': 1, 'no': 0})

# Preparing Data (Transforming columns into numbers between 0.1 and 0.5)
mms = MinMaxScaler()
clean_df[['age', 'balance', 'day', 'campaign', 'pdays', 'previous']] = mms.fit_transform(clean_df[['age', 'balance', 'day', 'campaign', 'pdays', 'previous']])

X = clean_df.drop(columns='deposit')
y = clean_df['deposit']

# Spliting Data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# KNN Algorithm
