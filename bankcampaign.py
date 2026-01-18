# Importing packages needed
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report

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
scaler = MinMaxScaler()
clean_df[['age', 'balance', 'day', 'campaign', 'pdays', 'previous']] = scaler.fit_transform(clean_df[['age', 'balance', 'day', 'campaign', 'pdays', 'previous']])

X = clean_df.drop(columns='deposit')
y = clean_df['deposit'].astype(int)

# Spliting Data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# KNN Algorithm
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Prediction
y_pred = knn.predict(X_test)

# Classification report and Confusion matrix
cm = confusion_matrix(y_test, y_pred) # confusion matrix
cr = classification_report(y_test, y_pred) # classification report
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
print(cr)
plt.show()

