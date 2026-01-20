# Importing packages needed
import numpy as np
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.metrics import roc_curve, roc_auc_score
import time

# Fixing a future change
pd.set_option('future.no_silent_downcasting', True)

# Initialazing the Dataframe
df = pd.read_csv('./dataset/bank.csv')
clean_df = df.drop(columns='duration')
valeur_vide = ["unknown", "Unknown", "na", "NA", "nan", ""]
df.replace(valeur_vide, np.nan, inplace=True)
print(df.isnull().sum())

# print(clean_df.head())


# Encoding (convert categorical to numeric)
clean_df = pd.get_dummies(clean_df, columns=[
                          'job', 'marital', 'education', 'contact', 'month', 'poutcome'], dtype=int)
clean_df = clean_df.replace({'yes': 1, 'no': 0})

# Preparing Data (Transforming columns into numbers between 0.1 and 0.5)
scaler = MinMaxScaler()
clean_df[['age', 'balance', 'day', 'campaign', 'pdays', 'previous']] = scaler.fit_transform(
    clean_df[['age', 'balance', 'day', 'campaign', 'pdays', 'previous']])

X = clean_df.drop(columns='deposit')
y = clean_df['deposit'].astype(int)

# Spliting Data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# KNN manually


def manual_knn_predict(X_train, y_train, X_test, k=19):
    predictions = []
    # Convert to numpy arrays for speed
    train_data = X_train.values.astype(float)
    train_labels = y_train.values
    test_data = X_test.values.astype(float)

    for row in test_data:
        # 1. Calculate Euclidean Distance between this row and ALL training points
        distances = np.sqrt(np.sum((train_data - row)**2, axis=1))

        # 2. Sort distances and get the index of the top k
        k_indices = np.argsort(distances)[:k]

        # 3. Get the labels (Yes/No) of those k neighbors
        k_nearest_labels = train_labels[k_indices]

        # 4. Vote (Find the most common label)
        most_common = Counter(k_nearest_labels).most_common(1)
        predictions.append(most_common[0][0])

    return predictions


# KNN Algorithm using sklearn
start_time = time.time()
knn = KNeighborsClassifier(n_neighbors=19)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
end_time = time.time()

print(f"KNN Logic Time: {end_time - start_time:.4f} seconds")
print(f"KNN Logic Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# Run manual KNN
start_time = time.time()
y_pred_manual = manual_knn_predict(X_train, y_train, X_test, k=19)
end_time = time.time()

print(f"Manual Logic Time: {end_time - start_time:.4f} seconds")
print(f"Manual Logic Accuracy: {accuracy_score(y_test, y_pred_manual):.4f}")

# Classification report and Confusion matrix
cm = confusion_matrix(y_test, y_pred)  # confusion matrix
cr = classification_report(y_test, y_pred)  # classification report
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
print(cr)
plt.show()
