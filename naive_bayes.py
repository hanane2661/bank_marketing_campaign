import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# LOAD DATA

df = pd.read_csv("dataset/bank.csv")

# Encode target variable
df['deposit'] = df['deposit'].map({'yes': 1, 'no': 0})

# Encode categorical features
cat_cols = df.select_dtypes(include=['object']).columns
cat_cols = cat_cols.drop('deposit', errors='ignore')
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Features and target
X = df_encoded.drop('deposit', axis=1).astype(float).values
y = df_encoded['deposit'].values

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#  MANUAL NAIVE BAYES


class NaiveBayes:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.mean = {}
        self.var = {}
        self.prior = {}

        for c in self.classes:
            X_c = X[y == c]
            self.mean[c] = np.mean(X_c, axis=0)
            self.var[c] = np.var(X_c, axis=0) + 1e-9  # avoid division by zero
            self.prior[c] = X_c.shape[0] / X.shape[0]

            # ensure arrays
            self.mean[c] = np.array(self.mean[c])
            self.var[c] = np.array(self.var[c])

    def gaussian_pdf(self, c, x):
        mean = self.mean[c]
        var = self.var[c]
        # make sure x is a numpy array
        x = np.array(x)
        numerator = np.exp(-((x - mean)**2) / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        return numerator / denominator

    def predict(self, X):
        preds = []
        for x in X:
            posteriors = []
            for c in self.classes:
                prior = np.log(self.prior[c])
                conditional = np.sum(np.log(self.gaussian_pdf(c, x)))
                posteriors.append(prior + conditional)
            preds.append(self.classes[np.argmax(posteriors)])
        return np.array(preds)


# Train manual NB
nb_manual = NaiveBayes()
nb_manual.fit(X_train, y_train)
y_pred_manual = nb_manual.predict(X_test)

# SKLEARN NAIVE BAYES

nb_sklearn = GaussianNB()
nb_sklearn.fit(X_train, y_train)
y_pred_sklearn = nb_sklearn.predict(X_test)

#  METRICS

print("==== Manual Naive Bayes ====")
print("Accuracy:", accuracy_score(y_test, y_pred_manual))
print(classification_report(y_test, y_pred_manual))

print("==== Sklearn Naive Bayes ====")
print("Accuracy:", accuracy_score(y_test, y_pred_sklearn))
print(classification_report(y_test, y_pred_sklearn))

#  GRAPHS

# Confusion matrix manual
cm_manual = confusion_matrix(y_test, y_pred_manual)
disp_manual = ConfusionMatrixDisplay(confusion_matrix=cm_manual)
disp_manual.plot()
plt.title("Manual Naive Bayes Confusion Matrix")
plt.show()

# Confusion matrix sklearn
cm_sklearn = confusion_matrix(y_test, y_pred_sklearn)
disp_sklearn = ConfusionMatrixDisplay(confusion_matrix=cm_sklearn)
disp_sklearn.plot()
plt.title("Sklearn Naive Bayes Confusion Matrix")
plt.show()

# Accuracy comparison bar chart
acc_manual = accuracy_score(y_test, y_pred_manual)
acc_sklearn = accuracy_score(y_test, y_pred_sklearn)

plt.figure()
sns.barplot(x=["Manual NB", "Sklearn NB"], y=[acc_manual, acc_sklearn])
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison")
plt.ylim(0, 1)
plt.show()
