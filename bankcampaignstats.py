import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('./dataset/bank.csv')

# How many yes and no we have in our data

sns.countplot(x='deposit', data=df)
plt.title('The Class Balance (Bar Chart of Yes/No)')
plt.show()

# what age are our customers

sns.histplot(data=df['age'], kde=True, color='skyblue')
plt.title('The Age Histogram')
plt.show()

# Which job type is most likely to give us money

sns.countplot(data=df, x='job', hue='deposit')
plt.xticks(rotation=45)
plt.title('Job vs. Deposit (The Hue Chart)')
plt.show()

# Influence of call duration on deposit

plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='duration', hue='deposit', kde=True, element="step")
plt.title('Impact de la durée d\'appel sur la souscription')
plt.xlabel('Durée de l\'appel (secondes)')
plt.show()

# Coorelation matrix

numerics = df[['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']]
corr_matrix = numerics.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title('The Correlation Heatmap')
plt.show()