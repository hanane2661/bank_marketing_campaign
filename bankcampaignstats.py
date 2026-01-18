import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('./dataset/bank.csv')

# How many yes and no we have in our data

sns.countplot(x='deposit', data=df)
plt.title('How many yes and no we have')
plt.show()

# what age are our customers

sns.histplot(data=df['age'], kde=True, color='skyblue')
plt.show()

# Which job type is most likely to give us money

sns.countplot(data=df, x='job', hue='deposit')
plt.xticks(rotation=45)
plt.show()

#

sns.boxplot(x='age', y='deposit', data=df)
plt.show()