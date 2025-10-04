import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import seaborn as sns

df=pd.read_csv("https://raw.githubusercontent.com/jiss-sngce/CO_3/main/jkcars.csv")
print(df.head())

print(df.shape)
print(df.info())

ndata=df[['Volume','Weight','CO2']]

print(ndata.head())

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sl_score=[]
for k in range (2,11):
    kmeans=KMeans(n_clusters=k, random_state=10, n_init=10)
    kmeans.fit(ndata)
    score=silhouette_score(ndata,kmeans.labels_)
    sl_score.append(score)
sil_df=pd.DataFrame({'k': range(2,11), 'Silhouette Score':sl_score})
print(sil_df)

plt.figure(figsize=(9,5))
plt.plot(sil_df['K'],sil_df['Silhouette Score'], marker='o')
plt.title("Silhoutte Score vs Number clusters")
plt.xlabel("Number od clusters")
p