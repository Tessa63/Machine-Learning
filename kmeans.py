from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score

iris=load_iris()
x=iris.data
y=iris.target
features=iris.feature_names
print("X Features", x)
print("Target",y)
print(features)

kmeans=KMeans(n_clusters=3, random_state=10, n_init=10)
kmeans.fit(x)