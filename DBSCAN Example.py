## DBScan = eps = 2
## minPts = 3

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

X = np.array([
    [2,10], #1
    [2,5],  #2
    [8,4],  #2
    [5,8],  #4
    [7,5],  #5
    [6,4],  #6
    [1,2],  #7
    [4,9],  #8
    [5,5],  #9
    [3,8],  #10
    ])

db = DBSCAN(eps=2, min_samples=3)
labels = db.fit_predict(X)  ## Output: Cluster labels for each point, -1 for noise, same number indicates a cluster 
print(labels)


plt.scatter(X[:,0], X[:,1], c=labels)
for i, point in enumerate(X):
    plt.text(point[0]+0.1, point[1]+0.1, f"{i}")

plt.title("DBSCAN Clustering")
plt.show()