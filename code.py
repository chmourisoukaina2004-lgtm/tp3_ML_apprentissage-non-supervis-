import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns 
from scipy.stats import zscore
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram
from scipy.cluster.hierarchy import linkage
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA  
from sklearn.manifold import TSNE
import umap  
from sklearn.ensemble import IsolationForest


# 1 Compréhension des données 
# lecture de données de dataset : 
df = pd.read_csv("dataset_Mall_Customers.csv")
print("----------------------------------------------------------------------")
print("les 5 premiers liegne : ")
print(df.head()) # head fonction qui affiche les 5 premiers lignes

print("----------------------------------------------------------------------")
# # Les variables
print(" afficher les noms de variable de BD : ")
print(df.columns)
print("----------------------------------------------------------------------")
# # Déterminer les types de variables
print("type de colomns : ")
print(df.dtypes) 
# statistique : 
print("----------------------------------------------------------------------")
print("Statistiques descriptives  : ")
print(df.describe())

# # histograme : 
df.hist(figsize=(10,6))
plt.show()

# #2 Boxplots 
# ("----------------------------------------------------------------------")
print("Boxplots")
sns.boxenplot(data=df)
plt.show()

# #3 Corrélations :
print("----------------------------------------------------------------------")
print("Corrélations : ") 
correlations = df.corr(numeric_only=True)
print(correlations)
sns.heatmap(correlations,annot=True,cmap="coolwarm")
plt.show()

# # 4 scatter plot : 
print("----------------------------------------------------------------------")
print("scatter plot")
plt.figure(figsize=(10,6))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"]
)
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title('Income Annual VS Spending Score')
plt.show()

# 2 Prétraitement des données 
# a) Gestion des valeurs manquantes :
# # vérifier les valeurs manquants
print(df.isnull().sum()) 
# #imputation par moyenne : 

mean_imputer = SimpleImputer(strategy='mean')
df["Age"] = mean_imputer.fit_transform(df[["Age"]])
# #imputation par médiane  : 

median_imputer = SimpleImputer(strategy='median')
df["Annual Income (k$)"]= mean_imputer.fit_transform(
  df[["Annual Income (k$)"]]
)
# #imputation par mode   : 
mode_imputer = SimpleImputer(strategy='most_frequent')
df["Genre"]= mode_imputer.fit_transform(
  df[["Genre"]]).ravel()

# imputation KNN : 
knn_impu=KNNImputer(n_neighbors=3)
numeric_cols=df.select_dtypes(include=['int64','float64'])
df[numeric_cols.columns]=knn_impu.fit_transform(numeric_cols)


#label encoding : 
print("----------------------------------------------------------------------")
print("label encoding : ")
le=LabelEncoder()
df["genre_encoded"]=le.fit_transform(df["Genre"])
print(df["genre_encoded"])


# one - hot encoding : 
print("----------------------------------------------------------------------")
print(" one - hot encoding : ")
df_onehot=pd.get_dummies(df,columns=["Genre"])
print(df_onehot.head())

# min-max scalling :  utilisé pour DBSCAN 

scaller_minmax= MinMaxScaler()
x_minmax=scaller_minmax.fit_transform(
    df_onehot.select_dtypes(include=['int64','float64'])
)

print(x_minmax[:5])

# StandarScaler 
scaler_standard= StandardScaler()
X_standard = scaler_standard.fit_transform(
    df_onehot.select_dtypes(include=['int64','float64'])
)
print(X_standard[:5])

# # Traitement des valeurs aberrantes (outliers) 
numeric_cols = [
    'Age',
    'Annual Income (k$)',
    'Spending Score (1-100)'
]
#Z-score 
z_scores = np.abs(
    zscore(df[numeric_cols])
)
print('z-scores : ', z_scores[:5])
threshold = 3 
outliers_z=(z_scores > threshold)
print(outliers_z.sum())
# # IQR

Q1 = df[numeric_cols].quantile(0.25)
Q3 = df[numeric_cols].quantile(0.75)
IQR = Q3 - Q1
lower = Q1-1.5*IQR
upper = Q3+1.5*IQR
print(IQR)

outliers_iqr=(
    (df[numeric_cols] < lower ) | (df[numeric_cols] >  upper )
)
print('outliers iqr : ',outliers_iqr.sum())

# #Isolation Forest (option avancée) 


iso = IsolationForest(
contamination=0.05,
random_state=42
)
predictions = iso.fit_predict( df [numeric_cols])

df['outliers_IF']=predictions
print(df['outliers_IF'].value_counts())

outliers_IF = df[
    df['outliers_IF']==-1
]
print('outlires Isolation Forest : ',outliers_IF)
# visualisation outliers :
df.hist(figsize=(8,6))
sns.boxenplot(data=df[numeric_cols])
plt.title('boxplot variables numérique s')
plt.show()

# # METHDE COUDE  (elbow)
# # trouver K mailleure 
inertia = []
for k in range(1,11):
  kmeans = KMeans(
  n_clusters=k,
  random_state=42
  )
  kmeans.fit(X_standard)
  inertia.append(kmeans. inertia_)

# # # visualisation 

plt.figure(figsize=(8,5))
plt.plot(
range(1,11),
inertia,
marker='o'
)
plt.xlabel("Nombre de clusters K")
plt.ylabel("Inertia")
plt.title("Méthode du coude")
plt.show()

# #appliquer k means 
kmeans = KMeans(
  n_clusters=5,random_state=42
)

labels= kmeans.fit_predict(X_standard)
print(labels)

# ajouter clesters : 
df["Cluster"]=labels
print(df.head())

print("----------------------------------------------------------------------")
print("scatter plot")
plt.figure(figsize=(8,6))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap='viridis'
)
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title('Clusters k means ')
plt.show()

# # centroides 

print('centroides : ', kmeans.cluster_centers_)
centers = kmeans.cluster_centers_
plt.figure(figsize=(8,6))
plt.scatter( X_standard[:,2],
X_standard[:,3],
c=labels,
cmap='viridis'
)
plt.scatter(
centers[:,2],
centers[:,3],
c='red',
s=200,
marker='X'
)
plt.title("Clusters et Centroïdes")
plt.show()


# # DBSCANE 

dbscan= DBSCAN(
  eps = 0.8 , 
  min_samples=5
)
labels_dbscan= dbscan.fit_predict(X_standard)
print(labels_dbscan)

# ajouter clusters : 
df["Cluster_DBDCAN"]=labels_dbscan
print(df.head())

n_clusters=len(set(labels_dbscan))-(
  1 if -1 in labels_dbscan else 0
)
print("nombres clasters : ", n_clusters)

# nombbre outliers : 
n_outliers = list(labels_dbscan).count(-1)
print("nombres outliers  : ", n_outliers)

# visualisation clusters : 
print("----------------------------------------------------------------------")
print("scatter plot")
plt.figure(figsize=(8,6))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=labels_dbscan,
    cmap='viridis'
)
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title('DBSCAN clusters ')
plt.show()


# visualisation outliers : 
outliers = df[
  df["Cluster_DBDCAN"] ==-1]
print('dbscan outliers : ',outliers)

eps_values=[0.3,0.5,0.8,1.0]
for eps in eps_values :
  dbscan = DBSCAN(
    eps=eps, min_samples=5
  )
  labels=dbscan.fit_predict(X_standard)
  n_clusters=len(set(labels))-(
      1 if -1 in labels else 0
  )
  print(f"eps={eps}")
  print("Clusters : ", n_clusters)
  print("outliers : ",list(labels).count(-1)) 


# Agglomerative Clustering (hiérarchique) 
# creer le model : 
agglo = AgglomerativeClustering(
    n_clusters=5
)

labels_agglo= agglo.fit_predict(X_standard)

print('labels agglo :', labels_agglo )

df['Clusters_agglo']= labels_agglo

print(df.head())

print("scatter plot")
plt.figure(figsize=(8,6))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Clusters_agglo"], 
    cmap='viridis'
)
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title('agglomerative cluqtiring ')
plt.show()
linked= linkage(
    X_standard,method='ward'
)
plt.figure(figsize=(12,6))
dendrogram(linked)
plt.xlabel(" observations ")
plt.ylabel(" distance ")
plt.title("dendrogramme")
plt.show()

# #nombre de clauster trouver : 
print("Clusters trouvé : ")
print(df["Clusters_agglo"].unique())
# nombre de points par clusters 
print("nombre de points par clusters  : ",df["Clusters_agglo"].value_counts())


gmm = GaussianMixture(
    n_components=5,
    covariance_type='full',
    random_state=42
)

gmm.fit(X_standard)

labbels_gmm= gmm.predict(X_standard)
# afficher clusters : 
print(' clusters : ', labbels_gmm)


df["Cluster_GMM"]=labbels_gmm
print(df.head())

# visualisation  clusters :
print("scatter plot")
plt.figure(figsize=(8,6))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster_GMM"], 
    cmap='viridis'
)
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title(' Gaussian Mixture Models clustering ')
plt.show()

# centres des  Gaussiennes ;
centers=gmm.means_
print( "moyenne de clusters : ", gmm.means_)
probabilities=gmm.predict_proba(X_standard)
print(probabilities[:5])


plt.figure(figsize=(8,6))
plt.scatter( 
X_standard[:,2],
X_standard[:,3],
c=labbels_gmm,
cmap='viridis'
)
plt.scatter(
centers[:,2],
centers[:,3],
c='red',
s=200,
marker='X'
)
plt.title("Clusters GMM et centres ")
plt.show()

#afficher clusters : 
print("clusters trouvé :", df["Cluster_GMM"].unique())

print("nombres d'observation par clusters : ",df["Cluster_GMM"].value_counts())


# creation de modele PCA : 
pca= PCA(
    n_components=2
)


x_pca= pca.fit_transform(X_standard)
print(x_pca.shape)

print("données pcs : ", x_pca[:5])

# variance  explored :
print( " variance expliquée : ", pca.explained_variance_ratio_)

# variable conservé : 
total_variance = pca.explained_variance_ratio_.sum()
print("tatale variance :  ",total_variance)

# visualisation pca : 
plt.figure(figsize=(8,6))
plt.scatter( x_pca[:,0],
x_pca[:,1]
)

plt.xlabel('component 1 ')
plt.ylabel("component 2 ")
plt.title("prejectio pca : ")
plt.show()


# composant principale : 
print('composant principal : ', pca.components_)

# creation de TSNE  : 
tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42
)

x_tsne = tsne.fit_transform(X_standard)
print('shape apres TSNE : ', x_tsne.shape)
print('données t-SNE : ', x_tsne[:5])

# # visualisation TSNE : 
plt.figure(figsize=(8,6))
plt.scatter( 
x_tsne[:,0],
x_tsne[:,1],
)
plt.xlabel("tsne 1 ")
plt.ylabel("tsne 2 ")
plt.title("prejection TSNE  ")
plt.show()


# test d'autre valeurs de perplexity : 

perplexities  = [5,10,30,50]
for p in perplexities : 
    tsne_test=TSNE(
        n_components=2,
        perplexity=p,
        random_state=42
    )
    x_test= tsne_test.fit_transform(X_standard)
    plt.figure(figsize=(8,6))
    plt.scatter( 
    x_tsne[:,0],
    x_tsne[:,1],
    )
    plt.title(f"prejection TSNE avec perplexity ={p}")


# UMAP 
umap_model= umap.UMAP(
    n_components=2 , 
    n_neighbors=15 , 
    min_dist=0.1 , 
    random_state=42
)

x_umap = umap_model.fit_transform(X_standard)

print("shape apres UMAP : ", x_umap.shape)

# afficher données umap : 
print ("données umap : ", x_umap[:5])

# visualisation : 

plt.figure(figsize=(8,6))
plt.scatter( 
x_umap[:,0],
x_umap[:,1],
)
plt.xlabel("UMAP ")
umap_model= umap.UMAP(
    n_components=2 , 
    n_neighbors=15 , 
    min_dist=0.1 , 
    random_state=42
)

x_umap = umap_model.fit_transform(X_standard)

print("shape apres UMAP : ", x_umap.shape)

# afficher données umap : 
print ("données umap : ", x_umap[:5])

# visualisation : 

plt.figure(figsize=(8,6))
plt.scatter( 
x_umap[:,0],
x_umap[:,1],
)
plt.xlabel("UMAP 1 ")
plt.ylabel("UMAP 2 ")
plt.title("prejection UMAP  ")
plt.show()

# test des autres valeurs de neighbors : 

neighbors_values  = [5,10,15,30]
for p in neighbors_values : 
    umap_test=umap.UMAP(
        n_components=2,
        n_neighbors=p,
        random_state=42
    )
    x_test= umap_test.fit_transform(X_standard)
    plt.figure(figsize=(7,5))
    plt.scatter( 
    x_test[:,0],
    x_test[:,1],
    )
plt.xlabel("UMAP 1 ")
plt.ylabel("UMAP 2 ")
plt.title("prejection UMAP  ")
plt.show()

# test des autres valeurs de neighbors : 

neighbors_values  = [5,10,15,30]
for p in neighbors_values : 
    umap_test=umap.UMAP(
        n_components=2,
        n_neighbors=p,
        random_state=42
    )
    x_test= umap_test.fit_transform(X_standard)
    plt.figure(figsize=(7,5))
    plt.scatter( 
    x_test[:,0],
    x_test[:,1],
    )
    plt.title(f"prejection umap avec neighbors_values ={p}")
    plt.show()

from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import calinski_harabasz_score

#2.4 Évaluation des modèles 
# 1 - evaluation de k-means : 
# • Silhouette Score 
silhouette_keans =  silhouette_score(
    X_standard, labels
)


# • Davies-Bouldin Index 
dbi_kmeans = davies_bouldin_score(
  X_standard,labels
)


# # • Calinski-Harabasz Index 
ch_kmeans = calinski_harabasz_score(
  X_standard,labels
)

print('affichage evaluation  k-means :')
print(" Silhouette Score : ", silhouette_keans)
print(" Davies-Bouldin Index : ", dbi_kmeans)
print("Calinski-Harabasz Index : ", ch_kmeans)
 

# 2 - evaluation de DBSCAN : 
# 1 suprimer les outliers -1 : 
mask = labels_dbscan != -1 
x_dbscan = X_standard[mask]

# clusters sans outliers : 
labels_dbscan_clean = labels_dbscan[mask]

if len(set(labels_dbscan_clean)) >1 :
  #  Silhouette Score : 
    Silhouette_dbscan = silhouette_score(
        x_dbscan, labels_dbscan_clean
    )

  #  Davies-Bouldin Index 
    dbi_dbscan = davies_bouldin_score(
    x_dbscan,labels_dbscan_clean
    )

  # Calinski-Harabasz Index : 
    ch_dbscan= calinski_harabasz_score(
            x_dbscan, labels_dbscan_clean
        )
    print('affichage evaluation dbscane : ')
    print(" Silhouette Score : ", Silhouette_dbscan)
    print(" Davies-Bouldin Index : ", dbi_dbscan)
    print("Calinski-Harabasz Index : ", ch_dbscan)

else : 
   print("impossible d'evaluer au moins 2 clusters ;")


# 1 - evaluation de AGGLOMERATIVE  : 
# • Silhouette Score 
silhouette_AGGLO =  silhouette_score(
    X_standard, labels_agglo
)


# # # • Davies-Bouldin Index 
dbi_AGGLO = davies_bouldin_score(
  X_standard,labels_agglo
)


# # # • Calinski-Harabasz Index 
ch_AGGLO = calinski_harabasz_score(
  X_standard,labels_agglo
)

print('affichage evaluation AGGLOMERATIVE : ')
print(" Silhouette Score : ", silhouette_AGGLO)
print(" Davies-Bouldin Index : ", dbi_AGGLO)
print("Calinski-Harabasz Index : ", ch_AGGLO)


# evaluation GMM : 
# • Silhouette Score 
silhouette_gmm =  silhouette_score(
    X_standard, labbels_gmm
)


# • Davies-Bouldin Index 
dbi_gmm= davies_bouldin_score(
  X_standard,labbels_gmm
)


# • Calinski-Harabasz Index 
ch_gmm = calinski_harabasz_score(
  X_standard,labbels_gmm
)


print('affichage evaluation GMM : ')

print(" Silhouette Score : ", silhouette_gmm)
print(" Davies-Bouldin Index : ", dbi_gmm)
print("Calinski-Harabasz Index : ", ch_gmm)



# Évaluation visuelle 

# Projection 2D (PCA ) 
pca=PCA(n_components=2)
x_pca= pca.fit_transform(X_standard)

# vusialisation des cluster de k means : 

plt.figure(figsize=(8,6))
plt.scatter( 
x_pca[:,0],
x_pca[:,1],
c=labels, cmap='viridis'
)
plt.xlabel('pca 1 ')
plt.ylabel('pca 2 ')

plt.title("clusters visualiser avec pca ")
plt.show()


# Projection 2D t-SNE
tsne=TSNE(n_components=2,random_state=42)
x_tsne=tsne.fit_transform(X_standard)

# vusialisation des cluster de k means : 

plt.figure(figsize=(8,6))
plt.scatter( 
x_tsne[:,0],
x_tsne[:,1],
c=labels, cmap='viridis'
)
plt.xlabel('tsne 1 ')
plt.ylabel('tsne 2 ')

plt.title("clusters visualiser avec tsne ")
plt.show()



# visualisation DBSCAN : 

plt.figure(figsize=(8,6))
plt.scatter( 
x_tsne[:,0],
x_tsne[:,1],
c=labels_dbscan, 
cmap='viridis'
)

plt.title("DBSCAN visualiser clusters  avec tsne ")
plt.show()


# visualisation gmm : 

plt.figure(figsize=(8,6))
plt.scatter( 
x_tsne[:,0],
x_tsne[:,1],
c=labbels_gmm, 
cmap='viridis'
)


plt.title("gmm visualiser clusters  avec tsne ")
plt.show()

