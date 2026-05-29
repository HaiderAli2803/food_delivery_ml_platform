import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# logistics profile clustering module
# tracks geographic distribution clusters via unsupervised kmeans components

def evaluate_clusters(df, max_k=10):
    # compute inertia curves to locate the mathematical elbow point
    features = ['Delivery_person_Age', 'Delivery_person_Ratings', 'distance_miles']
    X = df[[f for f in features if f in df.columns]]
    
    inertia = []
    k_range = range(1, max_k + 1)
    
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertia.append(km.inertia_)
        
    return k_range, inertia

def generate_kmeans_profiles(df, n_clusters=3):
    # apply optimized cluster labels onto delivery profile instances
    features = ['Delivery_person_Age', 'Delivery_person_Ratings', 'distance_miles']
    X = df[[f for f in features if f in df.columns]]
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['logistics_cluster'] = kmeans.fit_predict(X)
    
    return kmeans, df
