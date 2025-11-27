# zone_clustering.py
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

class UrbanZoneClustering:
    def __init__(self):
        self.kmeans = None
        self.scaler = StandardScaler()
    
    def generate_urban_data(self, n_zones=200):
        """Generate simulated urban zone data"""
        np.random.seed(42)
        
        data = {
            'population_density': np.random.gamma(2, 100, n_zones),
            'industrial_zones': np.random.randint(0, 10, n_zones),
            'green_spaces': np.random.uniform(5, 50, n_zones),
            'traffic_intensity': np.random.normal(500, 150, n_zones),
            'avg_pollution': np.random.normal(40, 20, n_zones),
            'public_transit_access': np.random.uniform(0, 1, n_zones)
        }
        
        return pd.DataFrame(data)
    
    def find_optimal_clusters(self, data):
        """Find optimal number of clusters using elbow method"""
        wcss = []
        silhouette_scores = []
        
        for i in range(2, 11):
            kmeans = KMeans(n_clusters=i, random_state=42)
            kmeans.fit(data)
            wcss.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(data, kmeans.labels_))
        
        # Plot elbow curve
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(range(2, 11), wcss, marker='o')
        plt.title('Elbow Method')
        plt.xlabel('Number of Clusters')
        plt.ylabel('WCSS')
        
        plt.subplot(1, 2, 2)
        plt.plot(range(2, 11), silhouette_scores, marker='o', color='red')
        plt.title('Silhouette Scores')
        plt.xlabel('Number of Clusters')
        plt.ylabel('Silhouette Score')
        
        plt.tight_layout()
        plt.savefig('results/visualizations/elbow_plot.png')
        plt.show()
        
        return wcss, silhouette_scores
    
    def perform_clustering(self, n_clusters=4):
        """Perform K-means clustering"""
        data = self.generate_urban_data()
        scaled_data = self.scaler.fit_transform(data)
        
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = self.kmeans.fit_predict(scaled_data)
        
        data['cluster'] = clusters
        
        # Analyze cluster characteristics
        cluster_profile = data.groupby('cluster').mean()
        print("Cluster Profiles:")
        print(cluster_profile)
        
        return data, cluster_profile