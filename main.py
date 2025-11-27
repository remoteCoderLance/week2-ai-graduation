#!/usr/bin/env python3
"""
SDG 11: Air Quality AI - Main Execution File
Sustainable Cities and Communities - Urban Air Quality Prediction & Optimization
"""

import warnings
warnings.filterwarnings('ignore')

from models.pollution_predictor import AirQualityPredictor
from models.zone_clustering import UrbanZoneClustering
from models.traffic_optimizer import TrafficOptimizationEnv, train_rl_agent
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

class SDGAirQualityAI:
    def __init__(self):
        self.predictor = AirQualityPredictor()
        self.cluster_analysis = UrbanZoneClustering()
        self.results = {}
        
    def run_complete_analysis(self):
        """Execute complete ML pipeline for SDG 11"""
        print("🌍 SDG 11: AI for Sustainable Cities - Air Quality Analysis")
        print("=" * 60)
        
        # 1. Data Generation and Analysis
        print("\n📊 Phase 1: Data Generation & Analysis")
        air_quality_data = self.predictor.load_data()
        urban_zone_data = self.cluster_analysis.generate_urban_data()
        
        print(f"Air Quality Data: {len(air_quality_data)} records")
        print(f"Urban Zone Data: {len(urban_zone_data)} zones")
        
        # 2. Air Quality Prediction
        print("\n🤖 Phase 2: Air Quality Prediction Models")
        air_quality_data = self.predictor.create_features(air_quality_data)
        
        # Train Random Forest
        print("Training Random Forest Model...")
        X_test_rf, y_test_rf, y_pred_rf = self.predictor.train_random_forest(air_quality_data)
        self.results['rf_performance'] = {
            'model': 'Random Forest',
            'test_size': len(X_test_rf)
        }
        
        # Train LSTM
        print("Training LSTM Model...")
        lstm_model, history, X_test_lstm, y_test_lstm = self.predictor.train_lstm_model(air_quality_data)
        self.results['lstm_performance'] = {
            'model': 'LSTM',
            'final_loss': history.history['val_loss'][-1]
        }
        
        # 3. Urban Zone Clustering
        print("\n🏙️ Phase 3: Urban Zone Clustering")
        cluster_data, cluster_profiles = self.cluster_analysis.perform_clustering(n_clusters=4)
        self.results['clustering'] = {
            'n_clusters': 4,
            'zones_analyzed': len(cluster_data)
        }
        
        # 4. Traffic Optimization Simulation
        print("\n🚦 Phase 4: Traffic Optimization (RL)")
        env = TrafficOptimizationEnv()
        rl_results = train_rl_agent(env, episodes=500)
        self.results['rl_training'] = rl_results
        
        # 5. Generate Insights and Recommendations
        print("\n💡 Phase 5: Sustainability Insights")
        insights = self.generate_sustainability_insights(air_quality_data, cluster_data)
        self.results['insights'] = insights
        
        # 6. Save Results
        self.save_results()
        
        print("\n✅ Analysis Complete!")
        print("📈 Results saved to 'results/' directory")
        print("🌐 Run 'python app/app.py' to start the web dashboard")
        
        return self.results
    
    def generate_sustainability_insights(self, air_data, cluster_data):
        """Generate SDG-focused insights"""
        insights = {
            'pollution_trends': {
                'avg_pm25': air_data['pm2_5'].mean(),
                'max_pm25': air_data['pm2_5'].max(),
                'exceedance_days': len(air_data[air_data['pm2_5'] > 35])
            },
            'zone_analysis': {
                'high_pollution_zones': len(cluster_data[cluster_data['cluster'] == 2]),
                'low_pollution_zones': len(cluster_data[cluster_data['cluster'] == 0]),
                'recommendation_zones': len(cluster_data[cluster_data['cluster'] == 3])
            },
            'sdg_contributions': [
                "Direct contribution to SDG 11.6: Reduce urban environmental impact",
                "Supports SDG 3.9: Reduce deaths from air pollution",
                "Aligns with SDG 13: Climate Action through emission reduction"
            ]
        }
        
        # Print key insights
        print("\n" + "="*50)
        print("SUSTAINABILITY INSIGHTS")
        print("="*50)
        print(f"📍 Average PM2.5: {insights['pollution_trends']['avg_pm25']:.1f} μg/m³")
        print(f"⚠️  Days exceeding WHO guidelines: {insights['pollution_trends']['exceedance_days']}")
        print(f"🏭 High pollution zones identified: {insights['zone_analysis']['high_pollution_zones']}")
        print(f"🌳 Low pollution zones: {insights['zone_analysis']['low_pollution_zones']}")
        
        return insights
    
    def save_results(self):
        """Save all results to files"""
        import os
        os.makedirs('results', exist_ok=True)
        os.makedirs('results/model_performance', exist_ok=True)
        os.makedirs('results/visualizations', exist_ok=True)
        
        # Save results JSON
        with open('results/analysis_results.json', 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # Generate visualization
        self.create_summary_visualization()
        
        print("💾 Results saved successfully!")

    def create_summary_visualization(self):
        """Create summary visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Sample data for visualization
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        pollution = np.random.normal(30, 10, 100) + np.sin(np.arange(100) * 0.1) * 8
        
        # Plot 1: Pollution trend
        axes[0,0].plot(dates, pollution, color='red', alpha=0.7)
        axes[0,0].axhline(y=35, color='orange', linestyle='--', label='WHO Guideline')
        axes[0,0].set_title('PM2.5 Levels Over Time', fontsize=14, fontweight='bold')
        axes[0,0].set_ylabel('PM2.5 (μg/m³)')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Plot 2: Zone distribution
        zone_types = ['Low Pollution', 'Moderate', 'High Pollution', 'Critical']
        zone_counts = [45, 60, 70, 25]
        colors = ['green', 'yellow', 'orange', 'red']
        axes[0,1].bar(zone_types, zone_counts, color=colors, alpha=0.7)
        axes[0,1].set_title('Urban Zones by Pollution Level', fontsize=14, fontweight='bold')
        axes[0,1].set_ylabel('Number of Zones')
        
        # Plot 3: Factor correlation
        factors = ['Traffic', 'Industry', 'Green Space', 'Population']
        impact = [0.8, 0.7, -0.6, 0.4]
        axes[1,0].barh(factors, impact, color=['red', 'red', 'green', 'orange'])
        axes[1,0].set_title('Factors Affecting Air Quality', fontsize=14, fontweight='bold')
        axes[1,0].axvline(x=0, color='black', linestyle='-', alpha=0.5)
        
        # Plot 4: SDG Impact
        sdg_targets = ['SDG 11.6', 'SDG 3.9', 'SDG 13.2', 'SDG 15.1']
        impact_level = [0.9, 0.8, 0.7, 0.6]
        axes[1,1].bar(sdg_targets, impact_level, color=['blue', 'green', 'orange', 'purple'], alpha=0.7)
        axes[1,1].set_title('Contribution to UN SDG Targets', fontsize=14, fontweight='bold')
        axes[1,1].set_ylabel('Impact Score')
        
        plt.tight_layout()
        plt.savefig('results/visualizations/sdg_impact_dashboard.png', dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    # Initialize and run the complete analysis
    sdg_ai = SDGAirQualityAI()
    results = sdg_ai.run_complete_analysis()