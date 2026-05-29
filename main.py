import sys
import os

# pull dynamic folder workspace paths into executing environment context
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import data_loader
import clustering_analysis
import predictive_modelling

def main():
    print("=" * 60)
    print("FOOD DISTRIBUTION LOGISTICS PREDICTIVE MACHINE LEARNING HUB")
    print("=" * 60)
    
    file_path = os.path.join(os.path.dirname(__file__), 'data', 'food_delivery_dataset.csv')
    
    if not os.path.exists(file_path):
        print(f"system path error: csv target not found at {file_path}")
        print("please add the source dataset inside your tracking folder layout data directory")
        return

    print("1. cleaning raw dataset profiles and continuous scaling...")
    raw_df = data_loader.load_clean_dataset(file_path)
    processed_df = data_loader.process_features(raw_df)
    
    print("\n2. computing multi profile clustering via k-means algorithms...")
    _, clustered_df = clustering_analysis.generate_kmeans_profiles(processed_df)
    
    print("\n3. evaluating continuous random forest regression configurations...")
    predictive_modelling.run_regression_pipeline(clustered_df)
    
    print("\n4. processing customer delay classification parameters...")
    predictive_modelling.run_classification_pipeline(clustered_df)
    
    print("\n" + "=" * 60)
    print("predictive machine learning optimization pipeline complete")
    print("=" * 60)

if __name__ == "__main__":
    main()
