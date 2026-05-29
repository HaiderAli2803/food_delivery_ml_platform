import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

# data loading and cleaning module
# handles missing rows scaling operations and drops unique tracking IDs

def load_clean_dataset(file_path):
    # read target csv dataset and remove structural noise columns
    df = pd.read_csv(file_path)
    
    drop_cols = ['ID', 'Delivery_person_ID', 'Order_Date', 'Time_Orderd', 'Time_Order_picked']
    df = df.drop(columns=drop_cols, errors='ignore')
    
    # handle missing string labels or numeric values via clean median substitution
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())
            
    return df

def process_features(df):
    # transform non numeric object types into categorical label indices
    le = LabelEncoder()
    cat_features = ['Weatherconditions', 'Road_traffic_density', 'Type_of_order', 'Type_of_vehicle', 'Festival', 'City']
    
    for col in cat_features:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
            
    # scale operational continuous metrics to eliminate absolute magnitude bias
    scaler = StandardScaler()
    scale_features = ['Delivery_person_Age', 'Delivery_person_Ratings', 'multiple_deliveries', 'distance_miles']
    
    valid_scale = [f for f in scale_features if f in df.columns]
    if valid_scale:
        df[valid_scale] = scaler.fit_transform(df[valid_scale])
        
    return df