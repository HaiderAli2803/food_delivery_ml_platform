import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, classification_report

# target predictive analysis script
# executes random forest pipelines to model distribution timelines and risk instances

def run_regression_pipeline(df):
    # evaluate time estimation using continuous forest regression architectures
    if 'Time_taken(min)' not in df.columns:
        return None
        
    X = df.drop(columns=['Time_taken(min)', 'late_delivery_risk'], errors='ignore')
    y = df['Time_taken(min)']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    regressor = RandomForestRegressor(n_estimators=100, random_state=42)
    regressor.fit(X_train, y_train)
    
    predictions = regressor.predict(X_test)
    rmse = mean_squared_error(y_test, predictions, squared=False)
    r2 = r2_score(y_test, predictions)
    
    print(f"regression engine outcomes - rmse: {rmse:.2f}, r2 variance score: {r2:.2f}")
    return regressor

def run_classification_pipeline(df):
    # predict categorical risk thresholds via targeted classification runs
    if 'late_delivery_risk' not in df.columns:
        return None
        
    X = df.drop(columns=['late_delivery_risk'], errors='ignore')
    y = df['late_delivery_risk']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(X_train, y_train)
    
    predictions = classifier.predict(X_test)
    
    print("\nclassification performance analysis:")
    print(classification_report(y_test, predictions))
    
    # output the tracking performance confusion matrix image file
    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='gray', cbar=False)
    plt.xlabel('predicted target categories')
    plt.ylabel('true label orientation')
    plt.title('logistic late delivery risk matrix')
    plt.tight_layout()
    plt.savefig('late_risk_matrix.png', dpi=300)
    plt.show()
    
    return classifier
