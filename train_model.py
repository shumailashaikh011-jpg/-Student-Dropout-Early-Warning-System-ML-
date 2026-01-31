import pandas as pd
import numpy as np
from pathlib import Path
import json
import pickle
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Simple implementations for when sklearn is not available
class SimpleLogisticRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
    
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -250, 250)))
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for i in range(self.iterations):
            # Forward pass
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)
            
            # Backward pass
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
    
    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self.sigmoid(linear_model)
        return np.column_stack((1 - y_predicted, y_predicted))
    
    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= threshold).astype(int)

class SimpleRandomForest:
    def __init__(self, n_estimators=10, max_depth=5):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.trees = []
    
    def fit(self, X, y):
        self.trees = []
        n_samples, n_features = X.shape
        
        for _ in range(self.n_estimators):
            # Bootstrap sampling
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[indices], y[indices]
            
            # Simple decision tree (using sklearn if available, otherwise simple version)
            try:
                tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=42)
                tree.fit(X_boot, y_boot)
            except:
                # Fallback to simple tree
                tree = SimpleDecisionTree(max_depth=self.max_depth)
                tree.fit(X_boot, y_boot)
            
            self.trees.append(tree)
    
    def predict_proba(self, X):
        if not self.trees:
            return np.zeros((len(X), 2))
        
        predictions = []
        for tree in self.trees:
            try:
                pred = tree.predict_proba(X)
            except:
                pred = tree.predict_proba(X)
            predictions.append(pred[:, 1])
        
        avg_pred = np.mean(predictions, axis=0)
        return np.column_stack((1 - avg_pred, avg_pred))
    
    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= threshold).astype(int)

class SimpleDecisionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.tree = None
    
    def fit(self, X, y):
        self.tree = self._build_tree(X, y, depth=0)
    
    def _build_tree(self, X, y, depth):
        if depth >= self.max_depth or len(np.unique(y)) == 1:
            return {'class': np.bincount(y).argmax(), 'is_leaf': True}
        
        n_samples, n_features = X.shape
        best_gini = 1
        best_feature = None
        best_threshold = None
        
        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                
                if len(left_mask) == 0 or len(right_mask) == 0:
                    continue
                
                gini = self._calculate_gini(y[left_mask], y[right_mask])
                if gini < best_gini:
                    best_gini = gini
                    best_feature = feature
                    best_threshold = threshold
        
        if best_feature is None:
            return {'class': np.bincount(y).argmax(), 'is_leaf': True}
        
        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask
        
        return {
            'feature': best_feature,
            'threshold': best_threshold,
            'left': self._build_tree(X[left_mask], y[left_mask], depth + 1),
            'right': self._build_tree(X[right_mask], y[right_mask], depth + 1),
            'is_leaf': False
        }
    
    def _calculate_gini(self, left_y, right_y):
        def gini_impurity(y):
            if len(y) == 0:
                return 0
            p = np.bincount(y) / len(y)
            return 1 - np.sum(p ** 2)
        
        n_left, n_right = len(left_y), len(right_y)
        n_total = n_left + n_right
        
        return (n_left / n_total) * gini_impurity(left_y) + (n_right / n_total) * gini_impurity(right_y)
    
    def predict_proba(self, X):
        predictions = []
        for sample in X:
            prob = self._predict_single(sample, self.tree)
            predictions.append([1 - prob, prob])
        return np.array(predictions)
    
    def _predict_single(self, sample, node):
        if node['is_leaf']:
            return node['class']
        
        if sample[node['feature']] <= node['threshold']:
            return self._predict_single(sample, node['left'])
        else:
            return self._predict_single(sample, node['right'])

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model performance"""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    print(f"\n=== {model_name} Performance ===")
    print("Classification Report:")
    
    # Simple classification metrics
    tp = np.sum((y_pred == 1) & (y_test == 1))
    tn = np.sum((y_pred == 0) & (y_test == 0))
    fp = np.sum((y_pred == 1) & (y_test == 0))
    fn = np.sum((y_pred == 0) & (y_test == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(y_test)
    
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-Score: {f1:.3f}")
    
    # Calculate AUC
    try:
        auc = roc_auc_score(y_test, y_proba)
        print(f"AUC-ROC: {auc:.3f}")
    except:
        print("AUC-ROC: Could not calculate")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': y_pred,
        'probabilities': y_proba
    }

def train_and_evaluate_models():
    """Train and evaluate multiple models"""
    
    # Load processed data
    X_train = pd.read_csv('data/X_train.csv').values
    X_test = pd.read_csv('data/X_test.csv').values
    y_train = pd.read_csv('data/y_train.csv').values.flatten()
    y_test = pd.read_csv('data/y_test.csv').values.flatten()
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Training dropout rate: {y_train.mean():.2%}")
    print(f"Test dropout rate: {y_test.mean():.2%}")
    
    models = {}
    results = {}
    
    # Model 1: Logistic Regression
    print("\nTraining Logistic Regression...")
    lr_model = SimpleLogisticRegression(learning_rate=0.01, iterations=1000)
    lr_model.fit(X_train, y_train)
    models['logistic_regression'] = lr_model
    results['logistic_regression'] = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    
    # Model 2: Random Forest
    print("\nTraining Random Forest...")
    rf_model = SimpleRandomForest(n_estimators=20, max_depth=5)
    rf_model.fit(X_train, y_train)
    models['random_forest'] = rf_model
    results['random_forest'] = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    
    # Model 3: Decision Tree
    print("\nTraining Decision Tree...")
    dt_model = SimpleDecisionTree(max_depth=4)
    dt_model.fit(X_train, y_train)
    models['decision_tree'] = dt_model
    results['decision_tree'] = evaluate_model(dt_model, X_test, y_test, "Decision Tree")
    
    # Select best model based on F1-score
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
    best_model = models[best_model_name]
    
    print(f"\n=== BEST MODEL: {best_model_name.upper()} ===")
    print(f"F1-Score: {results[best_model_name]['f1']:.3f}")
    print(f"Accuracy: {results[best_model_name]['accuracy']:.3f}")
    print(f"Recall: {results[best_model_name]['recall']:.3f}")
    
    # Save best model
    with open('models/dropout_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    
    # Save model metadata
    model_info = {
        'best_model': best_model_name,
        'performance': results[best_model_name],
        'feature_columns': open('data/feature_columns.txt').read().splitlines()
    }
    
    with open('models/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print(f"\nBest model saved: models/dropout_model.pkl")
    print(f"Model info saved: models/model_info.json")
    
    return best_model, results

if __name__ == "__main__":
    # Create models directory
    Path('models').mkdir(exist_ok=True)
    
    # Train and evaluate models
    best_model, results = train_and_evaluate_models()
