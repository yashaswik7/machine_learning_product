import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc
import numpy as np
import pickle
import mlflow
import shap
import matplotlib.pyplot as plt
import os

def load_data():
    """Load processed features"""
    return pd.read_csv('data/processed/features.csv')

def train_model(X_train, y_train, algorithm='logistic'):
    """Enhanced training with hyperparameter tuning and experiment tracking"""
    # Initialize MLflow
    mlflow.set_experiment("Sentiment Analysis")
    
    with mlflow.start_run():
        if algorithm == 'logistic':
            # Logistic Regression parameters
            param_grid = {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear']
            }
            model = LogisticRegression(max_iter=1000)
            mlflow.log_param('algorithm', 'Logistic Regression')
            
        elif algorithm == 'random_forest':
            # Random Forest parameters
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            }
            model = RandomForestClassifier()
            mlflow.log_param('algorithm', 'Random Forest')
            
        elif algorithm == 'svm':
            # SVM parameters
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
            model = SVC(probability=True)
            mlflow.log_param('algorithm', 'SVM')
        
        # Grid search with cross-validation
        grid = GridSearchCV(model, param_grid, cv=5)
        grid.fit(X_train, y_train)
        
        # Log parameters and metrics
        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("best_cv_score", grid.best_score_)
        
        return grid.best_estimator_

def evaluate_model(model, X_test, y_test):
    """Comprehensive model evaluation with visualizations"""
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Standard metrics
    y_pred = model.predict(X_test)
    print("Model Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Enhanced confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    
    # Add labels
    classes = ['Negative', 'Positive']
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    
    # Add text annotations
    thresh = cm_normalized.max() / 2.
    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n({cm_normalized[i, j]:.1%})",
                    ha="center", va="center",
                    color="white" if cm_normalized[i, j] > thresh else "black")
    
    model_type = type(model).__name__
    plt.title(f'Confusion Matrix ({model_type})')
    plt.tight_layout()
    plt.savefig(f'results/confusion_matrix_{model_type}.png')
    plt.close()
    
    # ROC curve
    y_score = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_score, pos_label='positive')
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.savefig('results/roc_curve.png')
    plt.close()
    
    # Feature importance
    plt.figure()
    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, X_test)
        shap_values = explainer.shap_values(X_test)
        shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    elif isinstance(model, RandomForestClassifier):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    elif isinstance(model, SVC):
        explainer = shap.KernelExplainer(model.predict_proba, X_test.iloc[:50,:])
        shap_values = explainer.shap_values(X_test.iloc[:100,:])
        shap.summary_plot(shap_values[1], X_test.iloc[:100,:], plot_type="bar", show=False)
    plt.savefig('results/feature_importance.png')
    plt.close()

def main():
    # Load data
    df = load_data()
    
    # Split into features and target
    X = df.drop('sentiment', axis=1)
    y = df['sentiment']
    
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    
    # Train models
    print("\nTraining Logistic Regression...")
    lr_model = train_model(X_train, y_train, 'logistic')
    evaluate_model(lr_model, X_test, y_test)
    
    print("\nTraining Random Forest...")
    rf_model = train_model(X_train, y_train, 'random_forest')
    evaluate_model(rf_model, X_test, y_test)
    
    print("\nTraining SVM...")
    svm_model = train_model(X_train, y_train, 'svm')
    evaluate_model(svm_model, X_test, y_test)
    
    # Save all models
    with open('models/logistic_model.pkl', 'wb') as f:
        pickle.dump(lr_model, f)
    with open('models/random_forest_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    with open('models/svm_model.pkl', 'wb') as f:
        pickle.dump(svm_model, f)
    
    print("\nAll models saved to models/ directory")

if __name__ == '__main__':
    main()
