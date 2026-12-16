"""Leakage-safe preprocessing and classification pipeline on Breast Cancer data."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
preprocess = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
model = make_pipeline(preprocess, LogisticRegression(max_iter=2000, random_state=42))
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test), target_names=data.target_names))
