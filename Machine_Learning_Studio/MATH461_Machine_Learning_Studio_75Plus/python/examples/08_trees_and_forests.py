"""Decision tree versus random forest on the Wine dataset."""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
models = {"Decision tree": DecisionTreeClassifier(max_depth=4, random_state=42), "Random forest": RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=42)}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(name, "accuracy=", round(accuracy_score(y_test, pred), 4), "macro-F1=", round(f1_score(y_test, pred, average="macro"), 4))
