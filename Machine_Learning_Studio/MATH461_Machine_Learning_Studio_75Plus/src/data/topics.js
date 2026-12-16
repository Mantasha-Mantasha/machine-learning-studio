export const topics = [
  {
    id:"intro", group:"Foundations", title:"Introduction to Machine Learning",
    definition:"Machine learning (ML) is a field of artificial intelligence in which algorithms learn patterns from data to make predictions, decisions or useful representations without being explicitly programmed with every rule.",
    what:"A way to infer patterns from examples and use those patterns on unseen observations.",
    why:"ML is useful when rules are difficult to write manually, relationships are complex, or decisions must adapt as new data arrives.",
    how:"A typical workflow defines a task, collects representative data, prepares features and targets, selects a model, trains it, validates it, tests it on held-out data and monitors it after deployment.",
    where:"Healthcare triage support, fraud detection, demand forecasting, recommendation systems, quality control and image recognition.",
    when:"Use ML when sufficient relevant data exists and the task has measurable outcomes. Prefer simpler rules when the problem is stable, transparent and easy to specify.",
    math:"Learning can be expressed as choosing parameters θ that minimize expected loss: θ* = argminθ E[L(fθ(X), Y)]. The empirical version replaces the expectation with an average over the training sample.",
    formula:"θ* = arg minθ (1/n) Σᵢ L(fθ(xᵢ), yᵢ)",
    example:"Suppose a model predicts whether an email is spam. Training examples contain word-frequency features and labels. The algorithm learns associations from the training examples, then predicts a label for a new email it has not seen.",
    code:`from sklearn.model_selection import train_test_split\nfrom sklearn.metrics import accuracy_score\nfrom sklearn.linear_model import LogisticRegression\n\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=0.2, random_state=42, stratify=y\n)\nmodel = LogisticRegression(max_iter=1000)\nmodel.fit(X_train, y_train)\npredictions = model.predict(X_test)\nprint("Test accuracy:", accuracy_score(y_test, predictions))`,
    strengths:["Can model complex relationships","Can improve with relevant new data","Supports prediction at scale"],
    limitations:["Needs representative data","Can reproduce data bias","May overfit or drift after deployment"],
    metrics:"Choose metrics according to the task: MAE/RMSE for regression; precision, recall, F1 and ROC-AUC for classification; silhouette score for clustering."
  },
  {
    id:"math", group:"Foundations", title:"Mathematical Foundations",
    definition:"Machine learning relies on linear algebra, calculus, probability, statistics and optimization to represent data, define uncertainty, construct models and learn parameters.",
    what:"The mathematical language used to describe data, models and learning.",
    why:"Mathematics explains why an algorithm works, what it optimizes and when its assumptions may fail.",
    how:"Represent observations as vectors or matrices, define a model, specify a loss function, and use analytical or numerical optimization to estimate parameters.",
    where:"Every ML method uses some combination of these foundations, from linear regression to neural networks and dimensionality reduction.",
    when:"Use linear algebra for representation, calculus for gradients, probability for uncertainty, statistics for inference and optimization for parameter estimation.",
    math:"For a differentiable objective J(θ), gradient descent updates parameters in the direction of steepest local decrease.",
    formula:"θₜ₊₁ = θₜ − α∇J(θₜ)",
    example:"If J(θ) = (θ − 3)², then J'(θ) = 2(θ − 3). Starting at θ=0 with α=0.1 gives θ₁ = 0 − 0.1(−6) = 0.6.",
    code:`import numpy as np\n\ndef gradient_descent(theta, learning_rate, steps):\n    history = []\n    for _ in range(steps):\n        gradient = 2 * (theta - 3)  # derivative of (theta - 3)^2\n        theta -= learning_rate * gradient\n        history.append(theta)\n    return theta, history\n\nbest_theta, history = gradient_descent(0.0, 0.1, 30)\nprint(best_theta)`,
    strengths:["Makes assumptions explicit","Provides interpretable derivations","Supports principled optimization"],
    limitations:["Real objectives may be non-convex","Mathematical assumptions may not fit data","Numerical optimization can be sensitive to scale"],
    metrics:"Inspect objective values, convergence, gradient norms and task-specific validation metrics."
  },
  {
    id:"data", group:"Foundations", title:"Data Representation",
    definition:"Data representation is the process of encoding observations and their attributes in a mathematical form that an algorithm can process.",
    what:"Rows represent observations and columns represent variables or features; a target column may contain the value to predict.",
    why:"The representation determines what information the algorithm can learn and how it interprets distances, categories and missing values.",
    how:"Identify observations, features, targets, data types, units, categorical levels and the structure of the dataset.",
    where:"Tabular business records, text, images, audio, time series, graphs and sensor streams.",
    when:"Before model selection and whenever data sources or measurement definitions change.",
    math:"A tabular dataset with n observations and p features is often represented by X ∈ Rⁿˣᵖ and a target vector y ∈ Rⁿ (or a categorical label vector).",
    formula:"X = [xᵢⱼ] ∈ ℝⁿˣᵖ,   y = (y₁,…,yₙ)ᵀ",
    example:"A small retail dataset might have columns store, product, price, promotion and units_sold. Each row is one store-product-day record; units_sold may be the target.",
    code:`import pandas as pd\n\ndf = pd.read_csv("retail.csv")\nprint(df.shape)          # rows and columns\nprint(df.dtypes)         # data types\nprint(df.head())         # sample observations\nprint(df.describe(include="all"))`,
    strengths:["Makes information explicit","Enables systematic preprocessing","Supports reproducible analysis"],
    limitations:["Poor definitions create misleading features","Identifiers can be mistaken for useful predictors","Different units can distort distance-based methods"],
    metrics:"Check shape, data types, missingness, unique values, ranges, class balance and target leakage."
  },
  {
    id:"sklearn", group:"Data Science", title:"Scikit-learn",
    definition:"Scikit-learn is an open-source Python library that provides consistent tools for preprocessing, supervised learning, unsupervised learning, model selection and evaluation.",
    what:"A practical toolkit for building classical machine learning workflows in Python.",
    why:"It reduces repetitive implementation work and provides well-tested estimators and evaluation utilities.",
    how:"Use fit to learn from training data, predict or transform to apply the learned model, and pipelines to keep preprocessing inside cross-validation.",
    where:"Education, research prototypes, tabular data science and production systems where its algorithms fit.",
    when:"Use it for classical ML tasks; consider specialized libraries for deep learning, distributed computing or unsupported algorithms.",
    math:"The mathematical method depends on the estimator. Scikit-learn standardizes the interface, not the underlying objective.",
    formula:"estimator.fit(X_train, y_train)  →  estimator.predict(X_test)",
    example:"A Pipeline can standardize numeric features and fit logistic regression. Fitting the pipeline on training data avoids using test-set statistics during preprocessing.",
    code:`from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\n\nmodel = make_pipeline(\n    StandardScaler(),\n    LogisticRegression(max_iter=1000)\n)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)`,
    strengths:["Consistent estimator API","Many algorithms and utilities","Pipelines and model selection support"],
    limitations:["Not every model is available","Large deep-learning tasks need other tools","Correct experimental design remains the user's responsibility"],
    metrics:"Use cross-validation and task-appropriate metrics; compare estimators on the same data split."
  },
  {
    id:"acquisition", group:"Data Science", title:"Data Acquisition and Web Scraping",
    definition:"Data acquisition is the systematic collection of relevant data from files, databases, APIs, sensors or websites. Web scraping extracts permitted information from web pages.",
    what:"The process of obtaining observations for analysis and modelling.",
    why:"Models are only as useful as the relevance, quality, coverage and legality of the data used to train them.",
    how:"Define the target population, identify a source, check terms and permissions, collect records, preserve provenance and validate the resulting dataset.",
    where:"Open-data portals, organizational databases, public APIs, research repositories and websites that permit automated access.",
    when:"Use scraping only when an API or downloadable dataset is unavailable and the site's terms and applicable law allow collection.",
    math:"Sampling determines which population distribution is observed. If sample inclusion probabilities differ, the collected sample may be biased relative to the target population.",
    formula:"Observed sample distribution Pₛ(X,Y) may differ from target Pₜ(X,Y)",
    example:"A public product catalogue may be collected to study price changes. Record collection date, product identifier, price, source URL and any missing records.",
    code:`import requests\nfrom bs4 import BeautifulSoup\n\nurl = "https://example.org/public-catalogue"\nresponse = requests.get(url, timeout=20)\nresponse.raise_for_status()\nsoup = BeautifulSoup(response.text, "html.parser")\nfor item in soup.select(".product"):\n    print(item.get_text(" ", strip=True))`,
    strengths:["Can create task-specific datasets","APIs can provide structured and timely data","Records can be reproducibly sourced"],
    limitations:["Terms, copyright and privacy restrictions apply","Web layouts change","Sampling and coverage bias can be substantial"],
    metrics:"Track coverage, collection failures, duplicate rate, freshness, provenance and representativeness."
  },
  {
    id:"preprocessing", group:"Data Science", title:"Data Wrangling and Preprocessing",
    definition:"Data preprocessing transforms raw data into a consistent, usable form by addressing missing values, duplicates, inconsistent types, outliers and scale differences.",
    what:"The quality-control and transformation stage before model fitting.",
    why:"Many algorithms cannot handle raw inconsistencies and can be distorted by missingness, outliers or incompatible scales.",
    how:"Profile data, split train/test, fit imputation and scaling on training data, encode categories, and apply the fitted transformations to validation and test data.",
    where:"Almost every real-world ML workflow.",
    when:"After acquisition and before training; repeat the checks when data pipelines change.",
    math:"Standardization uses training-set mean μ and standard deviation σ: z=(x−μ)/σ. The values μ and σ must be learned only from training data.",
    formula:"zᵢⱼ = (xᵢⱼ − μⱼ) / σⱼ",
    example:"For training values 2, 4 and 6, mean μ=4 and population standard deviation σ≈1.633. The standardized value for 6 is about 1.225.",
    code:`from sklearn.compose import ColumnTransformer\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.preprocessing import StandardScaler, OneHotEncoder\nfrom sklearn.pipeline import Pipeline\n\nnumeric = Pipeline([("imputer", SimpleImputer(strategy="median")),\n                    ("scale", StandardScaler())])\npreprocess = ColumnTransformer([\n    ("num", numeric, numeric_columns),\n    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)\n])`,
    strengths:["Improves data consistency","Makes preprocessing reproducible","Pipelines reduce leakage risk"],
    limitations:["Imputation can hide meaningful missingness","Outlier removal can discard valid rare events","Incorrect transformations introduce bias"],
    metrics:"Compare missingness, ranges and distributions before/after; validate the complete pipeline on held-out data."
  },
  {
    id:"features", group:"Data Science", title:"Feature Engineering",
    definition:"Feature engineering creates, transforms or selects input variables so that useful structure becomes easier for a model to learn.",
    what:"Converting raw variables into informative predictors.",
    why:"Domain-informed features can improve signal, interpretability and model performance.",
    how:"Use domain knowledge, aggregation, date decomposition, ratios, interaction terms, transformations and feature selection.",
    where:"Retail demand, finance, healthcare, manufacturing, text and time-series prediction.",
    when:"When raw inputs do not express the underlying relationship clearly; create features using only information available at prediction time.",
    math:"An engineered feature is a transformation φ(X). A model then learns f(φ(X)); the transformation must not use future information.",
    formula:"X' = φ(X),   ŷ = fθ(φ(X))",
    example:"From daily sales, create a seven-day lag average. For forecasting date t, use sales only up to t−1; using sales from t or later would leak the answer.",
    code:`import pandas as pd\n\ndf = df.sort_values(["store", "product", "date"])\ngroup = df.groupby(["store", "product"])["units_sold"]\ndf["lag_1"] = group.shift(1)\ndf["rolling_mean_7"] = group.transform(\n    lambda s: s.shift(1).rolling(7, min_periods=3).mean()\n)`,
    strengths:["Can inject domain knowledge","Can simplify nonlinear relationships","May improve predictive signal"],
    limitations:["Can create leakage","Too many features increase complexity","Features may become stale as processes change"],
    metrics:"Use ablation tests and validation performance; inspect stability and feature availability."
  },
  {
    id:"training-validation", group:"Data Science", title:"Model Training and Validation",
    definition:"Model training estimates parameters from training observations, while validation supports model and hyperparameter selection before a final evaluation on untouched test data.",
    what:"A disciplined experimental workflow for learning patterns and estimating how well a model generalizes to unseen observations.",
    why:"A model can memorize training data. Separating fitting, model selection and final evaluation helps detect overfitting and reduces optimistic performance estimates.",
    how:"Define the prediction task and metric; split data before fitting transformations; train candidate models; tune hyperparameters using validation data or cross-validation; select a final pipeline; evaluate once on a held-out test set. For time series, split chronologically.",
    where:"Every supervised ML project, from medical classification and fraud detection to retail demand forecasting.",
    when:"Before comparing models and whenever a model or feature pipeline is changed. Use stratification for classification where appropriate and group/time-aware splitting when observations are dependent.",
    math:"For a loss L, empirical risk is R̂(θ)=n⁻¹ΣᵢL(fθ(xᵢ),yᵢ). Training minimizes training risk; validation estimates model-selection performance; the test set estimates final generalization after decisions are complete.",
    formula:"Train: minθ R̂train(θ)  |  Select: argminλ CV(λ)  |  Report: Metric(ytest, f̂(Xtest))",
    example:"With 1,000 independent labelled records, a 70/15/15 split gives 700 training, 150 validation and 150 test records. Fit the scaler and model on the 700 training records only; choose hyperparameters using validation; report final metrics on the untouched 150 test records.",
    code:`from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
pipe = make_pipeline(StandardScaler(), SVC())
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(pipe, {"svc__C": [0.1, 1, 10], "svc__kernel": ["linear", "rbf"]}, cv=cv, scoring="f1_macro")
search.fit(X_train, y_train)
print("Best parameters:", search.best_params_)
print(classification_report(y_test, search.predict(X_test)))`,
    strengths:["Makes generalization assessment more credible","Supports fair model comparison","Cross-validation reduces dependence on one validation split"],
    limitations:["Small datasets produce uncertain estimates","Repeated test-set tuning leaks information","Random splits are inappropriate for time-ordered or grouped data"],
    metrics:"Choose metrics for the task and class balance. Report the held-out metric, class-wise precision/recall where relevant, confusion matrix, split strategy, random seed and cross-validation design. Compare against a simple baseline."
  },
  {
    id:"knn", group:"Supervised Learning", title:"k-Nearest Neighbors (kNN)",
    definition:"kNN is a supervised, instance-based algorithm that predicts a new observation using the labels or values of its k closest training observations.",
    what:"A local method based on similarity or distance.",
    why:"It is simple, intuitive and can model nonlinear decision boundaries without fitting a global parametric equation.",
    how:"Choose k and a distance metric, scale features when appropriate, find the k closest training points, then vote (classification) or average (regression).",
    where:"Small-to-medium datasets, similarity search, pattern recognition and educational demonstrations.",
    when:"When a meaningful distance measure exists and prediction-time search is affordable. It is less suitable for very high-dimensional or very large datasets.",
    math:"Euclidean distance between x and z is d(x,z)=√Σⱼ(xⱼ−zⱼ)². Classification uses the most frequent class among the k neighbors.",
    formula:"d(x,z)=√(Σⱼ₌₁ᵖ(xⱼ−zⱼ)²)",
    example:"For a query point, suppose its three nearest labels are A, A and B. With k=3, majority voting predicts A.",
    code:`from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.neighbors import KNeighborsClassifier\n\nmodel = make_pipeline(StandardScaler(),\n                      KNeighborsClassifier(n_neighbors=5))\nmodel.fit(X_train, y_train)\npred = model.predict(X_test)`,
    strengths:["Easy to understand","Flexible nonlinear boundaries","Little training computation"],
    limitations:["Prediction can be slow","Sensitive to feature scaling and distance choice","High-dimensional distance can be uninformative"],
    metrics:"Classification: accuracy, precision, recall, F1. Regression: MAE, RMSE and R². Tune k using training-only cross-validation."
  },
  {
    id:"naive-bayes", group:"Supervised Learning", title:"Naive Bayes",
    definition:"Naive Bayes is a family of probabilistic classifiers based on Bayes' theorem and a conditional-independence assumption between features given the class.",
    what:"A probability-based classifier that estimates class probabilities.",
    why:"It is fast, works well for many text tasks and can be effective with relatively small training sets.",
    how:"Estimate class priors and feature likelihoods from training data, combine them using Bayes' theorem, and select the class with the largest posterior probability.",
    where:"Spam filtering, document categorization, sentiment baselines and some medical decision-support tasks.",
    when:"When a fast probabilistic baseline is useful and the independence approximation is acceptable.",
    math:"P(C|x) ∝ P(C)∏ⱼP(xⱼ|C). The omitted denominator P(x) is common across classes.",
    formula:"P(C|x₁,…,xₚ) ∝ P(C) ∏ⱼ P(xⱼ|C)",
    example:"If P(spam)=0.4, P(word|spam)=0.8 and P(word|not spam)=0.1, a single-word likelihood contribution strongly favors spam; real models combine many features and normalize.",
    code:`from sklearn.naive_bayes import GaussianNB\n\nmodel = GaussianNB()\nmodel.fit(X_train, y_train)\nclass_prediction = model.predict(X_test)\nclass_probabilities = model.predict_proba(X_test)`,
    strengths:["Fast training and prediction","Naturally provides probabilities","Often strong for sparse text baselines"],
    limitations:["Conditional independence is often unrealistic","Probability calibration may be poor","Zero counts require smoothing in discrete variants"],
    metrics:"Use precision, recall, F1, confusion matrix and probability calibration where probabilities inform decisions."
  },
  {
    id:"linear-regression", group:"Supervised Learning", title:"Linear Regression",
    definition:"Linear regression models a continuous response as a linear combination of input features and estimates coefficients by minimizing a loss, commonly squared error.",
    what:"A model for predicting numerical quantities.",
    why:"It provides a strong interpretable baseline and quantifies linear associations under its assumptions.",
    how:"Represent the relationship with coefficients, fit them on training data, predict values and examine residuals.",
    where:"Price estimation, sales analysis, demand baselines and trend modelling.",
    when:"When a linear approximation is reasonable and interpretability matters; examine nonlinear patterns and residual assumptions.",
    math:"For one feature, ŷ=β₀+β₁x. Ordinary least squares minimizes Σᵢ(yᵢ−ŷᵢ)².",
    formula:"J(β₀,β₁)=Σᵢ[yᵢ−(β₀+β₁xᵢ)]²",
    example:"For (1,2),(2,4),(3,6), the line ŷ=2x has zero training residual for all three points. At x=4, prediction is 8.",
    code:`from sklearn.linear_model import LinearRegression\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n\nmodel = LinearRegression()\nmodel.fit(X_train, y_train)\npred = model.predict(X_test)\nprint("MAE", mean_absolute_error(y_test, pred))\nprint("RMSE", mean_squared_error(y_test, pred) ** 0.5)\nprint("R2", r2_score(y_test, pred))`,
    strengths:["Interpretable coefficients","Fast and easy baseline","Well-understood theory"],
    limitations:["Linear form may underfit nonlinear patterns","Outliers can strongly affect squared error","Correlated predictors complicate coefficient interpretation"],
    metrics:"MAE, MSE, RMSE, R² and residual plots; use a held-out test set."
  },
  {
    id:"logistic-regression", group:"Supervised Learning", title:"Logistic Regression",
    definition:"Logistic regression is a supervised classification algorithm that models class probability using a logistic (sigmoid) transformation of a linear predictor.",
    what:"Estimates the probability of a binary outcome and assigns a class using a threshold.",
    why:"It is efficient, interpretable and provides a probabilistic baseline for classification.",
    how:"Compute a linear score z=β₀+βᵀx, convert it to probability with the sigmoid function, and estimate coefficients by minimizing log loss.",
    where:"Churn prediction, credit-risk screening, disease classification and response modelling.",
    when:"For binary classification with a reasonably linear log-odds relationship; extensions support multiclass tasks.",
    math:"σ(z)=1/(1+e⁻ᶻ). Binary cross-entropy penalizes confident incorrect probabilities.",
    formula:"P(Y=1|x)=σ(β₀+βᵀx)=1/(1+e⁻ᶻ)",
    example:"If z=0, then σ(0)=0.5. If z=ln(3), probability is 3/4=0.75. A threshold of 0.5 would classify the latter as positive.",
    code:`from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\n\nmodel = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))\nmodel.fit(X_train, y_train)\nprobabilities = model.predict_proba(X_test)[:, 1]\npredictions = model.predict(X_test)`,
    strengths:["Probabilistic output","Interpretable coefficients","Efficient and regularizable"],
    limitations:["Linear decision boundary in feature space","Threshold choice affects precision and recall","Sensitive to severe multicollinearity"],
    metrics:"Confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC and calibration."
  },
  {
    id:"svm", group:"Supervised Learning", title:"Support Vector Machines",
    definition:"A support vector machine (SVM) finds a decision boundary that maximizes the margin between classes; kernels allow nonlinear boundaries.",
    what:"A margin-based classifier or regressor.",
    why:"It can perform well in high-dimensional spaces and can represent nonlinear decision boundaries using kernels.",
    how:"Fit a separating hyperplane, penalize margin violations using C, and optionally use a kernel to represent nonlinear similarity.",
    where:"Text classification, bioinformatics, image features and medium-sized structured datasets.",
    when:"When margin-based separation is useful and data size permits; scaling is important.",
    math:"A linear decision boundary is wᵀx+b=0. The geometric margin is related to 2/||w||; soft-margin SVM balances margin size and hinge loss.",
    formula:"min(w,b) ½||w||² + CΣᵢ max(0,1−yᵢ(wᵀxᵢ+b))",
    example:"For a correctly classified point with y=+1 and score wᵀx+b=1.8, hinge loss max(0,1−1.8)=0. A point with score 0.4 has loss 0.6.",
    code:`from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.svm import SVC\n\nmodel = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))\nmodel.fit(X_train, y_train)\npred = model.predict(X_test)`,
    strengths:["Effective in high-dimensional feature spaces","Kernel trick supports nonlinear boundaries","Uses support vectors to define the boundary"],
    limitations:["Parameter and kernel selection can be difficult","Probability estimates require extra calibration","Can be expensive on large datasets"],
    metrics:"Accuracy, precision, recall, F1, ROC-AUC; tune C and kernel parameters using cross-validation."
  },
  {
    id:"decision-trees", group:"Supervised Learning", title:"Decision Trees",
    definition:"A decision tree recursively partitions feature space using feature-based rules, producing predictions at terminal leaves.",
    what:"A rule-based model for classification or regression.",
    why:"It captures nonlinear relationships and interactions and can be explained as a sequence of decisions.",
    how:"At each node, evaluate candidate splits, choose a split that improves impurity or loss, and repeat until stopping conditions are met.",
    where:"Risk scoring, customer segmentation, quality control and interpretable tabular prediction.",
    when:"When nonlinear rules and interpretability are useful; control depth to reduce overfitting.",
    math:"Gini impurity for class proportions pₖ is G=1−Σₖpₖ². A split is useful when it reduces weighted child impurity.",
    formula:"Gini(S)=1−Σₖ pₖ²",
    example:"A node with class proportions 0.5 and 0.5 has Gini=1−0.25−0.25=0.5. A pure node has Gini=0.",
    code:`from sklearn.tree import DecisionTreeClassifier, plot_tree\n\nmodel = DecisionTreeClassifier(max_depth=4, random_state=42)\nmodel.fit(X_train, y_train)\npred = model.predict(X_test)\n# In a notebook: plot_tree(model, feature_names=feature_names)`,
    strengths:["Readable rule structure","Captures nonlinearities and interactions","Little feature scaling required"],
    limitations:["Can overfit without constraints","Small data changes can alter the tree","Single trees may be less accurate than ensembles"],
    metrics:"Classification metrics or regression metrics; compare depths using cross-validation and inspect tree complexity."
  },
  {
    id:"random-forests", group:"Supervised Learning", title:"Random Forests",
    definition:"A random forest is an ensemble of decision trees trained on bootstrap samples with random feature subsets; predictions are aggregated across trees.",
    what:"A bagging-based ensemble that combines many diverse trees.",
    why:"Averaging reduces variance and often improves generalization compared with a single unstable tree.",
    how:"Train trees on bootstrap samples, consider a random subset of features at each split, and aggregate class votes or numerical predictions.",
    where:"Tabular classification and regression, feature ranking and robust baselines.",
    when:"When predictive performance is important and a less compact model is acceptable.",
    math:"For regression, the forest prediction is the average of B tree predictions: f̂(x)=B⁻¹ΣᵦTᵦ(x).",
    formula:"f̂_RF(x) = (1/B) Σᵦ₌₁ᴮ Tᵦ(x)",
    example:"If three trees predict 10, 12 and 14 units, the regression forest average is (10+12+14)/3=12.",
    code:`from sklearn.ensemble import RandomForestRegressor\n\nmodel = RandomForestRegressor(\n    n_estimators=200, max_depth=None,\n    min_samples_leaf=2, random_state=42, n_jobs=-1\n)\nmodel.fit(X_train, y_train)\npred = model.predict(X_test)`,
    strengths:["Often strong on tabular data","Captures nonlinear interactions","Less sensitive to scaling"],
    limitations:["Less interpretable than a small tree","Can be memory-intensive","Impurity feature importance can be biased"],
    metrics:"Use held-out MAE/RMSE/R² or classification metrics; compare with a simple baseline."
  },
  {
    id:"pca", group:"Dimensionality Reduction", title:"Principal Component Analysis (PCA)",
    definition:"PCA is a linear dimensionality-reduction method that transforms correlated features into orthogonal principal components ordered by explained variance.",
    what:"A way to summarize high-dimensional numerical data using fewer dimensions.",
    why:"It can support visualization, compression, noise reduction and mitigation of multicollinearity.",
    how:"Center (and often scale) features, compute covariance or singular value decomposition, sort components by variance and project observations onto selected components.",
    where:"Exploratory data analysis, image compression, visualization and preprocessing.",
    when:"When linear combinations capture useful variation; PCA is unsupervised and does not necessarily preserve information relevant to a target.",
    math:"For centered X, covariance S=XᵀX/(n−1). Eigenvectors of S define principal directions; the largest eigenvalues correspond to the most variance.",
    formula:"S vⱼ = λⱼ vⱼ,   Z = X Vₖ",
    example:"If eigenvalues are 4 and 1, total variance is 5. The first component explains 4/5=80% of the variance.",
    code:`from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.decomposition import PCA\n\npca = make_pipeline(StandardScaler(), PCA(n_components=2))\nX_2d = pca.fit_transform(X_train)\nprint("Explained variance:", pca[-1].explained_variance_ratio_)`,
    strengths:["Reduces dimensionality","Creates uncorrelated components","Supports 2D/3D exploration"],
    limitations:["Components may be hard to interpret","Only captures linear directions","High variance is not always predictive signal"],
    metrics:"Explained variance ratio, reconstruction error and downstream validation performance."
  },
  {
    id:"manifold", group:"Dimensionality Reduction", title:"Manifold Learning (MDS, Isomap and LLE)",
    definition:"Manifold learning is a family of nonlinear dimensionality-reduction methods that seeks low-dimensional representations preserving selected global or local relationships in data. This topic covers Multidimensional Scaling (MDS), Isomap and Locally Linear Embedding (LLE).",
    what:"MDS preserves pairwise dissimilarities; Isomap approximates geodesic distances along a neighborhood graph; LLE preserves local linear reconstruction weights.",
    why:"Linear methods such as PCA may not capture curved data structure. Manifold methods can reveal nonlinear organization for exploration and visualization.",
    how:"MDS minimizes a stress function between original dissimilarities and embedded distances. Isomap builds a k-nearest-neighbor graph, estimates shortest-path distances, then applies an MDS-like embedding. LLE computes local reconstruction weights and finds coordinates preserving those weights.",
    where:"Exploratory visualization of scientific measurements, motion and shape data, perceptual similarity studies and nonlinear high-dimensional datasets.",
    when:"Use when local neighborhoods or pairwise dissimilarities are meaningful and the data plausibly lie near a lower-dimensional structure. Check graph connectivity, neighborhood size, noise sensitivity and stability.",
    math:"MDS minimizes stress Σᵢ<ⱼ wᵢⱼ(dᵢⱼ(Z)−δᵢⱼ)². Isomap replaces direct distances with graph shortest paths dG(i,j). LLE first finds weights minimizing Σᵢ||xᵢ−Σⱼwᵢⱼxⱼ||² subject to weights summing to one, then minimizes the corresponding low-dimensional reconstruction objective.",
    formula:"MDS: Stress(Z)=Σᵢ<ⱼ wᵢⱼ(dᵢⱼ(Z)−δᵢⱼ)²  |  Isomap: dG(i,j)  |  LLE: minY Σᵢ||yᵢ−Σⱼwᵢⱼyⱼ||²",
    example:"MDS: an original dissimilarity of 5 represented by an embedded distance of 4.5 has mismatch 0.5. Isomap: two points on opposite sides of a rolled sheet may be close in ambient Euclidean distance but far along the sheet. LLE: if a point is reconstructed from two neighbors with weights 0.25 and 0.75, LLE tries to preserve that local relationship in the embedding.",
    code:`from sklearn.preprocessing import StandardScaler
from sklearn.manifold import MDS, Isomap, LocallyLinearEmbedding

X_scaled = StandardScaler().fit_transform(X)
mds = MDS(n_components=2, random_state=42, normalized_stress="auto")
isomap = Isomap(n_neighbors=8, n_components=2)
lle = LocallyLinearEmbedding(n_neighbors=8, n_components=2, random_state=42)
Z_mds = mds.fit_transform(X_scaled)
Z_isomap = isomap.fit_transform(X_scaled)
Z_lle = lle.fit_transform(X_scaled)
print(Z_mds.shape, Z_isomap.shape, Z_lle.shape)`,
    strengths:["Can reveal nonlinear structure missed by PCA","MDS accepts pairwise dissimilarities","Isomap models graph-geodesic distances","LLE preserves local reconstruction relationships"],
    limitations:["Sensitive to neighborhood size and noise","MDS optimization may depend on initialization","Isomap can fail with disconnected neighborhood graphs","Global distances may not be preserved by LLE"],
    metrics:"Use stress for MDS, neighborhood preservation / trustworthiness for manifold embeddings, reconstruction behavior for LLE, and stability across parameter settings. Treat visual clusters as exploratory rather than ground truth."
  },
  {
    id:"kmeans", group:"Unsupervised Learning", title:"k-Means Clustering",
    definition:"k-means is an unsupervised clustering algorithm that partitions observations into k groups by minimizing the within-cluster sum of squared distances to cluster centroids.",
    what:"Groups observations by similarity without requiring known class labels.",
    why:"It provides a simple and scalable way to discover compact clusters.",
    how:"Initialize k centroids, assign each point to its nearest centroid, recompute centroids as cluster means and repeat until convergence.",
    where:"Customer segmentation, product grouping, image compression and exploratory analysis.",
    when:"When clusters are reasonably compact and distance is meaningful; standardize features when scales differ.",
    math:"The objective is Σᵢ minₖ ||xᵢ−μₖ||², where μₖ is the centroid of cluster k.",
    formula:"J = Σᵢ₌₁ⁿ Σₖ₌₁ᴷ rᵢₖ ||xᵢ−μₖ||²",
    example:"For one-dimensional points 1, 2, 8, 9 and k=2, a natural partition is {1,2} and {8,9}, with centroids 1.5 and 8.5.",
    code:`from sklearn.cluster import KMeans\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\n\nmodel = make_pipeline(StandardScaler(),\n    KMeans(n_clusters=3, n_init=10, random_state=42))\nlabels = model.fit_predict(X)`,
    strengths:["Simple and relatively fast","Scales to many observations","Centroids are easy to summarize"],
    limitations:["Must choose k","Sensitive to initialization and outliers","Prefers roughly spherical clusters"],
    metrics:"Inertia, silhouette score, cluster sizes and domain usefulness; do not interpret clusters as ground-truth classes."
  },
  {
    id:"face", group:"Computer Vision", title:"Face Detection Pipeline",
    definition:"Face detection is a computer-vision task that locates regions in an image likely to contain human faces; it is distinct from identifying whose face is present.",
    what:"Finds face bounding boxes rather than assigning a person's identity.",
    why:"It supports image organization, camera framing, accessibility features and visual analysis.",
    how:"Acquire an image, preprocess it, run a detector, apply confidence thresholds and non-maximum suppression, then return bounding boxes for review.",
    where:"Photo organization, camera autofocus, human-computer interaction and research prototypes.",
    when:"Use a suitable detector with consent and privacy safeguards; evaluate across lighting, pose, age and skin-tone variation.",
    math:"A detector may score candidate boxes. Non-maximum suppression keeps high-scoring boxes while removing highly overlapping duplicates using intersection-over-union (IoU).",
    formula:"IoU(A,B)= area(A∩B) / area(A∪B)",
    example:"If two boxes overlap by 60 square pixels and their union is 100 square pixels, IoU=0.60. A detector may suppress the lower-scoring box if this exceeds its chosen threshold.",
    code:`# Example using OpenCV's pretrained Haar cascade detector\nimport cv2\n\nimage = cv2.imread("photo.jpg")\ngray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)\ndetector = cv2.CascadeClassifier(\n    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"\n)\nfaces = detector.detectMultiScale(gray, scaleFactor=1.1,\n                                  minNeighbors=5, minSize=(30, 30))\nprint("Detected face regions:", len(faces))`,
    strengths:["Useful for locating face regions","Can operate on images or video frames","Mature pretrained detectors exist"],
    limitations:["Detection errors vary with pose and lighting","Performance can differ across populations","Requires privacy-aware use and careful evaluation"],
    metrics:"Precision, recall, average precision, IoU-based localization quality and subgroup error analysis."
  }
];

export const groups = ["All Topics", "Foundations", "Data Science", "Supervised Learning", "Dimensionality Reduction", "Unsupervised Learning", "Computer Vision"];
