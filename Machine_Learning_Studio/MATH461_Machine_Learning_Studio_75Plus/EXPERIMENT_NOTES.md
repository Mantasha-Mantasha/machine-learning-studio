# Reproducible experiment notes

These results are execution checks for the supplied teaching scripts in the build environment (scikit-learn 1.8.0). They are not promises of future results on other versions, splits or datasets.

## Python script smoke-test observations

| Script | Dataset / experiment | Observed output |
|---|---|---|
| 01 | Wine data inspection | 178 rows × 14 columns (13 predictors + target) |
| 02 | Breast Cancer, logistic pipeline, 25% stratified holdout | Accuracy 0.99 (143 test observations) |
| 03 | Iris, scaled 5-NN, 25% stratified holdout | Accuracy 0.9474 (38 test observations) |
| 04 | Iris, Gaussian Naive Bayes, same split | Accuracy 0.9211 (38 test observations) |
| 05 | Diabetes, linear regression, 25% random holdout | MAE 41.549; RMSE 53.370; R² 0.485 |
| 06 | Breast Cancer, scaled logistic regression | ROC-AUC 0.9977 (143 test observations) |
| 07 | Wine, scaled SVM | Linear accuracy 0.9556 / macro-F1 0.9562; RBF accuracy 0.9778 / macro-F1 0.9765 |
| 08 | Wine, tree vs forest | Tree accuracy 0.9556 / macro-F1 0.9565; forest accuracy 1.0000 / macro-F1 1.0000 |
| 09 | Wine, PCA vs Isomap embedding | Trustworthiness 0.8713 vs 0.8839 (2D embeddings) |
| 10 | Wine, k-means | k=3 silhouette 0.285; ARI against labels 0.897 (external comparison only) |

The perfect forest score on this one small holdout is not evidence of perfect generalization. Use cross-validation and a new held-out dataset for stronger claims.

## Notebook comparison

`notebooks/model_comparison_experiments.ipynb` was executed successfully on the built-in Iris, Wine and Breast Cancer datasets. It reports confusion matrices and classification reports for selected models. Re-run it locally and preserve the output cells as evidence for your presentation.

## Browser Algorithm Bench

The browser bench uses a deterministic 180-row synthetic binary dataset, a stratified 75/25 split, and four models. Unit tests verify repeatability, the split, hand-calculated confusion metrics and held-out output dimensions. The bench's scores are for demonstration only; the data are synthetic and should not be used as a real-world performance claim.


## FMCG replenishment simulation assumptions

The FMCG notebook now includes a held-out-period simulation for one selected store-product series. It compares a lag-1 forecast with a Random Forest forecast using the same fixed lead time, service factor, initial-stock rule, daily review and order-up-to policy. It reports fill rate, lost units, stockout days, average end-of-day inventory and order count. Assumptions are deterministic lead time and lost sales (no backorders). This is simulated decision-support evidence, not actual realized business value. The notebook cannot be reported as a completed result until the user maps the actual CSV columns and executes it on the real project data.

## FMCG notebook smoke test on the included synthetic sample

The end-to-end FMCG notebook was executed on `sample_data/fmcg_demo_synthetic.csv` (1,260 synthetic store-product-day rows across two stores, three products and 210 dates). On its chronological held-out window, the lag-1 baseline produced MAE 8.363, RMSE 10.579 and WAPE 0.226; the Random Forest produced MAE 6.752, RMSE 8.342 and WAPE 0.183. In the illustrative replenishment simulation for the selected store-product series, the lag-1 policy had fill rate 0.976, 36.960 lost units and 2 stockout days, while the Random Forest forecast policy had fill rate 0.945, 83.769 lost units and 3 stockout days under the same stated policy assumptions. This is a useful teaching result: a lower forecast error does not automatically produce a better inventory policy. These are synthetic demonstration outputs, not results from the user's actual FMCG project data and not measured business value.
