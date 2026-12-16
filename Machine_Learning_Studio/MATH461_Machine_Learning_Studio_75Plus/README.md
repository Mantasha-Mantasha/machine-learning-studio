# MATH 461 Machine Learning Studio

A responsive React + Vite educational website for the CASPAM / Bahauddin Zakariya University MATH 461 competition. It preserves the agreed identity and visual direction: Mantasha, CASPAM / BZU Multan, navy–teal–sage–white palette, mobile navigation, and no roll number, semester label, or dark/light toggle.

## What is included

- **19 required curriculum topics**, with what / why / how / where / when, mathematical foundations, formulas, worked examples, Python / Scikit-learn examples, strengths, limitations and evaluation guidance. GMM and KDE are omitted as instructed.
- **Mathematics foundation module** with worked examples for Euclidean distance, Bayes' theorem, standardization, squared error, cross-entropy, Gini impurity, PCA eigenvectors and the k-means objective.
- **Algorithm Bench (new):** actual browser-side training and held-out evaluation of k-NN, regularized logistic regression (gradient descent), Gaussian Naive Bayes and a Gini-based decision stump. It reports accuracy, precision, recall, F1 and confusion counts. The generated dataset is fixed-seed and the split is stratified.
- 10 interactive 2D Plotly panels and 5 rotatable 3D teaching visualizations. Some 2D/3D panels are explicitly conceptual, not fitted models.
- 8 step-through algorithm walkthroughs and 10 parameter-driven what-if teaching scenarios.
- 5 functional browser artifacts: CSV explorer, standardization calculator, OLS prediction calculator, confusion-matrix metrics calculator and inventory reorder calculator.
- 10 **standalone** Python scripts. They use built-in Scikit-learn datasets and do not depend on undefined `X` / `y` variables.
- A reproducible model-comparison notebook using Iris, Wine and Breast Cancer datasets, with a stratified hold-out split, pipelines, cross-validation and task-appropriate metrics.
- `EXPERIMENT_NOTES.md` records the tested Python script outputs and explains their limitations.
- An FMCG demand-forecasting and replenishment notebook, with an included clearly synthetic CSV so the workflow can be executed immediately; it includes a held-out inventory-policy simulation comparing lag-1 and Random Forest forecasts on one selected store-product series. The user's GitHub repository and Streamlit dashboard links are also included.
- 30 assessment questions with answer explanations.

## Validation performed for this build

- `npm test`: 4 browser-algorithm unit tests pass (deterministic data, stratified split, hand-checked metric calculation, and four-model held-out evaluation).
- All 10 Python example scripts were executed successfully in the build environment.
- `notebooks/model_comparison_experiments.ipynb` was executed successfully with all three built-in datasets.
- JSX was syntax-transpiled for parsing and produced no JSX parse diagnostics.
- A full Vite production build was **not** completed because dependency installation timed out in the build environment. You must run `npm install` and `npm run build` locally before deployment.

## Academic transparency and limitations

- The Algorithm Bench is a real implementation, but its synthetic dataset is designed for instruction. Do not present its scores as evidence of real-world model quality.
- The notebook model comparisons use public built-in teaching datasets. Results depend on the fixed split, estimator settings and library versions; rerun the notebook and retain the generated outputs for viva evidence.
- The 2D SVM / PCA / tree / forest panels and 3D surfaces are teaching diagrams, not all fitted algorithms. The eight walkthroughs are explanatory step sequences, not video recordings of model execution.
- The ten what-if panels are transparent teaching calculations, not forecasts from an operational data source.
- The FMCG notebook is a template: map the actual CSV columns, verify data provenance, use chronological validation, compare against a baseline, and calculate business KPIs before claiming measured business value. No financial impact is claimed by this website.
- The browser application runs JavaScript algorithms. Python scripts and notebooks run in local Python / Jupyter / Colab; a normal static Vercel deployment does not execute Python code.

## Run locally

1. Install Node.js LTS.
2. Extract the project and open its folder in VS Code.
3. Run `npm install`.
4. Run `npm test` to execute the JavaScript algorithm tests.
5. Run `npm run dev` and open the local URL printed by Vite (usually `http://localhost:5173`).
6. Run `npm run build` before deploying.

## Run Python examples and notebooks

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r python/requirements.txt
jupyter lab
```

The 10 scripts are in `python/examples/`. The notebooks are in `notebooks/`. The FMCG notebook initially reads `../sample_data/fmcg_demo_synthetic.csv` (relative to the notebook folder); replace this path and column names with your actual project CSV before making project claims.

## Deploy after local validation

Push the project folder to GitHub and import it into Vercel. Select the Vite framework preset, build command `npm run build`, and output directory `dist`.

## Before competition submission

- Capture screenshots / a short recording of the Algorithm Bench and each interactive lab.
- Run the model-comparison notebook and retain outputs; explain the train/test split and metrics in the viva.
- Adapt and run the FMCG notebook on the actual project data. Confirm the schema, source and repository provenance.
- Add dataset source attribution and references to the presentation.
- Test the site on a phone and laptop, including chart resizing and CSV upload.
- Explain clearly which components are fitted algorithms, which are mathematical teaching visuals, and which are templates.
