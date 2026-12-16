# Sepsis Mortality Prediction: Severity Scores Versus Machine Learning and Deep Learning

Code for the paper submitted to the 2027 IEEE 4th International Student Conference on Digital Generation (Astana, Kazakhstan).

**Authors:** Yernar Bolysbek, Medina Sapabekova, Marya Ryspayeva (Astana IT University)

We compare SOFA and APACHE III with tuned machine-learning and deep-learning models for predicting in-hospital mortality in 23,706 Sepsis-3 ICU stays from MIMIC-IV. On the held-out test set the score baseline reaches an AUROC of 0.806, while the learned models reach 0.876 to 0.901.

## Data

The notebook uses the open dataset released with Zhou et al. (2025), derived from MIMIC-IV v2.2:

> P. Zhou, *Improving sepsis mortality prediction with machine learning* [dataset], version 2. Zenodo, 2025. https://doi.org/10.5281/zenodo.14644757

The data are **not** included in this repository. Download `Supplementary Table 1. APSIII.csv` and `Supplementary Table 2. SOFA.csv` from Zenodo. MIMIC-IV is de-identified and distributed by PhysioNet under its data use agreement; please follow its terms.

## What the notebook does

- Builds the Sepsis-3 cohort from the un-imputed APSIII and SOFA tables and removes identifiers and post-outcome variables (time of death, discharge offsets, length of stay)
- 60/20/20 stratified split (seed 42); all preprocessing fitted on training data only
- Models: score baseline (logistic regression on SOFA and APSIII), logistic regression, random forest, XGBoost, LightGBM, CatBoost, XGBoost + SMOTE, MLP, FT-Transformer and a weighted ensemble
- Hyperparameter tuning with Optuna (TPE sampler, 5-fold CV, median pruning)
- Evaluation: bootstrap 95% CIs, fixed-specificity operating point, NRI/IDI, calibration, decision-curve analysis, SHAP, ablation, transfer from non-sepsis patients and subgroup analysis

## How to run

The notebook is set up for **Kaggle** (GPU T4 x2):

1. Upload the two CSV files as a Kaggle dataset and add it to the notebook via **Add Input**.
2. Set **Accelerator: GPU T4 x2** and **Internet: On**.
3. Run once with `QUICK = True` in the setup cell (about 15 minutes, 2 trials per model) to check the environment.
4. Set `QUICK = False` and use **Save Version → Save & Run All** for the full run (about 1.5–2 hours).

Optuna progress is saved to `/kaggle/working/optuna/`; adding a previous version's output as an input resumes tuning where it stopped. The FT-Transformer runs in a separate Python process to avoid CUDA library conflicts between TensorFlow and PyTorch.

Main libraries: scikit-learn, XGBoost, LightGBM, CatBoost, imbalanced-learn, Optuna, TensorFlow/Keras, PyTorch, SHAP.

## License

MIT
