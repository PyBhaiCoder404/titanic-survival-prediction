# Titanic Survival Prediction

This project uses passenger information to predict the `Survived` column in the Titanic dataset. It includes exploratory data analysis, preprocessing, model comparison, evaluation, a saved model, and a small Streamlit prediction form.

The notebook documents the analysis and model comparison step by step. The Streamlit app loads the saved pipeline and uses it to make predictions from passenger details.

## Project structure

```text
titanic_ml_project/
├── titanic.csv                       # Dataset used by the notebook and training script
├── titanic_survival.ipynb             # Main EDA, training and evaluation notebook
├── titanic_model.py                   # Shared preprocessing and model definitions
├── train_model.py                     # Re-train and save the model from the CSV
├── titanic_survival_model.joblib      # Saved model used by the form
├── app.py                             # Streamlit prediction form
├── requirements.txt                   # Python dependencies
└── README.md
```

## 1. Set up the project

Python 3.11 or newer is recommended. Open a terminal in this folder and run:

```bash
python -m venv .venv
```

Activate the environment:

- **Windows:** `.venv\\Scripts\\activate`
- **macOS / Linux:** `source .venv/bin/activate`

Install the packages:

```bash
pip install -r requirements.txt
```

## 2. Run the notebook

```bash
jupyter notebook titanic_survival.ipynb
```

Run the cells from top to bottom. Keep `titanic.csv` and `titanic_model.py` in the same folder as the notebook. The notebook creates or updates `titanic_survival_model.joblib` near the end.

## 3. Train from the terminal (optional)

The same training and model-selection steps can be run without opening Jupyter:

```bash
python train_model.py
```

The script compares Logistic Regression and Random Forest on a stratified 80/20 hold-out split, selects the model with the higher F1-score (using recall as a tie-breaker), and then fits that selected pipeline on all labelled rows before saving it.

## 4. Start the prediction form

Make sure `titanic_survival_model.joblib` exists, then run:

```bash
streamlit run app.py
```

Streamlit will print a local address to open in your browser. Enter passenger details and select **Predict survival**.

## Feature choices

The target is `Survived` (0 = did not survive, 1 = survived). The model uses:

- `Pclass`: passenger class, which is associated with different survival rates in this dataset.
- `Sex`: survival rates differ substantially between the two recorded categories.
- `Age`: age may capture differences between children and adults; missing values are imputed from the training data.
- `SibSp` and `Parch`: indicate relatives travelling with the passenger. They are also used to create `FamilySize` and `IsAlone`.
- `Fare`: ticket fare may partly reflect accommodation and passenger class.
- `Embarked`: port of embarkation; the two missing values are imputed using the most frequent training value.

`PassengerId` is an identifier rather than a passenger characteristic. `Name` and `Ticket` are high-cardinality text fields and are not used in this first version. `Cabin` is missing for most passengers (687 of 891 rows), so it is left out rather than filling a largely absent field with guesses.

## Preprocessing and evaluation

The train/test split is stratified and uses a fixed random seed so the hold-out evaluation can be reproduced. The preprocessing is inside a scikit-learn pipeline: numeric missing values are filled with the median and scaled; categorical missing values are filled with the most frequent value and one-hot encoded. Putting preprocessing inside the pipeline means the imputation and scaling values are learned from the training portion only during evaluation.

The notebook reports accuracy, precision, recall and F1-score, and displays a confusion matrix for the selected model. On this file and the fixed stratified 80/20 split, Random Forest achieved the higher F1-score and was selected:

| Metric | Random Forest test result |
|---|---:|
| Accuracy | 0.804 (80.4%) |
| Precision | 0.758 (75.8%) |
| Recall | 0.725 (72.5%) |
| F1-score | 0.741 (74.1%) |

The confusion matrix, with actual classes as rows (`0`, `1`) and predicted classes as columns (`0`, `1`), is `[[94, 16], [19, 50]]`. That means the model correctly classified 94 passengers who did not survive and 50 who survived; it incorrectly labelled 16 non-survivors as survivors and missed 19 survivors. Logistic Regression achieved the same accuracy (80.4%) but a lower F1-score (0.729), so Random Forest was chosen using F1-score, with recall as a tie-breaker.

These are hold-out test results, not a guarantee of future performance. F1-score is used for model selection because it combines precision and recall. The final saved pipeline is then refitted using all labelled rows so the prediction form can use the available training data.

## Important limitations

- The model learns associations from this historical dataset; it does not establish why a passenger survived.
- The form's probability is a model estimate, not a guarantee about an individual.
- The dataset is small and reflects the passengers represented in this particular file. Performance on other populations or differently collected data may be different.
- Results are an educational baseline, not a production or safety-critical prediction system.

## Suggested GitHub upload

Create a new public or private repository on GitHub, then from this project folder run:

```bash
git init
git add README.md requirements.txt titanic.csv titanic_survival.ipynb titanic_model.py train_model.py app.py titanic_survival_model.joblib
git commit -m "Add Titanic survival prediction project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the repository URL with the one GitHub gives you. Do not upload your virtual environment folder (`.venv`).
