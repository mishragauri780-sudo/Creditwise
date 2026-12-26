# CreditWise - AI-Powered Loan Approval Prediction System

CreditWise is a Machine Learning-based web application that predicts whether a loan application is likely to be approved or rejected based on applicant information.

It uses Logistic Regression and a Scikit-learn preprocessing pipeline, with an interactive dashboard developed using Streamlit.
## 🚀 Live Demo

Try CreditWise here: [Open CreditWise App](https://creditwisegit-eqe3sxkkx2ta46hbtjpv6r.streamlit.app/)
## Key Features

- Loan approval prediction
- Interactive Streamlit dashboard
- Input validation and missing-value handling
- Prediction probability display
- Prediction history during the current session
- CSV download of prediction history
- Model comparison and cross-validation
- Fairness analysis and model explainability

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Machine Learning Workflow

1. Data collection
2. Exploratory Data Analysis
3. Data cleaning and preprocessing
4. Feature engineering
5. Logistic Regression model training
6. Model evaluation
7. Cross-validation
8. Threshold analysis
9. Fairness and explainability analysis
10. Streamlit application development

## Model Performance

Reduced-feature Logistic Regression model - 5-fold cross-validation:

| Metric | Score |
|---|---:|
| Accuracy | 81.11% |
| Macro F1-score | 0.7330 |
| Rejected Recall | 0.4323 |
| Approved Recall | 0.9834 |
| ROC-AUC | 0.7448 |

The model currently identifies approved applications more effectively than rejected applications. Improving rejected-class recall is an important area for future development.

## Project Structure

```text
CreditWise/
â”œâ”€â”€ data/
â”œâ”€â”€ models/
â”œâ”€â”€ notebooks/
â”œâ”€â”€ reports/
â”œâ”€â”€ src/
â”œâ”€â”€ tests/
â”œâ”€â”€ .gitignore
â”œâ”€â”€ creditwise_app.py
â”œâ”€â”€ requirements.txt
â””â”€â”€ README.MD
```

## Installation and Setup (Windows)

### 1. Clone the repository

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd Creditwise
```

### 2. Create a virtual environment

```powershell
python -m venv venv
```

### 3. Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Run the application

```powershell
streamlit run creditwise_app.py
```

The application will open in your browser.

## Future Improvements

- Improve rejected-class recall.
- Explore additional classification algorithms.
- Perform hyperparameter tuning.
- Improve model calibration.
- Add persistent prediction history.
- Improve dashboard design.

## Disclaimer

CreditWise is an educational Machine Learning project developed for learning and portfolio demonstration. It is not a real banking system and must not be used for actual lending or financial decisions. Predictions may be inaccurate or biased.

## Author

Developed as a B.Tech Artificial Intelligence and Machine Learning portfolio project.
