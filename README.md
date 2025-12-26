# 🏥 Anova Insurance Policy Premium Pricing Model

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)

## 📖 Project Overview
This project delivers a robust Machine Learning solution for **Anova Insurance**, a global health insurance provider. The goal was to build a predictive model that identifies high-risk applicants and automates the optimization of premium pricing.

By analyzing applicant health metrics (BMI, Blood Pressure, etc.) and lifestyle choices, the model classifies individuals as **'Healthy' (Low Risk)** or **'Unhealthy' (High Risk)** and maps these probabilities to actionable financial premium tiers.

## 🎯 Business Problem
Anova Insurance needed to modernize its underwriting process to:
1.  **Reduce Risk:** Accurately identify applicants with high health risks.
2.  **Optimize Revenue:** Implement a dynamic pricing strategy (Discounts vs. Surcharges) rather than a flat-rate model.
3.  **Automate Decisions:** Replace manual assessment with a data-driven pipeline.

## 🛠️ Solution Architecture
The solution is built using **Python** and **Scikit-Learn**, featuring a production-ready pipeline:

* **Data Cleaning:** Addressed data quality issues, specifically fixing negative age values found in the raw data.
* **Preprocessing:** Utilized `ColumnTransformer` to apply specific treatments to numeric (Scaling), ordinal (Mode Imputation), and boolean (Type Casting) features, ensuring no data loss for critical columns like `Blood_Group` and `Diet_Type`.
* **Modeling:** Implemented a **Random Forest Classifier** with `class_weight='balanced'` to handle potential dataset imbalances.
* **Optimization:** Conducted Hyperparameter Tuning using `GridSearchCV` to maximize the **ROC-AUC** score.
* **Business Logic:** Developed a custom function to segment users into three pricing tiers:
    * **Discount Tier:** For predicted risk < 20%
    * **Standard Tier:** For predicted risk 20% - 80%
    * **Surcharge Tier:** For predicted risk > 80%

## 📊 Key Results
* **Model Performance:** Achieved a high **ROC-AUC score**, indicating excellent capability in distinguishing between healthy and unhealthy applicants.
* **Key Risk Drivers:** Feature importance analysis identified **Age, BMI, and Blood Pressure** as the top indicators of health risk.
* **Financial Impact:** The tiered pricing model enables the company to offer competitive rates to healthy individuals while safeguarding against high-claim applicants.

### Visualizations
![Feature Importance](feature_importance.png)
![Applicant Health Distribution](applicant_health_distribution.png)
![Model Comparison By ROC Curve](model_roc_comparison.png)

## 💻 Tech Stack
* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
* **Techniques:** Stratified Sampling, Pipelines, GridSearch, Feature Importance Analysis

## 🚀 How to Run
1.  Clone the repository:
    ```bash
    git clone [https://github.com/chetanal23/AnovaPremiumML.git](https://github.com/chetanal23/AnovaPremiumML.git)
    ```
2.  Install dependencies:
    ```bash
    pip install pandas numpy scikit-learn matplotlib seaborn
    ```
3.  Open the Jupyter Notebook:
    ```bash
    jupyter notebook Anova_Insurance_Policy_PremiunPricing_Model.ipynb
    ```
4.  Run all cells to execute the training pipeline and view the premium pricing outputs.

## 📂 Dataset
The dataset (`Healthcare_Data_Preprocessed.csv`) contains 10,000 records with 23 features, including:
* **Demographics:** Age
* **Health Metrics:** BMI, Blood Pressure, Cholesterol, Glucose Level
* **Lifestyle:** Smoking, Alcohol (Categorical 0-2), Diet (Categorical 0-2), Exercise Hours
* **Medical History:** Mental Health, Physical Activity, Medical History, Allergies
* **Categorical:** Diet Type (Vegan/Vegetarian), Blood Group