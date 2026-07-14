<div align="center">

# 🚀 AutoML Studio

### End-to-End Automated Machine Learning Platform

Analyze • Preprocess • Engineer Features • Train • Evaluate • Predict

---

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-2E8B57?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blueviolet?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

</div>

---

# 📖 Overview

AutoML Studio is a modular Machine Learning platform developed using **Python** and **Streamlit** that automates the complete Machine Learning lifecycle.

The application enables users to upload datasets and automatically perform:

- Dataset Validation
- Dataset Health Analysis
- Dataset Profiling
- Schema Detection
- Target Recommendation
- Task Detection
- Data Preprocessing
- Feature Engineering
- Feature Scaling
- Model Training
- Model Evaluation
- Explainability
- Prediction Generation

The goal of AutoML Studio is to reduce manual effort involved in building machine learning models while providing an intuitive user interface suitable for both beginners and experienced practitioners.

---

# 🎯 Objectives

The primary objectives of this project are:

- Automate repetitive machine learning tasks.
- Reduce data preprocessing effort.
- Improve model development speed.
- Support both Classification and Regression problems.
- Provide an interactive no-code machine learning interface.
- Enable quick experimentation with multiple ML algorithms.

---

# ✨ Key Features

| Feature | Description |
|---------|-------------|
| 📂 Dataset Upload | Upload CSV datasets through Streamlit |
| 📊 Dataset Health | Analyze missing values, duplicates, memory usage and data quality |
| 📈 Dataset Profiling | Generate descriptive statistics |
| 🧠 Schema Inference | Automatically detect semantic data types |
| 🎯 Target Recommendation | Suggest the best target column |
| 🤖 Task Detection | Detect Regression or Classification |
| 🧹 Data Cleaning | Handle missing values and duplicates |
| ⚙️ Feature Engineering | Create useful derived features |
| 📏 Feature Scaling | Standardize numerical columns |
| ⚖️ Class Balance Detection | Detect imbalanced datasets |
| 🚀 Model Training | Train multiple Machine Learning algorithms |
| 📊 Model Evaluation | Compare model performance |
| 🔍 Explainability | Interpret trained models |
| 📑 Prediction | Generate predictions on unseen data |

---

# 🏗️ System Architecture

```text
                         +----------------------+
                         |     Streamlit UI     |
                         +----------+-----------+
                                    │
                                    ▼
                         +----------------------+
                         |     Data Loader      |
                         +----------+-----------+
                                    │
      ┌─────────────────────────────┼─────────────────────────────┐
      ▼                             ▼                             ▼
Dataset Health              Dataset Profiler            Schema Inference
      │                             │                             │
      └─────────────────────────────┼─────────────────────────────┘
                                    ▼
                      Target Recommendation Engine
                                    │
                                    ▼
                           Task Detection Engine
                                    │
                                    ▼
                           Data Preprocessing
                                    │
                ┌───────────────────┼───────────────────┐
                ▼                                       ▼
       Feature Engineering                    Feature Scaling
                │                                       │
                └───────────────────┼───────────────────┘
                                    ▼
                            Model Training
                                    │
                ┌───────────────────┼───────────────────┐
                ▼                                       ▼
         Model Evaluation                      Explainability
                                    │
                                    ▼
                             Prediction Engine
```

---

# 🔄 End-to-End Workflow

```text
                    📂 Upload Dataset
                            │
                            ▼
                 📊 Dataset Validation
                            │
                            ▼
                 ❤️ Dataset Health Check
                            │
                            ▼
                 📈 Dataset Profiling
                            │
                            ▼
                 🧠 Schema Inference
                            │
                            ▼
             🎯 Target Recommendation
                            │
                            ▼
                🤖 Task Detection
                            │
                            ▼
               🧹 Data Preprocessing
                            │
                            ▼
             ⚙️ Feature Engineering
                            │
                            ▼
               📏 Feature Scaling
                            │
                            ▼
              🚀 Machine Learning
                            │
                            ▼
              📊 Model Evaluation
                            │
                            ▼
              🔍 Explainability
                            │
                            ▼
                📑 Prediction
```

# 📦 Project Structure

```text
AutoML-Studio
│
├── app.py                     # Streamlit Application Entry Point
├── README.md                  # Project Documentation
├── requirements.txt           # Python Dependencies
├── .gitignore                 # Git Ignore Rules
│
├── src/
│   ├── class_balance.py
│   ├── data_loader.py
│   ├── dataset_health.py
│   ├── dataset_profiler.py
│   ├── eda.py
│   ├── evaluator.py
│   ├── explainability.py
│   ├── feature_engineering.py
│   ├── feature_scaling.py
│   ├── model_trainer.py
│   ├── predictions.py
│   ├── preprocessor.py
│   ├── schema_inference.py
│   ├── target_detector.py
│   ├── target_recommender.py
│   └── task_detector.py
│
├── models/
│
└── predictions/
```

---

# 🧩 Module Dependency Diagram

```text
                           app.py
                              │
                              ▼
                      data_loader.py
                              │
      ┌───────────────────────┼────────────────────────┐
      ▼                       ▼                        ▼
dataset_health.py    schema_inference.py   dataset_profiler.py
      │                       │                        │
      └───────────────────────┼────────────────────────┘
                              ▼
                 target_recommender.py
                              │
                              ▼
                    target_detector.py
                              │
                              ▼
                     task_detector.py
                              │
                              ▼
                     preprocessor.py
                              │
          ┌───────────────────┼──────────────────┐
          ▼                                      ▼
feature_engineering.py              feature_scaling.py
          │                                      │
          └───────────────────┼──────────────────┘
                              ▼
                    class_balance.py
                              │
                              ▼
                    model_trainer.py
                              │
          ┌───────────────────┼──────────────────┐
          ▼                                      ▼
     evaluator.py                    explainability.py
                              │
                              ▼
                      predictions.py
```

---

# 🧩 Module Description

| Module | Responsibility |
|---------|----------------|
| **app.py** | Main Streamlit application that integrates all modules. |
| **data_loader.py** | Loads uploaded CSV datasets and performs validation. |
| **dataset_health.py** | Computes dataset quality metrics including missing values, duplicates, memory usage, and health score. |
| **dataset_profiler.py** | Generates descriptive statistics and dataset profiling reports. |
| **schema_inference.py** | Automatically infers semantic column types such as numeric, categorical, datetime, currency, and identifiers. |
| **target_recommender.py** | Recommends the most suitable target column for machine learning. |
| **target_detector.py** | Validates the selected target column before model training. |
| **task_detector.py** | Determines whether the problem is Classification or Regression. |
| **preprocessor.py** | Cleans the dataset, handles missing values, encoding, and prepares features. |
| **feature_engineering.py** | Creates additional informative features from existing data. |
| **feature_scaling.py** | Scales numerical features for improved model performance. |
| **class_balance.py** | Detects class imbalance for classification datasets. |
| **model_trainer.py** | Trains multiple machine learning algorithms and selects the best-performing model. |
| **evaluator.py** | Computes evaluation metrics such as Accuracy, Precision, Recall, F1-score, R², MAE, and RMSE. |
| **explainability.py** | Provides model explainability using feature importance and SHAP visualizations. |
| **predictions.py** | Generates predictions for unseen datasets using the trained model. |

---

# 🏛️ Project Architecture

The project follows a **modular architecture**, where every stage of the machine learning pipeline is implemented as an independent Python module.

Each module performs a single responsibility and passes processed data to the next stage of the workflow.

This modular design provides:

- Easy maintenance
- Better scalability
- Reusable components
- Cleaner code organization
- Faster debugging
- Production-ready architecture

---

# ⚙️ Core Components

| Component | Purpose |
|-----------|---------|
| Data Ingestion | Reads uploaded datasets |
| Data Validation | Validates uploaded files |
| Data Profiling | Generates descriptive statistics |
| Schema Detection | Detects semantic column types |
| Feature Engineering | Creates additional predictive features |
| Feature Scaling | Standardizes numerical features |
| Model Training | Trains multiple ML algorithms |
| Model Evaluation | Compares model performance |
| Explainability | Explains model predictions |
| Prediction Engine | Predicts unseen data |

---

# 🎯 Supported Machine Learning Tasks

### ✅ Classification

Examples:

- Loan Default Prediction
- Customer Churn Prediction
- Employee Attrition
- Disease Prediction
- Fraud Detection

---

### ✅ Regression

Examples:

- House Price Prediction
- Salary Prediction
- Insurance Cost Prediction
- Sales Forecasting
- Revenue Prediction

# 💻 Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python 3.12 |
| Web Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Model Serialization | Pickle |
| Development Environment | Visual Studio Code |
| Version Control | Git & GitHub |

---

# 📊 Machine Learning Pipeline

The AutoML Studio follows the complete Machine Learning lifecycle.

```text
Dataset
   │
   ▼
Data Validation
   │
   ▼
Data Cleaning
   │
   ▼
Dataset Health Analysis
   │
   ▼
Dataset Profiling
   │
   ▼
Schema Detection
   │
   ▼
Target Recommendation
   │
   ▼
Task Detection
   │
   ▼
Feature Engineering
   │
   ▼
Feature Scaling
   │
   ▼
Model Training
   │
   ▼
Model Evaluation
   │
   ▼
Explainability
   │
   ▼
Prediction
```

---

# ⚙️ Installation

## Clone the Repository

```bash
git clone https://github.com/Rahul-SFIN1890/AutoML-Studio.git
```

Navigate to the project directory.

```bash
cd AutoML-Studio
```

---

## Create Virtual Environment

### macOS / Linux

```bash
python3 -m venv venv

source venv/bin/activate
```

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
streamlit run app.py
```

---

# 🚀 Usage Guide

After launching the application:

### Step 1

Upload your CSV dataset.

---

### Step 2

Review:

- Dataset Health
- Missing Values
- Duplicate Records
- Memory Usage
- Dataset Statistics

---

### Step 3

Review:

- Dataset Profiling
- Schema Detection
- Target Recommendation

---

### Step 4

Execute preprocessing.

The application automatically performs:

- Missing value handling
- Encoding
- Feature transformation
- Data cleaning

---

### Step 5

Perform:

- Feature Engineering
- Feature Scaling

---

### Step 6

Train multiple Machine Learning models.

Examples include:

- Random Forest
- Gradient Boosting
- Extra Trees
- Linear Regression
- Logistic Regression
- XGBoost

---

### Step 7

Compare evaluation metrics.

Regression:

- R² Score
- MAE
- RMSE

Classification:

- Accuracy
- Precision
- Recall
- F1 Score

---

### Step 8

Generate predictions using the trained model.

---

# 📈 Output

The application provides:

- Dataset Health Report
- Statistical Summary
- Target Recommendation
- Task Detection
- Preprocessed Dataset
- Trained Machine Learning Models
- Evaluation Metrics
- Explainability Results
- Prediction File

---

# 🌟 Project Highlights

- End-to-End Machine Learning Workflow
- Modular Architecture
- Automatic Schema Detection
- Intelligent Target Recommendation
- Automatic Task Detection
- Multiple Machine Learning Models
- Interactive Streamlit Interface
- Feature Engineering
- Feature Scaling
- Model Explainability
- Prediction Generation
- Production-Oriented Code Structure

---

# 🎯 Future Scope

Possible future enhancements include:

- Hyperparameter Optimization
- Deep Learning Support
- Auto Feature Selection
- Time Series Forecasting
- MLflow Integration
- Docker Support
- Cloud Deployment
- REST API Integration
- Authentication & Authorization
- Model Versioning
- Experiment Tracking

---

# 📬 Contact

**Rahul Jha**

AI/ML Engineer

GitHub:
https://github.com/Rahul-SFIN1890

---

<div align="center">

### ⭐ Thank you for visiting this repository!

If you found this project useful, consider giving it a ⭐ on GitHub.

</div>