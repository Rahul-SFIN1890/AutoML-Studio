# 🚀 AutoML Studio

<div align="center">

### End-to-End Machine Learning Automation Platform

Upload a dataset, analyze its quality, preprocess data, engineer features, train machine learning models, evaluate performance, explain predictions, and generate predictions—all from a simple Streamlit interface.

**Python • Streamlit • Scikit-learn • XGBoost • Pandas • SHAP**

</div>

---

# 📖 Overview

AutoML Studio is a modular Machine Learning application that automates the complete ML workflow. It is designed to reduce the manual effort involved in preparing datasets, selecting targets, engineering features, training models, and generating predictions.

Instead of writing code for every stage of the ML lifecycle, users can upload a dataset and perform the entire workflow through an interactive web interface.

---

# ✨ Key Features

* 📂 CSV Dataset Upload
* 📊 Automatic Dataset Profiling
* ❤️ Dataset Health Analysis
* 🧠 Automatic Schema Inference
* 🎯 Target Column Recommendation
* 🤖 Automatic Task Detection (Regression / Classification)
* 🧹 Missing Value Handling
* ⚙️ Feature Engineering
* 📏 Feature Scaling
* ⚖️ Class Imbalance Detection
* 🚀 Multiple Model Training
* 📈 Model Evaluation
* 🔍 Model Explainability
* 💾 Model Persistence
* 📑 Prediction Generation

---

# 🏗️ System Architecture

```text
                    +--------------------+
                    |   Upload Dataset   |
                    +---------+----------+
                              |
                              ▼
                    +--------------------+
                    |   Data Loader      |
                    +---------+----------+
                              |
      +-----------------------+-----------------------+
      |                       |                       |
      ▼                       ▼                       ▼
 Dataset Health      Schema Inference      Dataset Profiler
      |                       |                       |
      +-----------------------+-----------------------+
                              |
                              ▼
                 Target Recommendation
                              |
                              ▼
                     Task Detection
                              |
                              ▼
                     Data Preprocessing
                              |
               +--------------+--------------+
               |                             |
               ▼                             ▼
      Feature Engineering          Feature Scaling
               |                             |
               +--------------+--------------+
                              |
                              ▼
                     Model Training
                              |
              +---------------+---------------+
              |                               |
              ▼                               ▼
       Model Evaluation              Explainability
                              |
                              ▼
                        Prediction Engine
```

---

# 🔄 Application Workflow

```text
Dataset Upload
      │
      ▼
Schema Detection
      │
      ▼
Dataset Health Analysis
      │
      ▼
Dataset Profiling
      │
      ▼
Target Recommendation
      │
      ▼
Task Detection
      │
      ▼
Data Preprocessing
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

# 📁 Project Structure

```text
AutoML-Studio
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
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
└── predictions/
```

---

# 🧩 Module Description

| Module              | Description                                        |
| ------------------- | -------------------------------------------------- |
| Data Loader         | Loads and validates uploaded datasets              |
| Schema Inference    | Detects semantic data types for each column        |
| Dataset Health      | Calculates dataset quality metrics                 |
| Dataset Profiler    | Generates statistical summaries                    |
| EDA                 | Performs exploratory data analysis                 |
| Target Recommender  | Suggests the most suitable target column           |
| Task Detector       | Identifies Regression or Classification tasks      |
| Preprocessor        | Cleans and transforms the dataset                  |
| Feature Engineering | Creates additional useful features                 |
| Feature Scaling     | Scales numerical features                          |
| Class Balance       | Detects class imbalance in classification datasets |
| Model Trainer       | Trains multiple machine learning models            |
| Evaluator           | Compares model performance                         |
| Explainability      | Explains model predictions                         |
| Predictions         | Generates predictions for new data                 |

---

# 💻 Technology Stack

| Category             | Technology            |
| -------------------- | --------------------- |
| Programming Language | Python                |
| User Interface       | Streamlit             |
| Data Processing      | Pandas, NumPy         |
| Machine Learning     | Scikit-learn, XGBoost |
| Visualization        | Matplotlib, Plotly    |
| Explainability       | SHAP                  |
| Model Storage        | Pickle                |

---

# ⚙️ Installation

## Clone the Repository

```bash
git clone https://github.com/Rahul-SFIN1890/AutoML-Studio.git
```

## Navigate to the Project

```bash
cd AutoML-Studio
```

## Create a Virtual Environment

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

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

---

# 🚀 Usage

1. Launch the Streamlit application.
2. Upload a CSV dataset.
3. Review dataset health metrics.
4. Explore dataset profiling.
5. Verify the recommended target column.
6. Confirm the detected machine learning task.
7. Run preprocessing.
8. Perform feature engineering.
9. Train machine learning models.
10. Compare evaluation metrics.
11. Generate predictions.

---

# 📬 Contact

**Rahul Jha**

AI/ML Engineer

* GitHub: https://github.com/Rahul-SFIN1890
