# NASA Aircraft Engine Remaining Useful Life Prediction Project Overview

Machine learning project using NASA's C-MAPSS FD001 aircraft engine datasets to predict the Remaining Useful Life (RUL) meausred in cycles of various engines from operational settings and sensor readings.

This project explores two models Random Forest Regressor and XGBoost Regressor as well as core machine learning principles such as feature engineering, data analysis through tables and graphs, hyperparameter tuning, and SHAP (Shapley Additive Explanations).  

Is it important to note that each engine starts with different degrees of initial wear unknown to the user as well as the data is contaminated with sensor noise. 


# Final Result 

Best Model: XGBoost Regressor 
Result: Mean Average Error of **12.77** cycles on NASA test_FD001 dataset. 


# Dataset

Dataset used: **NASA C-MAPPS FD001**

This subset contains one operating condition (sea level) and one fault mode (High Pressure Compressor degration).

Link to download: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
RUL, test, and train dataset from FD001 are required for this project.

Each engine contains:
- Engine ID
- Operating cycle 
- 3 operational settings
- 21 sensor measurements

In the training set, every engine is observed from normal operation until failure. In the test set, each engine's operating history ends before failure, meaning the Remaining Useful Life (RUL) is unknown.

The model is trained using the complete engine histories from the training set and then predicts the RUL for each engine in the test set. These predictions are evaluated by comparing them to the provided RUL_FD001 dataset, which contains the true Remaining Useful Life for every test engine.


# Project Structure
```text
MachineLearningNasaProject/

├── data/
│   └── raw/
│       ├── RUL_FD001.txt
│       ├── test_FD001.txt
│       └── train_FD001.txt
│   # ignored by Git
│
├── notebooks/
│   ├── 01_data_loading_and_exploration.ipynb
│   ├── 02_random_forest_pipeline.ipynb
│   ├── 03_xgboost_model_pipeline.ipynb
│   └── 04_model_explainability_shap.ipynb
│
├── src/
│   └── data_preprocessing.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

# Machine Learning Workflow

1. Load and explore the NASA FD001 dataset.
2. Create Remaining Useful Life (RUL) labels.
3. Train a Random Forest Regressor baseline model.
4. Analyze the model's early predictions and feature importance with graphs.
5. Tune the model using methods in the table below.
6. Make test predictions and evaluate the Random Forest model accuracy using Mean Average Error (MAE).
7. Repeat steps 3-6 on a XGBoost Regressor model.  
8. Interpret model predictions for XGBoost Regressor using SHAP


# Model Improvements and Experiements Timeline 
```text
Step    |       Experiment        |       Explanation       |    Result (MAE)
________|_________________________|_________________________|___________________

1.      | Initial Random Forest   | Established a baseline  | 24.61
Kept    |                         | model.                  |
________|_________________________|_________________________|___________________

2.      | Added operating cycle   | Engine age is highly    | 19.0
Kept    | feature                 | useful in degradation   |
        |                         | prediction. (~23% ↓)    |
________|_________________________|_________________________|___________________

3.      | Removed features with   | Random Forest already    | 19.0
Removed | near zero importance    | ignored these features. |
________|_________________________|_________________________|___________________

4.      | Added rolling mean      | Added 5-cycle averages  | 23.4
Removed | features                | but accuracy decreased. |
________|_________________________|_________________________|___________________

5.      | Increased n_estimators  | More trees and changing | 19.0
Removed | and max_features        | max_features showed no  |
        |                         | measurable improvement. |
________|_________________________|_________________________|___________________

6.      | Reduced max_depth       | Reduced overfitting by  | 18.15
Kept    |                         | limiting tree depth.    |
________|_________________________|_________________________|___________________

7.      | Applied RUL clipping    | Grouped healthy engines | 13.50
Kept    | (125 cycles)            | and focused learning on |
        |                         | degradation patterns.   |
________|_________________________|_________________________|___________________

8.      | RF hyperparameter       | Tested RUL caps and     | 13.24
Kept    | tuning                  | tree depths to find the |
        |                         | best configuration.     |
________|_________________________|_________________________|___________________

9.      | XGBoost Regressor       | Tuned trees, depth and  | 12.77
Kept    |                         | learning rate.          |
```

# Model Explainability 

The final XGBoost model was interpreted using SHAP.

- SHAP was used to Identify the most influential features globally.
- Explain how individual sensor readings affect predictions.
- Create helpful waterfall plots. 
- Compare healthy and degrading engines.
- Improve model interpretability beyond feature importance. 


# Tools Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- XGBoost
- SHAP
- Jupyter Notebooks


# Skills Demonstrated 

- Data preprocessing and feature engineering.
- Machine learning model development and optimization.
- Hyperparameter tuning.
- Data visualization through graphs and tables.
- Model evaluation using Mean Absolute Error (MAE)
- Model explainability using SHAP.
- Modular code for organization and effciency. 


# Future Improvements

Possible future work includes:

- Testing different NASA datasets such as FD004
- Trying a sequence model such as (LSTM/GRU)
- Integrate the model with a small web application using Steamlit

# Author

Kayden Mokrytzki
University of Guelph
Computer Engineering Student