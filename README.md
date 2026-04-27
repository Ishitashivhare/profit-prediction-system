# Profit Prediction - Practice Project

A machine learning project to predict startup profits using Multiple Linear Regression.

## Overview

This is a **practice project** for learning and understanding:
- Data preprocessing with pandas
- Handling categorical variables with one-hot encoding
- Building and training regression models with scikit-learn
- Model evaluation and visualization
- Data analysis best practices

## Dataset

**50_Startups.csv** - Contains startup data with the following features:
- R&D Spend
- Administration Spend
- Marketing Spend
- State (categorical)
- Profit (target variable)

## Features

- **Data Preprocessing**: Handles categorical variables by converting them to dummy variables
- **Model**: Multiple Linear Regression
- **Evaluation Metrics**:
  - R² Score (coefficient of determination)
  - RMSE (Root Mean Squared Error)
  - MAE (Mean Absolute Error)
- **Visualizations**:
  - Actual vs Predicted scatter plot
  - Residuals analysis
  - Residuals distribution histogram
  - Performance metrics summary

## Model Performance

- **R² Score**: 0.9347 (93.47% variance explained)
- **RMSE**: $9,137.99
- **MAE**: $7,514.29

Excellent predictive accuracy! ✓

## Requirements

```
numpy
pandas
scikit-learn
matplotlib
```

## Installation

```bash
pip install numpy pandas scikit-learn matplotlib
```

## Usage

```bash
python main.py
```

This will:
1. Load and preprocess the dataset
2. Train the Multiple Linear Regression model
3. Make predictions on test data
4. Calculate performance metrics
5. Generate visualizations
6. Save the analysis plot as `profit_prediction_analysis.png`

## Output

The script generates:
- Console output with R², RMSE, and MAE values
- `profit_prediction_analysis.png` - Comprehensive visualization with 4 subplots

## Project Structure

```
profit prediction/
├── main.py                           # Main script
├── 50_Startups.csv                   # Dataset
├── profit_prediction_analysis.png    # Generated visualization
└── README.md                         # This file
```

## Learning Goals

✓ Data exploration and preprocessing
✓ Feature engineering with categorical variables
✓ Train-test split methodology
✓ Model training and evaluation
✓ Performance metrics interpretation
✓ Data visualization for insights

## Notes

- This is a practice/learning project for ML beginners
- The model achieves excellent performance on this dataset
- Non-interactive matplotlib backend is used (Agg) for headless execution

---

**Status**: Practice Project | **Level**: Beginner | **Last Updated**: April 27, 2026
