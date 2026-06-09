# Crop Yield Prediction using Machine Learning

This project predicts **crop yield for 2010-11** using previous years' crop production, area, and yield data.

The project is built using **Python**, **Pandas**, and **Scikit-learn**. A Linear Regression model is trained on the crop production dataset and saved for future predictions.

## Project Structure

```text
agriculture_project/
│
├── data/
│   └── crop_production.csv
│
├── model/
│   ├── crop_yield_model.pkl
│   └── model_columns.pkl
│
├── reports/
│   └── prediction_result.txt
│
├── src/
│   ├── train_model.py
│   └── predict.py
│
└── README.md
```

## Files Explanation

### `data/crop_production.csv`
This file contains the crop dataset. It includes crop names, production values, area values, and yield values for different years.

### `src/train_model.py`
This file is used to train the machine learning model.

It performs these steps:

1. Loads the CSV file.
2. Removes extra spaces from column names.
3. Selects `Yield 2010-11` as the target column.
4. Splits the data into input `x` and output `y`.
5. Converts the `Crop` text column into numeric columns using one-hot encoding.
6. Splits the data into training and testing parts.
7. Trains a Linear Regression model.
8. Makes predictions on test data.
9. Evaluates the model using MAE, MSE, RMSE, and R2 score.
10. Saves the trained model and model columns.

### `src/predict.py`
This file is used to make a new prediction using the saved model.

It performs these steps:

1. Loads the saved model.
2. Loads the saved model columns.
3. Takes input values from the user.
4. Converts the input into a DataFrame.
5. Applies one-hot encoding.
6. Reindexes the input columns to match training columns.
7. Predicts `Yield 2010-11`.
8. Saves the prediction result in the `reports` folder.

### `model/crop_yield_model.pkl`
This file stores the trained Linear Regression model.

### `model/model_columns.pkl`
This file stores the column names used during training. It is needed so that prediction input has the same columns and order as the training data.

### `reports/prediction_result.txt`
This file stores the final predicted yield result.

## Target Column

The target column used in this project is:

```text
Yield 2010-11
```

This means the model learns from previous crop data and predicts the yield for 2010-11.

## Machine Learning Model Used

The model used is:

```text
Linear Regression
```

Linear Regression is used because the target value is numeric. Since yield is a number, this is a regression problem.

## Libraries Used

```text
pandas
numpy
scikit-learn
joblib
```

## How to Run the Project

### 1. Activate virtual environment

For Windows:

```bash
venv\Scripts\activate
```

For Mac/Linux:

```bash
source venv/bin/activate
```

### 2. Install required libraries

```bash
pip install pandas numpy scikit-learn joblib
```

### 3. Train the model

Run this command from the project root folder:

```bash
python src/train_model.py
```

This will train the model and save these files:

```text
model/crop_yield_model.pkl
model/model_columns.pkl
```

### 4. Make a prediction

Run:

```bash
python src/predict.py
```

Then enter the required crop, production, area, and yield values when asked in the terminal.

The output will show the predicted yield:

```text
Predicted yield 2010-11 : 119.41
```

The result will also be saved in:

```text
reports/prediction_result.txt
```

## Example Output

```text
Model loaded successfully
Model columns loaded successfully
Predicted yield 2010-11 : 119.41
Result saved successfully
```

## Notes

- The dataset has a small number of rows, so the model is good for learning and practice.
- For real-world use, more data should be added.
- The prediction quality depends on the input values given by the user.
- Input values should be realistic and similar to the training dataset values.

## Conclusion

This project shows a complete basic machine learning workflow:

```text
Load data → Prepare data → Train model → Evaluate model → Save model → Predict new output
```

It is a beginner-friendly crop yield prediction project using Python and Linear Regression.
