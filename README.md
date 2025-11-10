Diabetes Prediction System

A real-world Machine Learning project developed using Streamlit.
This project predicts whether a person is at risk of diabetes based on key health parameters.

It combines data preprocessing, model training, and deployment into one complete end-to-end ML solution.

Features:
          Built with an interactive Streamlit interface.
          Works with both numerical and categorical inputs.
          Uses Logistic Regression for reliable predictions.
          Includes preprocessing using StandardScaler and OrdinalEncoder.
          The trained model is saved as a pickle file (diabetes_model.pkl).

Tech Stack:
            Python
            Pandas, NumPy
            Scikit-learn
            Streamlit

How It Works:
            Step 1: The dataset is cleaned and preprocessed.
            Step 2: Logistic Regression model is trained to identify diabetes risk.
            Step 3: The model is saved as a .pkl file
            Step 4: Streamlit app loads the model and predicts diabetes risk based on user inputs.

Run Command:
            python -m streamlit run diabetes_predictor_app.py