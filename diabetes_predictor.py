import pandas as pd
from sklearn.preprocessing import StandardScaler,OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report
import pickle

df = pd.read_csv('data/health_data.csv')

df.fillna({

    'Age' : df['Age'].mean(),
    'Gender' : df['Gender'].mode()[0],
    'BMI' : df['BMI'].mean(),
    'Glucose' : df['Glucose'].mean(),
    'BloodPressure' : df['BloodPressure'].mean(),
    'Insulin' : df['Insulin'].mean(),
    'FamilyHistory' : df['FamilyHistory'].mode()[0],
    'PhysicalActivity' : df['PhysicalActivity'].mode()[0],
    'Smoking' : df['Smoking'].mode()[0],
    'Diabetes' : df['Diabetes'].mode()[0]

},inplace=True)

X = df[['Age','BMI','Glucose','BloodPressure','Insulin','Gender','FamilyHistory','PhysicalActivity','Smoking']]
y = df['Diabetes']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

numeric_features = ['Age','BMI','Glucose','BloodPressure','Insulin']

categorical_features = ['Gender','FamilyHistory','PhysicalActivity','Smoking']

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numeric_features),
    ('cat', OrdinalEncoder(), categorical_features)
])

pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('model', LogisticRegression() )
])

pipeline.fit(X_train,y_train)

y_pred = pipeline.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("Accuracy:", round(acc * 100, 2), "%")
print('classification_report:',classification_report(y_test,y_pred))


with open('diabetes_model.pkl', 'wb') as file:
    pickle.dump(pipeline, file)