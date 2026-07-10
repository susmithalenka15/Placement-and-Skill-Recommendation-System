# Import Required Libraries

import matplotlib
try:
    matplotlib.use('TkAgg')
except Exception:
    pass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report

# Load Dataset
data = pd.read_csv("placementdata.csv")

print("First 5 Rows:")
print(data.head())
print("\nDataset Shape:", data.shape)
print("\nMissing Values:",data.isnull().sum())
print("\nDuplicate Rows:", data.duplicated().sum())

# Remove duplicate records
data.drop_duplicates(inplace=True)

# Convert categorical columns into numerical values
label_encoder = LabelEncoder()
object_columns = data.select_dtypes(include=['object', 'string']).columns
for column in object_columns:
    data[column] = label_encoder.fit_transform(data[column])
print("\nCategorical columns encoded successfully.")

#Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(data.corr(),annot=True,cmap="coolwarm",fmt=".2f")
plt.title("Correlation Matrix")
plt.show()

#Feature selection
X = data.drop(["StudentID","PlacementStatus"], axis=1)
y = data["PlacementStatus"]

#Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)

#Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train_scaled, y_train)
y_pred_lr = logistic_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(y_test, y_pred_lr)
print("Logistic Regression Accuracy:", lr_accuracy*100)

#Random Forest
rf_model = RandomForestClassifier(n_estimators=100,random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, y_pred_rf)
print("Random Forest Accuracy:", rf_accuracy*100)

#Accuracy comparision graph
models = ["Logistic Regression", "Random Forest"]
accuracies = [lr_accuracy, rf_accuracy]
plt.figure(figsize=(6,4))
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()

#Selecting best model
if rf_accuracy > lr_accuracy:
    best_model = rf_model
    print("\nRandom Forest Selected for Prediction")
else:
    best_model = logistic_model
    print("\nLogistic Regression Selected for Prediction")

# Save model for interface usage
import joblib
from pathlib import Path

base_dir = Path(__file__).resolve().parent
joblib.dump(best_model, base_dir / "placement_model.pkl")
joblib.dump(scaler, base_dir / "scaler.pkl")

# Prediction function used by interface.py
import pandas as pd

def predict_placement(cgpa, internships, projects, workshops, aptitude, softskills, extracurricular, training, ssc, hsc):
    import joblib
    from pathlib import Path
    
    # Load the saved model and scaler
    base_dir = Path(__file__).resolve().parent
    best_model = joblib.load(base_dir / "placement_model.pkl")
    scaler = joblib.load(base_dir / "scaler.pkl")

    if not (0 <= cgpa <= 10):
        return "❌ Invalid Input", "CGPA must be between 0 and 10."

    if not (0 <= internships <= 20):
        return "❌ Invalid Input", "Internships must be between 0 and 20."

    if not (0 <= projects <= 20):
        return "❌ Invalid Input", "Projects must be between 0 and 20."

    if not (0 <= workshops <= 20):
        return "❌ Invalid Input", "Workshops/Certifications must be between 0 and 20."

    if not (0 <= aptitude <= 100):
        return "❌ Invalid Input", "Aptitude Test Score must be between 0 and 100."

    if not (1 <= softskills <= 10):
        return "❌ Invalid Input", "Soft Skills Rating must be between 1 and 10."

    if extracurricular not in [0, 1]:
        return "❌ Invalid Input", "Extracurricular Activities: Enter 0 (No) or 1 (Yes)."

    if training not in [0, 1]:
        return "❌ Invalid Input", "Placement Training: Enter 0 (No) or 1 (Yes)."

    if not (0 <= ssc <= 100):
        return "❌ Invalid Input", "SSC Marks must be between 0 and 100."

    if not (0 <= hsc <= 100):
        return "❌ Invalid Input", "HSC Marks must be between 0 and 100."

    input_data = pd.DataFrame([{
        "CGPA": cgpa,
        "Internships": internships,
        "Projects": projects,
        "Workshops/Certifications": workshops,
        "AptitudeTestScore": aptitude,
        "SoftSkillsRating": softskills,
        "ExtracurricularActivities": extracurricular,
        "PlacementTraining": training,
        "SSC_Marks": ssc,
        "HSC_Marks": hsc
    }])

    input_scaled = scaler.transform(input_data)
    prediction = best_model.predict(input_scaled)[0]

    result = "✅ Likely to be Placed" if prediction == 1 else "❌ Less Likely to be Placed"

    recommendations = []
    if cgpa < 7:
        recommendations.append("• Improve CGPA by focusing on academics.")
    if aptitude < 70:
        recommendations.append("• Practice aptitude regularly.")
    if softskills < 7:
        recommendations.append("• Improve communication and soft skills.")
    if internships < 2:
        recommendations.append("• Complete more internships.")
    if projects < 3:
        recommendations.append("• Build more real-world projects.")
    if workshops < 2:
        recommendations.append("• Attend workshops and earn certifications.")
    if extracurricular == 0:
        recommendations.append("• Participate in extracurricular activities.")
    if training == 0:
        recommendations.append("• Enroll in placement training.")
    if ssc < 60:
        recommendations.append("• Strengthen your academic fundamentals.")
    if hsc < 60:
        recommendations.append("• Improve subject knowledge.")
    if not recommendations:
        recommendations.append("🎉 Excellent profile! Keep maintaining your skills.")

    return result, "\n".join(recommendations)

