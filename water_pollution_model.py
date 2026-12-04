import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
df=pd.read_csv("water_potability.csv")

x = df[[
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]]

y=df["Potability"]

x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2,stratify=y)

###using random forest

model1=RandomForestClassifier()
model1.fit(x_train,y_train)
prediction=model1.predict(x_test)
print("Accuracy for model_1=",accuracy_score(y_test,prediction))
print("classification_report_model1=",classification_report(y_test,prediction))
print("confusion_matrix_model1=",confusion_matrix(y_test,prediction))
########using svm 
model2=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),SVC())
model2.fit(x_train,y_train)
prediction=model2.predict(x_test)
print("Accuracy for model_2=",accuracy_score(y_test,prediction))

print("classification_report_model2=",classification_report(y_test,prediction))
print("confusion_matrix_model2=",confusion_matrix(y_test,prediction))

####taking input

ph_value=float(input("Enter the pH value (0 to 14): "))

hardness=float(input("Enter the hardness (47.432 to 323.124 mg/L): "))

solids=float(input("Enter the solids (320.943 to 61227.196 ppm): "))

chloramines=float(input("Enter the chloramines (0.352 to 13.127 ppm): "))

sulfate=float(input("Enter the sulfate (129 to 481.031 mg/L): "))

conductivity=float(input("Enter the conductivity (181.484 to 753.343 μS/cm): "))

organic_carbon=float(input("Enter the organic carbon (2.2 to 28.3 ppm): "))

trihalomethanes=float(input("Enter the trihalomethanes (0.738 to 124 μg/L): "))

turbidity=float(input("Enter the turbidity (1.45 to 6.739 NTU): "))
new_water_sample=[[ph_value,hardness,solids,chloramines,sulfate,conductivity,organic_carbon,trihalomethanes,turbidity]]

new_prediction_model1=model1.predict(new_water_sample)
new_prediction_model2=model2.predict(new_water_sample)

print("prediction by random forest=",new_prediction_model1[0])
print("prediction by svm=",new_prediction_model2[0])

