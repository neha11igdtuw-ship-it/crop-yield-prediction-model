import joblib
import pandas as pd

model = joblib.load("model/crop_yield_model.pkl")
model_columns = joblib.load("model/model_columns.pkl")


print("\n Model loaded successfully")
print("\n Model columns loaded successfully")

#new data

new_data = {
    "Crop": input("Enter crop name: "),

    "Production 2006-07": float(input("Enter Production 2006-07: ")),
    "Production 2007-08": float(input("Enter Production 2007-08: ")),
    "Production 2008-09": float(input("Enter Production 2008-09: ")),
    "Production 2009-10": float(input("Enter Production 2009-10: ")),
    "Production 2010-11": float(input("Enter Production 2010-11: ")),

    "Area 2006-07": float(input("Enter Area 2006-07: ")),
    "Area 2007-08": float(input("Enter Area 2007-08: ")),
    "Area 2008-09": float(input("Enter Area 2008-09: ")),
    "Area 2009-10": float(input("Enter Area 2009-10: ")),
    "Area 2010-11": float(input("Enter Area 2010-11: ")),

    "Yield 2006-07": float(input("Enter Yield 2006-07: ")),
    "Yield 2007-08": float(input("Enter Yield 2007-08: ")),
    "Yield 2008-09": float(input("Enter Yield 2008-09: ")),
    "Yield 2009-10": float(input("Enter Yield 2009-10: "))
}

input_df = pd.DataFrame([new_data])
input_df = pd.get_dummies(input_df,columns=['Crop'],drop_first=True)
input_df = input_df.reindex(columns= model_columns,fill_value = 0)
prediction = model.predict(input_df)
result = round(prediction[0],2)
print("Predicted yield 2010-11 : ", result)

file = open("reports/prediction_result.txt","w")
file.write("Prediction Yield 2010-11 :" + str(result))
file.close()

print("Result saved sccessfully")