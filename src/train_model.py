import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import joblib



df = pd.read_csv("data/crop_production.csv")

#remove extra space from column names

df.columns = df.columns.str.strip()
print("First five rows :\n ")
print (df.head())
print("Last five rows : \n" )
print ( df.tail())
print("Info : \n " )
print ( df.info())

target = "Yield 2010-11"

x = df.drop(columns = [target]) 

y = df[target]

print(x.shape)
print(y.shape)
print(x.columns)
print(target)

#train


#one hot encoding 
print(" \n  Total unique values in crops col : ", df['Crop'].nunique())
x= pd.get_dummies(x,columns=["Crop"],drop_first=True)
print ("\n After converting crops columns ")
print(x.head())

print("\n new shape of x : \n")
print(x.shape)


x_train,x_test,y_train,y_test = train_test_split(
    x,y,test_size=0.2,random_state=25
)
print("\n x_train shape",x_train.shape)
print("\n y_train shape",y_train.shape)
print("\n y_test shape",y_test.shape)
print("\n x_test shape",x_test.shape)

model = LinearRegression()
model.fit(x_train,y_train)
print("Model trained successfully ! ")

#prediction

y_pred = model.predict(x_test)
print("\n  prediction :", y_pred)
print("\n Actual Values :", y_test.values)

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
r2= r2_score(y_test,y_pred)

print("\n mean absolute error :",mae)
print("\n mean squared error :",mse)
print("\n root mean squared error :",rmse)
print("\n R2 score :",r2)


joblib.dump(model,"model/crop_yield_model.pkl")
print("\n Model saved successfully ")

joblib.dump(x.columns.tolist(),"model/model_columns.pkl")
print("\n Model columns saved successfully ")
