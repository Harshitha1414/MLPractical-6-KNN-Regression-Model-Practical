import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


dataset = pd.read_csv(r"C:\Users\VARMA\Documents\ML\24thJunePolynomialRegression\1.POLYNOMIAL REGRESSION\emp_sal.csv")

#to build model we don't need position column index=0 bcoz however level indicate the position so we r removing it
X = dataset.iloc[:, 1:2].values #from entire dataframe display only 2 columns-- index 1 and 2
#x-iv=level
y = dataset.iloc[:, 2].values#y-dv-salary

#train test is not requird coz we have very less data
#without train test split also we can fit the model

#build simple linear model #we build linear regression model
from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression() #create variable which hold linear regression algo
lin_reg.fit(X,y) #fit x,y
 
#plot the graph
plt.scatter(X, y, color = 'red')
plt.plot(X, lin_reg.predict(X), color = 'blue')
plt.title('Linear Regression Model (Liner Regression)')
plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.show()

#see graph plot= best fit line but error is more bcoz data points are away from line
#we build linear model --not accurate

#Emp level is 6.5 model should predict salary range netween 1,50,000-2,00,000

lin_model_pred = lin_reg.predict([[6.5]])
lin_model_pred
#run these 2 lines see O/P -- model predict 3,30,378/-
#actuall as per dataset 3,00,000/- salary is for VP, CPO. HR will not accept
#So this not correct

#Now bulding non linear model

from sklearn.preprocessing import PolynomialFeatures #ctrl+i>help>check info
#This polynomial model built with 4 parameters.ChatGPT,LLM models trained with billions of parameters
#we need 3rd party hugging face., ollama to build llm's locally

poly_reg = PolynomialFeatures(degree = 4 ) #adding degree=3 for checking graph plot and salary range accuracy: hyper parameter tuning
#tis is variable that hold this algo

#create new variable, apply degree =2 to IV=x, it will create new variable  
X_poly = poly_reg.fit_transform(X)

poly_reg.fit(X_poly,y)

lin_reg_2 = LinearRegression()
lin_reg_2.fit(X_poly,y)

#1st model=lin_reg_2 (linear model)
#2nd model=poly_reg   (poly model)

#plot graph for poly model
plt.scatter(X, y, color = 'red')
plt.plot(X, lin_reg_2.predict(poly_reg.fit_transform(X)), color = 'blue')
plt.title('Poly Model (Polynomial Regression)')
plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.show()

#not good model yet. actual predicted notequal
#predict salary now
poly_model_pred = lin_reg_2.predict(poly_reg.fit_transform([[6.5]]))
poly_model_pred

#Building SVR Model below

from sklearn.svm import SVR
svr_model = SVR(kernel="poly", degree = 5)
svr_model.fit(X,y)

svr_model_pred = svr_model.predict([[6.5]])
svr_model_pred
#check output .. salary range = 1,30,000/- not accurate as range should be between 1,50,000/1 to 2,00,000/-
#so changing the degree as prediction is not correct
#hyper parameter tuning-- changing the degree, other parameters
#added the parameters--- 
#svr_model = SVR(kernel="rbf", degree = 3, gamma = 'auto') still model predict 1,30,000/- not accurate
#keep changing parameters and checking model accuracy
#svr_model = SVR(kernel="poly", degree = 5, gamma = 'auto')-- range 1.59,000/-
#svr_model = SVR(kernel="poly", degree = 5)--range 1,64,000/-

#hover on SVR, ctrl+i == u get all details, parameters in help documentation
#gamma{'scale', 'auto'} or float, default='scale'
#kernel{'linear', 'poly', 'rbf', 'sigmoid', 'precomputed'} or callable, default='rbf'


##Building KNN Model--
from sklearn.neighbors import KNeighborsRegressor
knn_model = KNeighborsRegressor(n_neighbors=3)
knn_model.fit(X, y)

knn_model_pred = knn_model.predict([[6.5]])
print(knn_model_pred)
#check output. salary range=1,68,000/-
#do hyperparameter tunning# hit and try method-- changing all paraments running model-checking accuracy
#knn_model = KNeighborsRegressor(n_neighbors=3) -- O/P- 1,53,333/-

