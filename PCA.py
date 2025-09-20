"""
Created on Mon Jul 21 13:33:29 2025
"""
import numpy as np
import pandas as pd
df = pd.read_csv("C:\\Users\\ASUS\\OneDrive\\Desktop\\19_June_2025\\breast-cancer-wisconsin-data.csv")
df
df.info()

X = df.iloc[:,2:]

# standardization
from sklearn.preprocessing import StandardScaler
SS = StandardScaler()
SS_X = SS.fit_transform(X)
SS_X = pd.DataFrame(SS_X)
SS_X.columns = list(X)
SS_X.head()

df["diagnosis"]
from sklearn.preprocessing import LabelEncoder
LE = LabelEncoder()
df["diagnosis"] = LE.fit_transform(df["diagnosis"])
Y = df["diagnosis"]

#==================================================
from sklearn.decomposition import PCA
pca = PCA()

PC = pca.fit_transform(SS_X)
PC_df = pd.DataFrame(PC)
PC_df.head()

#==================================================
PC_df.var()

#==================================================
#===========================================================================
# data partition
from sklearn.model_selection import train_test_split

#===========================================================================
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

#===========================================================================
# shuffle split cross validation
#===========================================================================
from sklearn.metrics import accuracy_score

train_acc = []
test_acc = []

for i in range(1,101):
    X_train,X_test,Y_train,Y_test =train_test_split(SS_X,Y,test_size=0.30,random_state=i)
    model.fit(X_train,Y_train)
    Y_pred_train =  model.predict(X_train)
    Y_pred_test =  model.predict(X_test)
    train_acc.append(accuracy_score(Y_train,Y_pred_train))
    test_acc.append(accuracy_score(Y_test,Y_pred_test))
    
    
print("shuffle split-cv-training accuracy:",np.round(np.mean(train_acc),2))
print("shuffle split-cv-test accuracy:",np.round(np.mean(test_acc),2))



#===========================================================================

X_new = PC_df.iloc[:,0:4]
X_new

#===========================================================================
# shuffle split cross validation
#===========================================================================
from sklearn.metrics import accuracy_score

train_acc = []
test_acc = []

for i in range(1,101):
    X_train,X_test,Y_train,Y_test =train_test_split(X_new,Y,test_size=0.30,random_state=i)
    model.fit(X_train,Y_train)
    Y_pred_train =  model.predict(X_train)
    Y_pred_test =  model.predict(X_test)
    train_acc.append(accuracy_score(Y_train,Y_pred_train))
    test_acc.append(accuracy_score(Y_test,Y_pred_test))
print("shuffle split-cv-training accuracy:",np.round(np.mean(train_acc),2))
print("shuffle split-cv-test accuracy:",np.round(np.mean(test_acc),2))



















