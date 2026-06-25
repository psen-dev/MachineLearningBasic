from sklearn.model_selection import train_test_split
import pandas as pd
import kagglehub
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler


np.set_printoptions(threshold=np.inf)


path = kagglehub.dataset_download(
    "harishkumardatalab/housing-price-prediction"
)
df=pd.read_csv(path+"/Housing.csv", encoding='latin-1')

X=df.drop('price', axis=1)
y=df['price']

binary_cols = ['mainroad','guestroom','basement','hotwaterheating','airconditioning','prefarea']

for col in binary_cols:
    X[col]=X[col].apply(lambda x: 1 if x=='yes' else 0)

X['semi-furnished']=X['furnishingstatus'].apply(lambda x: 1 if x=='semi-furnished' else 0)
X['unfurnished']=X['furnishingstatus'].apply(lambda x: 1 if x=='unfurnished' else 0)
X=X.drop('furnishingstatus', axis=1)

X=np.array(X)
y=np.array(y)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(r2_score(y_test, y_pred))
print(mean_absolute_error(y_test, y_pred))
print(model.coef_)
print(model.intercept_)