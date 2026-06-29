# %% [markdown]
# 1. Import Libraries and Load Dataset

# %%
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# %%
df = pd.read_csv('heart.csv')
df.info()

# %% [markdown]
# 2. Data Preprocessing

# %%
for i in df:
    print(i)

# %%
df = df[["cp", "trestbps", "chol","fbs","restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal" ,"target"]]
df.info()

# %%
df["target"].value_counts()

# %%
df.info()

# %% [markdown]
# 3. Train test split

# %%
X = df[["cp", "trestbps", "chol","fbs","restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal" ]]      
Y = df["target"]

# %%
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=67)

# %%
X_train

# %%
scaler = StandardScaler()

# %%
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# %% [markdown]
# 4. Train Model

# %%
model = LogisticRegression()
model.fit(X_train, Y_train)

# %% [markdown]
# 5. Test Model

# %%
y_pred = model.predict(X_test)

# %% [markdown]
# 6. Evaluation

# %%
accuracy = accuracy_score(Y_test, y_pred)

# %%
accuracy

# %% [markdown]
# 7. Prediction on new data

# %%
new_applicant = pd.DataFrame(
   [{ "cp": 5,
        "trestbps": 120,
        "chol": 300,
        "fbs": 2,
        "restecg": 1,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 1,
        "ca": 0,
        "thal": 2}])

# %%
new_applicant.info()

# %%
new_applicant = scaler.transform(new_applicant)

# %%
result = model.predict(new_applicant)

# %%
probability = model.predict_proba(new_applicant)

# %%
result

# %%
probability

# %%
joblib.dump(model, "backend/model.pkl")

# Save Scaler
joblib.dump(scaler, "backend/scaler.pkl")

print("Model Saved Successfully")



