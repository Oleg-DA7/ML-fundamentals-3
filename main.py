import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_percentage_error



# 2. Завантаження даних
train_data = pd.read_csv('mod_04_hw_train_data.csv')
valid_data = pd.read_csv('mod_04_hw_valid_data.csv')

# 3. Первинний дослідницький аналіз даних (EDA)
print("Інформація про тренувальний набір даних:")
print(train_data.info())
print("\nОписова статистика:")
print(train_data.describe())
print("\nПропущені значення:")
print(train_data.isnull().sum())
print("\nПерші рядки даних:")
print(train_data.head())
print("\nКількість унікальних значень у кожному стовпці:")
print(train_data.nunique())
print("\nНазви стовпців:")
print(train_data.columns)

categorical_features = ['Qualification', 'University', 'Role', 'Cert']
for col in categorical_features:
    print(f"\nУнікальні значення в {col}:")
    print(train_data[col].value_counts())

# Видалення непотрібних стовпців
train_data = train_data.drop(['Name', 'Phone_Number', 'Date_Of_Birth'], axis=1)
valid_data = valid_data.drop(['Name', 'Phone_Number', 'Date_Of_Birth'], axis=1)

# 4. Виконайте обробку числових ознак і кодування категоріальних
numerical_features = ['Experience']
categorical_features = ['Qualification', 'University', 'Role', 'Cert']

# Обробка пропущених значень
train_data[numerical_features] = train_data[numerical_features].fillna(train_data[numerical_features].median())
valid_data[numerical_features] = valid_data[numerical_features].fillna(train_data[numerical_features].median())
train_data[categorical_features] = train_data[categorical_features].fillna(train_data[categorical_features].mode().iloc[0])
valid_data[categorical_features] = valid_data[categorical_features].fillna(train_data[categorical_features].mode().iloc[0])

# Обробка числових ознак (нормалізація)
scaler = StandardScaler()
train_data[numerical_features] = scaler.fit_transform(train_data[numerical_features])
valid_data[numerical_features] = scaler.transform(valid_data[numerical_features])

# Обробка категоріальних ознак (One-Hot Encoding)
ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
train_encoded = ohe.fit_transform(train_data[categorical_features])
valid_encoded = ohe.transform(valid_data[categorical_features])

# Перетворення в DataFrame
train_encoded = pd.DataFrame(train_encoded, columns=ohe.get_feature_names_out(categorical_features))
valid_encoded = pd.DataFrame(valid_encoded, columns=ohe.get_feature_names_out(categorical_features))

# Видалення вихідних категоріальних стовпців і об'єднання із закодованими
train_data = train_data.drop(categorical_features, axis=1).reset_index(drop=True)
valid_data = valid_data.drop(categorical_features, axis=1).reset_index(drop=True)
train_data = pd.concat([train_data, train_encoded], axis=1)
valid_data = pd.concat([valid_data, valid_encoded], axis=1)

print("\nПісля кодування категоріальних ознак:")
print(train_data.head())

# Перевірка кореляційної матриці
correlation_matrix = train_data.corr(numeric_only=True).abs()
print("\nКореляційна матриця:")
print(correlation_matrix)

# Візуалізація кореляційної матриці
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix,
            cmap='crest',
            annot=True,
            fmt=".2f",
            linewidth=.5,
            mask=np.triu(np.ones_like(correlation_matrix, dtype=bool)),
            square=True,
            cbar=False)
plt.title("Кореляційна матриця")
plt.show()

# 5. Побудуйте модель за допомогою об'єкта KNeighborsRegressor
X_train = train_data.drop('Salary', axis=1)
y_train = train_data['Salary']
X_valid = valid_data.drop('Salary', axis=1)
y_valid = valid_data['Salary']

# Побудова моделі KNeighborsRegressor
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_valid)

# Метрики для KNeighborsRegressor
mae_knn = mean_absolute_error(y_valid, y_pred_knn)
mse_knn = mean_squared_error(y_valid, y_pred_knn)
r2_knn = r2_score(y_valid, y_pred_knn)
mape_knn = mean_absolute_percentage_error(y_valid, y_pred_knn)

print("\nМетрики точності моделі KNeighborsRegressor:")
print(f"Середня абсолютна помилка (MAE): {mae_knn:.2f}")
print(f"Середня квадратична помилка (MSE): {mse_knn:.2f}")
print(f"Коефіцієнт детермінації (R²): {r2_knn:.2f}")
print(f"MAPE (%): {mape_knn*100:.2f}")

# Візуалізація прогнозів KNeighborsRegressor
plt.figure(figsize=(8, 6))
plt.scatter(y_valid, y_pred_knn, alpha=0.5)
plt.plot([y_valid.min(), y_valid.max()], [y_valid.min(), y_valid.max()], 'r--', lw=2)
plt.xlabel("Фактична заробітна плата")
plt.ylabel("Прогнозована заробітна плата")
plt.title("Фактичні vs Прогнозовані значення (KNeighborsRegressor)")
plt.show()

# 6. Побудова моделі SVR
svr = SVR(kernel='poly', C=100, epsilon=0.1)
svr.fit(X_train, y_train)
y_pred_svr = svr.predict(X_valid)

# Метрики для SVR
mae_svr = mean_absolute_error(y_valid, y_pred_svr)
mse_svr = mean_squared_error(y_valid, y_pred_svr)
r2_svr = r2_score(y_valid, y_pred_svr)
mape_svr = mean_absolute_percentage_error(y_valid, y_pred_svr)

print("\nМетрики точності моделі SVR:")
print(f"Середня абсолютна помилка (MAE): {mae_svr:.2f}")
print(f"Середня квадратична помилка (MSE): {mse_svr:.2f}")
print(f"Коефіцієнт детермінації (R²): {r2_svr:.2f}")
print(f"MAPE (%): {mape_svr*100:.2f}")

# Візуалізація прогнозів SVR
plt.figure(figsize=(8, 6))
plt.scatter(y_valid, y_pred_svr, alpha=0.5)
plt.plot([y_valid.min(), y_valid.max()], [y_valid.min(), y_valid.max()], 'r--', lw=2)
plt.xlabel("Фактична заробітна плата")
plt.ylabel("Прогнозована заробітна плата")
plt.title("Фактичні vs Прогнозовані значення (SVR)")
plt.show()

# 7. Прогнозування для конкретного кейса
new_case = pd.DataFrame({
    'Experience': [5],
    'Qualification': ['Bachelor'],
    'University': ['University A'],
    'Role': ['Manager'],
    'Cert': ['Yes']
})

# Обробка кейса аналогічно тренувальним даним
new_case[numerical_features] = scaler.transform(new_case[numerical_features])
new_encoded = ohe.transform(new_case[categorical_features])
new_encoded = pd.DataFrame(new_encoded, columns=ohe.get_feature_names_out(categorical_features))
new_case = new_case.drop(categorical_features, axis=1).reset_index(drop=True)
new_case = pd.concat([new_case, new_encoded], axis=1)

# Прогнозування заробітної плати
predicted_salary_knn = knn.predict(new_case)
predicted_salary_svr = svr.predict(new_case)

print("\nПрогноз для кейса:")
print(f"KNeighborsRegressor: {predicted_salary_knn[0]:.2f}")
print(f"SVR: {predicted_salary_svr[0]:.2f}")

# Збереження результатів
pd.DataFrame({
    'Actual_Salary': y_valid,
    'Predicted_Salary_KNN': y_pred_knn,
    'Predicted_Salary_SVR': y_pred_svr
}).to_csv('predictions.csv', index=False)