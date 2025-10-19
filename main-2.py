import pandas as pd
import numpy as np
from sklearn.preprocessing import PowerTransformer
from category_encoders import TargetEncoder
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Завантаження даних
train_data = pd.read_csv('mod_04_hw_train_data.csv')
valid_data = pd.read_csv('mod_04_hw_valid_data.csv')

# 2. Первинний дослідницький аналіз даних (EDA)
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
    print(train_data[col].value_counts(dropna=False))  # Включаємо NaN у вивід

# 3. Видалення непотрібних стовпців
train_data = train_data.drop(['Name', 'Phone_Number', 'Date_Of_Birth'], axis=1)
valid_data = valid_data.drop(['Name', 'Phone_Number', 'Date_Of_Birth'], axis=1)

# 4. Визначення числових і категоріальних ознак
numerical_features = ['Experience']
categorical_features = ['Qualification', 'University', 'Role', 'Cert']
target_variable = ['Salary']

# 5. Обробка пропущених значень
# Заповнення пропущених значень у числових стовпцях медіаною
train_data[numerical_features] = train_data[numerical_features].fillna(train_data[numerical_features].median())
valid_data[numerical_features] = valid_data[numerical_features].fillna(train_data[numerical_features].median())

# Заповнення пропущених значень у Salary медіаною
train_data[target_variable] = train_data[target_variable].fillna(train_data[target_variable].median())
valid_data[target_variable] = valid_data[target_variable].fillna(train_data[target_variable].median())

# Обробка пропущених значень у категоріальних стовпцях
for col in categorical_features:
    if train_data[col].isnull().all():
        print(f"Попередження: Стовпець {col} містить лише пропущені значення. Заповнюємо значенням 'Unknown'.")
        train_data[col] = train_data[col].fillna('Unknown')
        valid_data[col] = valid_data[col].fillna('Unknown')
    else:
        mode_value = train_data[col].mode()
        if not mode_value.empty:
            train_data[col] = train_data[col].fillna(mode_value[0])
            valid_data[col] = valid_data[col].fillna(mode_value[0])
        else:
            print(f"Попередження: Не вдалося визначити моду для {col}. Заповнюємо значенням 'Unknown'.")
            train_data[col] = train_data[col].fillna('Unknown')
            valid_data[col] = valid_data[col].fillna('Unknown')

# 6. Обробка числових ознак і Salary (PowerTransformer)
pt = PowerTransformer(method='yeo-johnson')
train_data[numerical_features] = pt.fit_transform(train_data[numerical_features])
valid_data[numerical_features] = pt.transform(valid_data[numerical_features])

# Окремий PowerTransformer для Salary
pt_salary = PowerTransformer(method='yeo-johnson')
train_data['Salary'] = pt_salary.fit_transform(train_data[['Salary']])
valid_data['Salary'] = pt_salary.transform(valid_data[['Salary']])

# 7. Обробка категоріальних ознак (TargetEncoder)
te = TargetEncoder(cols=categorical_features)
train_data[categorical_features] = te.fit_transform(train_data[categorical_features], train_data['Salary'])
valid_data[categorical_features] = te.transform(valid_data[categorical_features])

print("\nПісля кодування категоріальних ознак:")
print(train_data.head())

# 8. Перевірка кореляційної матриці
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

# 9. Підготовка даних для моделювання
X_train = train_data.drop('Salary', axis=1)
y_train = train_data['Salary']
X_valid = valid_data.drop('Salary', axis=1)
y_valid = valid_data['Salary']

# 10. Побудова моделі KNeighborsRegressor
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_valid)

# Зворотне перетворення для метрик
y_valid_orig = pt_salary.inverse_transform(y_valid.values.reshape(-1, 1)).flatten()
y_pred_knn_orig = pt_salary.inverse_transform(y_pred_knn.reshape(-1, 1)).flatten()

# Метрики для KNeighborsRegressor
mae_knn = mean_absolute_error(y_valid_orig, y_pred_knn_orig)
mse_knn = mean_squared_error(y_valid_orig, y_pred_knn_orig)
r2_knn = r2_score(y_valid_orig, y_pred_knn_orig)
mape_knn = mean_absolute_percentage_error(y_valid_orig, y_pred_knn_orig) * 100  # У відсотках

print("\nМетрики точності моделі KNeighborsRegressor:")
print(f"Середня абсолютна помилка (MAE): {mae_knn:.2f}")
print(f"Середня квадратична помилка (MSE): {mse_knn:.2f}")
print(f"Коефіцієнт детермінації (R²): {r2_knn:.2f}")
print(f"MAPE (%): {mape_knn:.2f}")

# Візуалізація прогнозів KNeighborsRegressor
plt.figure(figsize=(8, 6))
plt.scatter(y_valid_orig, y_pred_knn_orig, alpha=0.5)
plt.plot([y_valid_orig.min(), y_valid_orig.max()], [y_valid_orig.min(), y_valid_orig.max()], 'r--', lw=2)
plt.xlabel("Фактична заробітна плата")
plt.ylabel("Прогнозована заробітна плата")
plt.title("Фактичні vs Прогнозовані значення (KNeighborsRegressor)")
plt.show()

# 11. Побудова моделі SVR
svr = SVR(kernel='poly', C=100, epsilon=0.1)
svr.fit(X_train, y_train)
y_pred_svr = svr.predict(X_valid)

# Зворотне перетворення для метрик
y_pred_svr_orig = pt_salary.inverse_transform(y_pred_svr.reshape(-1, 1)).flatten()

# Метрики для SVR
mae_svr = mean_absolute_error(y_valid_orig, y_pred_svr_orig)
mse_svr = mean_squared_error(y_valid_orig, y_pred_svr_orig)
r2_svr = r2_score(y_valid_orig, y_pred_svr_orig)
mape_svr = mean_absolute_percentage_error(y_valid_orig, y_pred_svr_orig) * 100  # У відсотках

print("\nМетрики точності моделі SVR:")
print(f"Середня абсолютна помилка (MAE): {mae_svr:.2f}")
print(f"Середня квадратична помилка (MSE): {mse_svr:.2f}")
print(f"Коефіцієнт детермінації (R²): {r2_svr:.2f}")
print(f"MAPE (%): {mape_svr:.2f}")

# Візуалізація прогнозів SVR
plt.figure(figsize=(8, 6))
plt.scatter(y_valid_orig, y_pred_svr_orig, alpha=0.5)
plt.plot([y_valid_orig.min(), y_valid_orig.max()], [y_valid_orig.min(), y_valid_orig.max()], 'r--', lw=2)
plt.xlabel("Фактична заробітна плата")
plt.ylabel("Прогнозована заробітна плата")
plt.title("Фактичні vs Прогнозовані значення (SVR)")
plt.show()

# 12. Прогнозування для конкретного кейса
new_case = pd.DataFrame({
    'Experience': [5],
    'Qualification': ['Bachelor'],
    'University': ['University A'],
    'Role': ['Manager'],
    'Cert': ['Yes']
})

# Обробка кейса
new_case[numerical_features] = pt.transform(new_case[numerical_features])
new_case[categorical_features] = te.transform(new_case[categorical_features])

# Прогнозування
predicted_salary_knn = knn.predict(new_case)
predicted_salary_svr = svr.predict(new_case)

# Зворотне перетворення для прогнозів
predicted_salary_knn_orig = pt_salary.inverse_transform([[predicted_salary_knn[0]]])[0][0]
predicted_salary_svr_orig = pt_salary.inverse_transform([[predicted_salary_svr[0]]])[0][0]

print("\nПрогноз для кейса:")
print(f"KNeighborsRegressor: {predicted_salary_knn_orig:.2f}")
print(f"SVR: {predicted_salary_svr_orig:.2f}")

# Збереження результатів
pd.DataFrame({
    'Actual_Salary': y_valid_orig,
    'Predicted_Salary_KNN': y_pred_knn_orig,
    'Predicted_Salary_SVR': y_pred_svr_orig
}).to_csv('predictions.csv', index=False)
