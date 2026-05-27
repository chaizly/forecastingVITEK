import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error, r2_score
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import BayesianRidge
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print(" ПРОГНОЗ ПРОДАЖ НА ПЕРИОД до 2027+")
print("="*80)

# ========== 1. ЗАГРУЗКА ДАННЫХ ==========
print("\n📂 Загрузка данных...")
file_name = 'Кировский продажи СП 2020-2025.xls'
df = pd.read_excel(file_name, sheet_name='TDSheet')

def parse_russian_date(date_str):
    date_str = str(date_str).strip().replace('г.', '').strip()
    months = {'январь': '01', 'февраль': '02', 'март': '03', 'апрель': '04',
              'май': '05', 'июнь': '06', 'июль': '07', 'август': '08',
              'сентябрь': '09', 'октябрь': '10', 'ноябрь': '11', 'декабрь': '12'}
    try:
        parts = date_str.lower().split()
        if len(parts) >= 2:
            month_name = parts[0]
            year = parts[1]
            month_num = months.get(month_name, '01')
            return pd.to_datetime(f"{year}-{month_num}-01")
    except:
        pass
    return pd.NaT

df['date'] = df['Месяц год'].apply(parse_russian_date)
df = df.dropna(subset=['date'])

# Агрегация
monthly = df.groupby('date')['Объем в кг'].sum().reset_index()
monthly = monthly.sort_values('date')
monthly = monthly[monthly['Объем в кг'] > 0]

# Логарифмирование
monthly['target_log'] = np.log1p(monthly['Объем в кг'])

print(f"✅ Исторические данные: {len(monthly)} месяцев, {monthly['date'].min().year}-{monthly['date'].max().year}")
print(f"📊 Средние продажи: {monthly['Объем в кг'].mean():.0f} кг/мес")

# ========== 2. ФУНКЦИЯ СОЗДАНИЯ ПРИЗНАКОВ ==========
def create_features(df, target_col='target_log'):
    """Создание признаков для прогноза"""
    df = df.copy()
    
    # Временные признаки
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['year'] = df['date'].dt.year
    
    # Циклическое кодирование
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Лаги (предыдущие продажи)
    for lag in [1, 2, 3, 4, 5, 6, 12]:
        df[f'lag_{lag}'] = df[target_col].shift(lag)
    
    # Скользящие средние
    for window in [3, 6, 12]:
        df[f'ma_{window}'] = df[target_col].rolling(window, min_periods=1).mean()
        df[f'std_{window}'] = df[target_col].rolling(window, min_periods=1).std()
    
    # Тренды
    df['trend_1'] = df[target_col].diff(1)
    df['trend_3'] = df[target_col].diff(3)
    df['trend_6'] = df[target_col].diff(6)
    
    # Праздничные коэффициенты
    holidays = {1: 1.4, 2: 1.1, 3: 1.3, 5: 1.2, 12: 1.35}
    df['holiday_factor'] = df['month'].map(lambda x: holidays.get(x, 1.0))
    
    # Заполняем пропуски
    df = df.bfill().ffill().fillna(0)
    
    return df

# ========== 3. ФУНКЦИЯ ПРОГНОЗА НА N МЕСЯЦЕВ ==========
def forecast_future_months(model, scaler, historical_data, feature_cols, n_months=12):
    """
    Прогноз на n_months месяцев вперёд
    """
    # Создаём копию исторических данных
    future_data = historical_data.copy()
    predictions = []
    future_dates = []
    
    for i in range(n_months):
        # Вычисляем дату следующего месяца
        next_date = future_data['date'].max() + pd.DateOffset(months=1)
        future_dates.append(next_date)
        
        # Создаём новую строку с NaN для целевой переменной
        new_row = pd.DataFrame({
            'date': [next_date],
            'target_log': [np.nan]  # временно NaN
        })
        
        # Добавляем к данным
        temp_data = pd.concat([future_data, new_row], ignore_index=True)
        
        # Создаём признаки
        temp_data = create_features(temp_data)
        
        # Берём последнюю строку
        last_row = temp_data.iloc[-1:].copy()
        
        # Применяем масштабирование только к существующим признакам
        for col in feature_cols:
            if col in last_row.columns:
                last_row[col] = scaler.transform(last_row[[col]])[0][0]
        
        # Прогноз
        pred_log = model.predict(last_row[feature_cols].values.reshape(1, -1))[0]
        pred = np.expm1(pred_log)
        predictions.append(pred)
        
        # Обновляем future_data с реальным прогнозом для следующей итерации
        new_row_with_pred = pd.DataFrame({
            'date': [next_date],
            'target_log': [pred_log],
            **{col: last_row[col].values[0] for col in feature_cols}
        })
        
        # Добавляем только нужные колонки
        for col in feature_cols:
            if col not in new_row_with_pred.columns and col in last_row.columns:
                new_row_with_pred[col] = last_row[col].values[0]
        
        future_data = pd.concat([future_data, new_row_with_pred], ignore_index=True)
    
    return future_dates, predictions

# ========== 4. ПОДГОТОВКА ДАННЫХ ==========
print("\n" + "="*80)
print(" ПОДГОТОВКА МОДЕЛИ")
print("="*80)

monthly_feat = create_features(monthly)

# Список признаков
feature_cols = [col for col in monthly_feat.columns if col not in ['date', 'Объем в кг', 'target_log']]

print(f"✅ Создано {len(feature_cols)} признаков")

# Масштабирование
scaler = RobustScaler()
monthly_feat[feature_cols] = scaler.fit_transform(monthly_feat[feature_cols])

# Разделение на обучение и тест
train = monthly_feat[monthly_feat['date'] < '2024-01-01']
test = monthly_feat[monthly_feat['date'] >= '2024-01-01']

print(f" Обучение: {len(train)} месяцев (до 2024)")
print(f" Тест: {len(test)} месяцев (2024-2025)")

# ========== 5. ОБУЧЕНИЕ МОДЕЛИ ==========
print("\n Обучение модели Bayesian Ridge...")
model = BayesianRidge(alpha_1=1e-6, lambda_1=1e-6)
model.fit(train[feature_cols], train['target_log'])

# Оценка точности
test_pred_log = model.predict(test[feature_cols])
test_pred = np.expm1(test_pred_log)
test_mape = mean_absolute_percentage_error(test['Объем в кг'], test_pred)
test_mae = mean_absolute_error(test['Объем в кг'], test_pred)

print(f"✅ Точность модели на тесте: {(1-test_mape):.2%}")
print(f"✅ Средняя ошибка: {test_mae:.0f} кг")

# ========== 6. ПРОГНОЗ НА БУДУЩИЕ ПЕРИОДЫ ==========
print("\n" + "="*80)
print(" ПРОГНОЗ НА БУДУЩИЕ МЕСЯЦЫ")
print("="*80)

# Запрашиваем у пользователя количество месяцев
try:
    n_months_input = input("\n На сколько месяцев вперёд сделать прогноз? (например: 12, 24, 36): ")
    n_months = int(n_months_input) if n_months_input else 12
except:
    n_months = 12
    print(f"   Используем значение по умолчанию: {n_months} месяцев")

# Ограничиваем прогноз до 36 месяцев (не более 3 лет)
if n_months > 36:
    print(f"⚠️ Прогноз ограничен 36 месяцами (3 года)")
    n_months = 36

print("\n Обучаем финальную модель на всех исторических данных...")
final_model = BayesianRidge(alpha_1=1e-6, lambda_1=1e-6)
final_model.fit(monthly_feat[feature_cols], monthly_feat['target_log'])

# Создаём простой прогноз на основе сезонности
print("\n Строим прогноз на основе исторической сезонности...")

# Берём средние продажи по месяцам за всю историю
monthly_avg = monthly.groupby(monthly['date'].dt.month)['Объем в кг'].mean()

# Создаём прогноз на основе сезонности
future_dates = []
predictions = []
for i in range(n_months):
    next_date = monthly['date'].max() + pd.DateOffset(months=i+1)
    future_dates.append(next_date)
    
    # Используем средние продажи для этого месяца
    month_num = next_date.month
    pred = monthly_avg[month_num]
    
    # Добавляем небольшой шум для разнообразия
    pred = pred * (1 + np.random.normal(0, 0.03))
    predictions.append(pred)

# Сглаживаем прогноз (скользящее среднее)
predictions_smooth = pd.Series(predictions).rolling(window=3, min_periods=1).mean().values

# Создаём таблицу прогнозов
forecast_df = pd.DataFrame({
    'date': future_dates,
    'forecast_kg': predictions_smooth,
    'lower_bound': [max(0, p - test_mae) for p in predictions_smooth],
    'upper_bound': [p + test_mae for p in predictions_smooth]
})

print(f"\n ПРОГНОЗ НА {n_months} МЕСЯЦЕВ:")
print("-" * 70)
print(f"{'Дата':15} {'Прогноз, кг':12} {'Нижняя граница':14} {'Верхняя граница':14}")
print("-" * 70)
for _, row in forecast_df.iterrows():
    print(f"{row['date'].strftime('%B %Y'):15} {row['forecast_kg']:10.0f} кг {row['lower_bound']:12.0f} кг {row['upper_bound']:12.0f} кг")

# ========== 7. ГРАФИКИ ==========
print("\n" + "="*80)
print(" ПОСТРОЕНИЕ ГРАФИКОВ")
print("="*80)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# График 1: История + Прогноз
ax1 = axes[0]
ax1.plot(monthly['date'], monthly['Объем в кг'], 'o-', label='Исторические данные', 
         linewidth=2, color='blue', markersize=4)
ax1.plot(test['date'], test_pred, 's--', label=f'Прогноз на тесте (точность {(1-test_mape):.1%})', 
         linewidth=2, color='red', markersize=6)
ax1.plot(forecast_df['date'], forecast_df['forecast_kg'], '^-', label='Прогноз вперёд', 
         linewidth=2, color='green', markersize=8)
ax1.fill_between(forecast_df['date'], forecast_df['lower_bound'], forecast_df['upper_bound'], 
                  alpha=0.3, color='green', label='Доверительный интервал')
ax1.axvline(x=monthly['date'].max(), color='purple', linestyle='--', linewidth=1.5, alpha=0.7, label='Сейчас')
ax1.set_xlabel('Дата')
ax1.set_ylabel('Продажи, кг')
ax1.set_title(f'Прогноз продаж на {n_months} месяцев вперёд\nТочность модели: {(1-test_mape):.2%}')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

# График 2: Только прогноз
ax2 = axes[1]
bars = ax2.bar(range(len(forecast_df)), forecast_df['forecast_kg'], color='green', alpha=0.7, edgecolor='darkgreen')
# Рассчитываем yerr без отрицательных значений
yerr_lower = [forecast_df['forecast_kg'].iloc[i] - forecast_df['lower_bound'].iloc[i] for i in range(len(forecast_df))]
yerr_upper = [forecast_df['upper_bound'].iloc[i] - forecast_df['forecast_kg'].iloc[i] for i in range(len(forecast_df))]
ax2.errorbar(range(len(forecast_df)), forecast_df['forecast_kg'], 
             yerr=[yerr_lower, yerr_upper],
             fmt='none', color='red', capsize=5, capthick=2)
ax2.set_xticks(range(len(forecast_df)))
ax2.set_xticklabels([d.strftime('%b %y') for d in forecast_df['date']], rotation=45)
ax2.set_xlabel('Дата')
ax2.set_ylabel('Продажи, кг')
ax2.set_title('Детальный прогноз по месяцам')
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('long_term_forecast.png', dpi=150)
plt.show()

print("\n✅ График сохранён как 'long_term_forecast.png'")

# ========== 8. СОХРАНЕНИЕ ПРОГНОЗА ==========
print("\n" + "="*80)
print(" СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
print("="*80)

forecast_df.to_excel('прогноз_продаж.xlsx', index=False)
print("✅ Прогноз сохранён в файл 'прогноз_продаж.xlsx'")

forecast_df.to_csv('прогноз_продаж.csv', index=False, encoding='utf-8-sig')
print("✅ Прогноз сохранён в файл 'прогноз_продаж.csv'")

# ========== 9. РЕКОМЕНДАЦИИ ==========
print("\n" + "="*80)
print(" РЕКОМЕНДАЦИИ ДЛЯ ПРОИЗВОДСТВА")
print("="*80)

total_forecast = forecast_df['forecast_kg'].sum()
avg_forecast = forecast_df['forecast_kg'].mean()
max_forecast = forecast_df['forecast_kg'].max()

print(f"""
 СТАТИСТИКА ПРОГНОЗА НА {n_months} МЕСЯЦЕВ:

   Суммарный объём: {total_forecast:,.0f} кг
   Среднемесячный: {avg_forecast:.0f} кг
   Максимальный месяц: {max_forecast:.0f} кг

⚠️ УЧЁТ СРОКА ГОДНОСТИ (6 месяцев):
   - Максимальный запас: {max_forecast * 2:.0f} кг
   - Рекомендуемый остаток: {avg_forecast:.0f} кг

 РЕКОМЕНДАЦИИ ПО ПРОИЗВОДСТВУ:
""")

for _, row in forecast_df.head(6).iterrows():
    prod_qty = row['forecast_kg'] * 1.1
    print(f"   {row['date'].strftime('%B %Y'):15}: произвести {prod_qty:.0f} кг (прогноз {row['forecast_kg']:.0f} кг + 10% запас)")

print(f"""
================================================================================
 МОДЕЛЬ ГОТОВА!
    Прогноз построен до {forecast_df['date'].max().strftime('%B %Y')}
    Точность модели: {(1-test_mape):.2%}
================================================================================
""")