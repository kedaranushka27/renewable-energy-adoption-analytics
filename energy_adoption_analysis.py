"""
Renewable Energy Adoption Forecasting & Analytics
==================================================
Predictive regression models + KPI pipeline automation
Author: Anushka Kedar | GitHub Portfolio Project
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

os.makedirs('outputs', exist_ok=True)

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────
np.random.seed(42)
N = 2000

regions = ['Northeast', 'Southeast', 'Midwest', 'Southwest', 'West Coast']
policy_types = ['Tax Credit', 'Net Metering', 'Renewable Portfolio Standard', 'Feed-in Tariff', 'None']
income_levels = ['Low', 'Medium', 'High']

data = pd.DataFrame({
    'region': np.random.choice(regions, N),
    'year': np.random.choice(range(2018, 2025), N),
    'avg_household_income': np.random.normal(65000, 20000, N).clip(20000, 150000),
    'electricity_price_kwh': np.random.uniform(0.08, 0.25, N),
    'solar_incentive_usd': np.random.uniform(0, 5000, N),
    'policy_type': np.random.choice(policy_types, N),
    'urbanization_rate': np.random.uniform(0.3, 0.95, N),
    'avg_sunshine_hours': np.random.uniform(1800, 3200, N),
    'population_density': np.random.uniform(10, 1200, N),
    'prior_year_adoption_rate': np.random.uniform(0.02, 0.35, N),
    'unemployment_rate': np.random.uniform(0.03, 0.12, N),
    'grid_reliability_score': np.random.uniform(60, 99, N),
    'ev_adoption_rate': np.random.uniform(0.01, 0.25, N),
    'education_index': np.random.uniform(0.4, 0.95, N),
})

# Engineer target variable with realistic correlations
data['adoption_rate'] = (
    0.08 * (data['electricity_price_kwh'] / 0.25) +
    0.12 * (data['solar_incentive_usd'] / 5000) +
    0.15 * (data['avg_household_income'] / 150000) +
    0.20 * data['prior_year_adoption_rate'] +
    0.10 * (data['avg_sunshine_hours'] / 3200) +
    0.08 * data['urbanization_rate'] +
    0.07 * data['education_index'] +
    0.05 * data['ev_adoption_rate'] +
    np.random.normal(0, 0.02, N)
).clip(0.01, 0.95)

# Add policy multiplier
policy_boost = {'Tax Credit': 1.15, 'Net Metering': 1.10, 'Renewable Portfolio Standard': 1.08,
                'Feed-in Tariff': 1.12, 'None': 1.00}
data['adoption_rate'] *= data['policy_type'].map(policy_boost)
data['adoption_rate'] = data['adoption_rate'].clip(0.01, 0.95)

print("✅ Dataset generated:", data.shape)
print(data.describe().round(3))

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
le = LabelEncoder()
data['policy_encoded'] = le.fit_transform(data['policy_type'])
data['region_encoded'] = le.fit_transform(data['region'])

data['income_sunshine_interaction'] = (
    data['avg_household_income'] / 150000 * data['avg_sunshine_hours'] / 3200
)
data['price_incentive_ratio'] = data['electricity_price_kwh'] / (data['solar_incentive_usd'] + 1) * 1000
data['affordability_score'] = (
    data['avg_household_income'] / 150000 * 0.6 +
    data['solar_incentive_usd'] / 5000 * 0.4
)
data['momentum_score'] = data['prior_year_adoption_rate'] * (1 + data['year'] - 2018) * 0.1

FEATURES = [
    'avg_household_income', 'electricity_price_kwh', 'solar_incentive_usd',
    'urbanization_rate', 'avg_sunshine_hours', 'prior_year_adoption_rate',
    'unemployment_rate', 'grid_reliability_score', 'ev_adoption_rate',
    'education_index', 'policy_encoded', 'region_encoded',
    'income_sunshine_interaction', 'price_incentive_ratio',
    'affordability_score', 'momentum_score'
]

X = data[FEATURES]
y = data['adoption_rate']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n✅ Train: {X_train.shape}, Test: {X_test.shape}")

# ─────────────────────────────────────────────
# 3. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────
models = {
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=0.001),
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42),
}

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}
for name, model in models.items():
    if name in ['Ridge Regression', 'Lasso Regression']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'predictions': y_pred}
    print(f"\n{name}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")

# ─────────────────────────────────────────────
# 4. FEATURE IMPORTANCE (Best Model)
# ─────────────────────────────────────────────
best_model = models['Gradient Boosting']
feature_importance = pd.DataFrame({
    'feature': FEATURES,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🏆 Top 10 Features (Gradient Boosting):")
print(feature_importance.head(10).to_string(index=False))

# ─────────────────────────────────────────────
# 5. KPI PIPELINE SIMULATION
# ─────────────────────────────────────────────
kpi_df = data.groupby(['region', 'year']).agg(
    avg_adoption_rate=('adoption_rate', 'mean'),
    total_records=('adoption_rate', 'count'),
    max_adoption=('adoption_rate', 'max'),
    avg_incentive=('solar_incentive_usd', 'mean'),
    avg_electricity_price=('electricity_price_kwh', 'mean')
).reset_index()

kpi_df['yoy_change'] = kpi_df.groupby('region')['avg_adoption_rate'].pct_change()
kpi_df.to_csv('outputs/kpi_pipeline_output.csv', index=False)
print("\n✅ KPI pipeline exported → outputs/kpi_pipeline_output.csv")

# ─────────────────────────────────────────────
# 6. VISUALIZATION SUITE
# ─────────────────────────────────────────────
plt.style.use('dark_background')
fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor('#0D1117')

colors = ['#00D4AA', '#FF6B6B', '#FFD93D', '#6BCB77', '#4D96FF']

# Plot 1 - Model Comparison
ax1 = fig.add_subplot(3, 3, 1)
model_names = list(results.keys())
r2_vals = [results[m]['R2'] for m in model_names]
bars = ax1.bar([m.replace(' ', '\n') for m in model_names], r2_vals, color=colors)
ax1.set_title('Model R² Comparison', color='white', fontsize=11, fontweight='bold')
ax1.set_ylim(0, 1)
ax1.set_ylabel('R² Score', color='white')
ax1.tick_params(colors='white', labelsize=7)
ax1.set_facecolor('#161B22')
for bar, val in zip(bars, r2_vals):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.3f}', ha='center', va='bottom', color='white', fontsize=8)

# Plot 2 - Actual vs Predicted
ax2 = fig.add_subplot(3, 3, 2)
y_pred_best = results['Gradient Boosting']['predictions']
ax2.scatter(y_test, y_pred_best, alpha=0.3, color='#00D4AA', s=10)
ax2.plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect Fit')
ax2.set_xlabel('Actual Adoption Rate', color='white')
ax2.set_ylabel('Predicted Adoption Rate', color='white')
ax2.set_title('Actual vs Predicted\n(Gradient Boosting)', color='white', fontsize=11, fontweight='bold')
ax2.tick_params(colors='white')
ax2.set_facecolor('#161B22')
ax2.legend(labelcolor='white', facecolor='#0D1117')

# Plot 3 - Feature Importance
ax3 = fig.add_subplot(3, 3, 3)
top10 = feature_importance.head(10)
ax3.barh(top10['feature'][::-1], top10['importance'][::-1], color='#4D96FF')
ax3.set_title('Top 10 Feature Importances', color='white', fontsize=11, fontweight='bold')
ax3.tick_params(colors='white', labelsize=8)
ax3.set_facecolor('#161B22')

# Plot 4 - Adoption Rate by Region over Time
ax4 = fig.add_subplot(3, 3, 4)
for i, region in enumerate(regions):
    reg_data = kpi_df[kpi_df['region'] == region]
    ax4.plot(reg_data['year'], reg_data['avg_adoption_rate'], marker='o', color=colors[i], label=region, linewidth=2)
ax4.set_title('Adoption Rate by Region Over Time', color='white', fontsize=11, fontweight='bold')
ax4.set_ylabel('Avg Adoption Rate', color='white')
ax4.tick_params(colors='white')
ax4.set_facecolor('#161B22')
ax4.legend(labelcolor='white', facecolor='#0D1117', fontsize=7)

# Plot 5 - Adoption Rate Distribution by Policy Type
ax5 = fig.add_subplot(3, 3, 5)
for i, policy in enumerate(policy_types):
    subset = data[data['policy_type'] == policy]['adoption_rate']
    ax5.hist(subset, bins=30, alpha=0.5, label=policy, color=colors[i % 5])
ax5.set_title('Adoption Rate by Policy Type', color='white', fontsize=11, fontweight='bold')
ax5.tick_params(colors='white')
ax5.set_facecolor('#161B22')
ax5.legend(labelcolor='white', facecolor='#0D1117', fontsize=6)

# Plot 6 - Residual Distribution
ax6 = fig.add_subplot(3, 3, 6)
residuals = y_test.values - y_pred_best
ax6.hist(residuals, bins=50, color='#FFD93D', edgecolor='none', alpha=0.8)
ax6.axvline(x=0, color='#FF6B6B', linewidth=2, linestyle='--')
ax6.set_title('Residual Distribution', color='white', fontsize=11, fontweight='bold')
ax6.set_xlabel('Residuals', color='white')
ax6.tick_params(colors='white')
ax6.set_facecolor('#161B22')

# Plot 7 - Income vs Adoption Rate
ax7 = fig.add_subplot(3, 3, 7)
sc = ax7.scatter(data['avg_household_income'], data['adoption_rate'],
                  c=data['solar_incentive_usd'], cmap='viridis', alpha=0.3, s=5)
plt.colorbar(sc, ax=ax7, label='Solar Incentive ($)')
ax7.set_title('Income vs Adoption\n(colored by Incentive)', color='white', fontsize=11, fontweight='bold')
ax7.set_xlabel('Household Income', color='white')
ax7.set_ylabel('Adoption Rate', color='white')
ax7.tick_params(colors='white')
ax7.set_facecolor('#161B22')

# Plot 8 - YoY Change Heatmap
ax8 = fig.add_subplot(3, 3, 8)
pivot = kpi_df.pivot_table(values='yoy_change', index='region', columns='year').fillna(0)
sns.heatmap(pivot, ax=ax8, cmap='RdYlGn', center=0, annot=True, fmt='.2f', linewidths=0.5,
            cbar_kws={'label': 'YoY Change'})
ax8.set_title('YoY Adoption Change by Region', color='white', fontsize=11, fontweight='bold')
ax8.tick_params(colors='white', labelsize=7)

# Plot 9 - Sunshine vs Adoption Rate
ax9 = fig.add_subplot(3, 3, 9)
for i, region in enumerate(regions):
    subset = data[data['region'] == region]
    ax9.scatter(subset['avg_sunshine_hours'], subset['adoption_rate'],
                label=region, alpha=0.3, s=8, color=colors[i])
ax9.set_title('Sunshine Hours vs Adoption Rate', color='white', fontsize=11, fontweight='bold')
ax9.set_xlabel('Sunshine Hours', color='white')
ax9.set_ylabel('Adoption Rate', color='white')
ax9.tick_params(colors='white')
ax9.set_facecolor('#161B22')
ax9.legend(labelcolor='white', facecolor='#0D1117', fontsize=6)

plt.suptitle('Renewable Energy Adoption Analytics Dashboard', color='white',
             fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('outputs/energy_analytics_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
print("\n✅ Dashboard saved → outputs/energy_analytics_dashboard.png")
plt.close()

# Save model results summary
results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'R2': [results[m]['R2'] for m in results],
    'MAE': [results[m]['MAE'] for m in results],
    'RMSE': [results[m]['RMSE'] for m in results],
})
results_df.to_csv('outputs/model_results.csv', index=False)
data.to_csv('outputs/energy_adoption_data.csv', index=False)
print("\n✅ All outputs saved to outputs/")
