"""
Project: E-commerce Furniture Dataset 2024 – EDA & Predictive Modeling
Domain: Data Analyst
Difficulty: Beginner
Tools: Python, Pandas, Matplotlib, Seaborn, Scikit-learn
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings, os

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid", palette="muted")

OUTPUT_DIR = "/home/claude/projects/Project2_EcommerceFurniture/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# STEP 1: GENERATE REALISTIC SYNTHETIC DATASET (AliExpress style)
# ─────────────────────────────────────────────────────────────
np.random.seed(42)
n = 2000

product_types = [
    "Dresser For Bedroom With Fabric Drawers",
    "Outdoor Patio Conversation Set 4 Pieces",
    "Modern Accent Chair Upholstered Tufted",
    "Computer Desk Simple Household Wood",
    "Sofa Sectional L-Shaped Living Room",
    "Dining Table Set with 4 Chairs",
    "Bookshelf 5 Tier Wood Display Shelf",
    "Platform Bed Frame Queen Size",
    "Office Chair Ergonomic Mesh",
    "Nightstand with 2 Drawers Bedside Table",
    "Coffee Table Mid Century Modern",
    "TV Stand Entertainment Center Wood",
    "Wardrobe Closet Organizer with Shelves",
    "Recliner Chair Power Lift Massage",
    "Vanity Desk with Mirror LED Lights",
    "Bar Stool Counter Height Set of 2",
    "Folding Table Portable Plastic",
    "Storage Ottoman Footrest with Lid",
    "Bench Entryway Shoe Storage",
    "Hammock Chair Hanging Swing",
]

product_titles = [f"{np.random.choice(product_types)} Model-{np.random.randint(100,999)}"
                  for _ in range(n)]

# Prices: mostly low-mid range, some high-end
price_base = np.random.lognormal(mean=4.2, sigma=0.8, size=n)
price = np.clip(price_base, 10, 3000).round(2)

# Some items have original (higher) price, some don't
has_original = np.random.random(n) > 0.40
original_price = np.where(has_original,
                           (price * np.random.uniform(1.1, 2.0, n)).round(2),
                           np.nan)

# Sold: inversely related to price with noise, many zeros
sold_base = np.maximum(0,
    (3000 / (price + 10) * np.random.exponential(scale=1.5, size=n)).astype(int))
sold_base = np.where(np.random.random(n) < 0.35, 0, sold_base)
sold = np.minimum(sold_base, 10000)

tag_options = ['Free shipping'] * 94 + ['+Shipping: $5.09'] + ['others'] * 5
tag_weights = np.array([94, 1, 5], dtype=float)
tag_choices = ['Free shipping', '+Shipping: $5.09', 'others']
tag_weights /= tag_weights.sum()
tag_text = np.random.choice(tag_choices, size=n, p=tag_weights)

# 3 missing tags
tag_arr = list(tag_text)
for i in np.random.choice(n, 3, replace=False):
    tag_arr[i] = None

df = pd.DataFrame({
    'productTitle': product_titles,
    'originalPrice': original_price,
    'price': price,
    'sold': sold,
    'tagText': tag_arr,
})

print(f"Dataset shape: {df.shape}")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())

# ─────────────────────────────────────────────────────────────
# STEP 2: DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────────────────────────
# Drop originalPrice (75% missing — as in real dataset)
df.drop('originalPrice', axis=1, inplace=True)

# Simplify tagText
df['tagText'] = df['tagText'].fillna('others')
df['tagText'] = df['tagText'].apply(
    lambda x: x if x in ['Free shipping', '+Shipping: $5.09'] else 'others')

print("\nTag distribution:")
print(df['tagText'].value_counts())

# Feature engineering
df['discount_flag'] = (df['tagText'] == 'Free shipping').astype(int)
df['price_log'] = np.log1p(df['price'])
df['price_bucket'] = pd.cut(df['price'],
    bins=[0,50,150,500,3100],
    labels=['Budget(<$50)','Mid($50-150)','Premium($150-500)','Luxury(>$500)'])

# Encode tagText
le = LabelEncoder()
df['tagText_enc'] = le.fit_transform(df['tagText'])

print(f"\nFinal shape: {df.shape}")
print(df.describe())

# ─────────────────────────────────────────────────────────────
# STEP 3: EDA VISUALIZATIONS
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("E-commerce Furniture – Exploratory Data Analysis", fontsize=16, fontweight='bold')

# 1. Price distribution
sns.histplot(df['price'], bins=40, kde=True, ax=axes[0,0], color='steelblue')
axes[0,0].set_title("Price Distribution"); axes[0,0].set_xlabel("Price ($)")
axes[0,0].set_xlim(0, 800)

# 2. Sold distribution
sns.histplot(df['sold'][df['sold']>0], bins=40, kde=True, ax=axes[0,1], color='darkorange')
axes[0,1].set_title("Units Sold Distribution (excl. zeros)")
axes[0,1].set_xlabel("Units Sold")

# 3. Price vs Sold scatter
sample = df.sample(min(500, len(df)))
axes[1,0].scatter(sample['price'], sample['sold'], alpha=0.35, color='purple', s=12)
axes[1,0].set_title("Price vs Units Sold")
axes[1,0].set_xlabel("Price ($)"); axes[1,0].set_ylabel("Units Sold")
axes[1,0].set_xlim(0, 800)

# 4. Tag distribution
tag_counts = df['tagText'].value_counts()
axes[1,1].pie(tag_counts.values, labels=tag_counts.index, autopct='%1.1f%%',
              colors=['#4CAF50','#FF9800','#2196F3'], startangle=90)
axes[1,1].set_title("Shipping Tag Distribution")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_eda_overview.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig1_eda_overview.png")

# Price bucket analysis
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Price Bucket Analysis", fontsize=14, fontweight='bold')
bucket_counts = df['price_bucket'].value_counts()
sns.barplot(x=bucket_counts.index, y=bucket_counts.values, ax=axes[0], palette='Blues_r')
axes[0].set_title("Apps per Price Bucket"); axes[0].set_xlabel("Price Range")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=15)

bucket_sold = df.groupby('price_bucket', observed=True)['sold'].mean()
sns.barplot(x=bucket_sold.index, y=bucket_sold.values, ax=axes[1], palette='Oranges_r')
axes[1].set_title("Avg Units Sold by Price Bucket"); axes[1].set_xlabel("Price Range")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=15)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_price_buckets.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig2_price_buckets.png")

# Pairplot (free shipping subset)
free_df = df[df['tagText'] == 'Free shipping'][['price','sold']].sample(300)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(free_df['price'], free_df['sold'], alpha=0.4, color='teal', s=15)
ax.set_title("Price vs Sold – Free Shipping Items", fontsize=13, fontweight='bold')
ax.set_xlabel("Price ($)"); ax.set_ylabel("Units Sold")
ax.set_xlim(0, 800)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_freeshipping_scatter.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig3_freeshipping_scatter.png")

# ─────────────────────────────────────────────────────────────
# STEP 4: PREDICTIVE MODELING
# ─────────────────────────────────────────────────────────────
X = df[['price', 'price_log', 'discount_flag', 'tagText_enc']]
y = df['sold']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print(f"\nLinear Regression  — MSE: {mse_lr:.2f}  R²: {r2_lr:.4f}")
print(f"Random Forest      — MSE: {mse_rf:.2f}  R²: {r2_rf:.4f}")

# Model comparison plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Model Evaluation – Predicting Units Sold", fontsize=14, fontweight='bold')

for ax, y_pred, label, color in zip(
    axes, [y_pred_lr, y_pred_rf],
    ['Linear Regression', 'Random Forest'], ['steelblue', 'darkorange']):
    ax.scatter(y_test, y_pred, alpha=0.35, color=color, s=12)
    mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5)
    ax.set_title(f"{label}\nMSE={mean_squared_error(y_test,y_pred):.1f}  R²={r2_score(y_test,y_pred):.3f}")
    ax.set_xlabel("Actual Sold"); ax.set_ylabel("Predicted Sold")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_model_eval.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig4_model_eval.png")

# Feature importance
fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 4))
fi.plot(kind='barh', ax=ax, color='steelblue')
ax.set_title("Random Forest – Feature Importance", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig5_feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig5_feature_importance.png")

print("\nAll outputs saved successfully!")
