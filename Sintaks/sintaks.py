## 1. Import Library dan Memuat Data
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.feature_selection import mutual_info_classif


pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')
RANDOM_STATE = 42

# Upload file Pumpkin_Seeds_Dataset.xlsx ke Colab
from google.colab import files
uploaded = files.upload()

df = pd.read_excel('Pumpkin_Seeds_Dataset.xlsx', sheet_name='Pumpkin_Seeds_Dataset')

print('Jumlah observasi:', df.shape[0])
print('Jumlah variabel :', df.shape[1])
print()

print(df['Class'].value_counts())
print()
print(df['Class'].value_counts(normalize=True).round(3))

## 2. Penelaahan Data
display(df.head())
print('Ukuran data  :', df.shape)

df.info()

df.dtypes

num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(exclude="number").columns.tolist()
print("Variabel numerik  (%d):" % len(num_cols), num_cols)
print("Variabel kategorik (%d):" % len(cat_cols), cat_cols)

df.describe().T

df.describe(include="object")

# Variabel kategorik turunan: kelompok ukuran biji berdasarkan tertil Major_Axis_Length sebagai pengganti Area
df["Ukuran_Biji"] = pd.qcut(df["Major_Axis_Length"], q=3, labels=["Kecil", "Sedang", "Besar"])

#Bar Chart
df["Class"].value_counts().plot(kind="bar", color="lavender", edgecolor="black")
plt.xlabel("Jenis Biji (Class)")
plt.ylabel("Frekuensi")
plt.title("Distribusi Jenis Biji Labu")
plt.xticks(rotation=0)
plt.show()

df["Ukuran_Biji"].value_counts().plot(kind="bar", color="lavender", edgecolor="black")
plt.xlabel("Ukuran Biji")
plt.ylabel("Frekuensi")
plt.title("Distribusi Ukuran Biji Labu")
plt.xticks(rotation=0)
plt.show()

print(df["Class"].value_counts(), "\n")
print(df["Ukuran_Biji"].value_counts())

#Scatter Plot menggunakan variabel yang tersedia di dataset
df.plot.scatter(x="Equiv_Diameter", y="Major_Axis_Length", figsize=(10, 6), alpha=0.4, s=20)
plt.xlabel("Equiv Diameter")
plt.ylabel("Major Axis Length")
plt.title("Hubungan Equiv Diameter dan Major Axis Length")
plt.show()

df.plot.scatter(x="Eccentricity", y="Compactness", figsize=(10, 6), alpha=0.4, s=20)
plt.xlabel("Eccentricity")
plt.ylabel("Compactness")
plt.title("Hubungan Eccentricity dan Compactness")
plt.show()

#Matriks Korelasi Pearson (seluruh variabel numerik)
# Filter secara dinamis hanya kolom yang bertipe numerik asli (mengabaikan kolom kategori seperti Ukuran_Biji)
kolom_numerik_aktual = df.select_dtypes(include=["number"]).columns
corr = df[kolom_numerik_aktual].corr(method="pearson")
print(corr.round(3))

#Visualisasi Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(
    corr,
    annot=True,
    cmap="RdBu",
    fmt=".2f",
    vmin=-1, vmax=1,
    cbar_kws={'label': 'Koefisien Korelasi'},
    linewidths=0
)

plt.title("Matriks Korelasi Variabel Numerik")
plt.tight_layout()
plt.show()

#Boxplot menggunakan variabel yang ada di dataset
classes = df["Class"].unique().tolist()
colors = ["snow", "grey"]

for var in ["Major_Axis_Length", "Eccentricity"]:
    data = [df[df["Class"] == c][var] for c in classes]
    plt.figure(figsize=(10, 6))
    box = plt.boxplot(data, patch_artist=True, tick_labels=classes)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
    plt.xlabel("Jenis Biji (Class)")
    plt.ylabel(var)
    plt.title(f"{var} berdasarkan Jenis Biji")
    plt.show()

# Ringkasan per kelompok dan jumlah nilai ekstrem (aturan 1,5 x IQR)
print(df.groupby("Class")[["Major_Axis_Length", "Eccentricity"]].agg(["median", "mean", "std"]).round(3))
for v in ["Major_Axis_Length", "Eccentricity"]:
    for c, g in df.groupby("Class")[v]:
        q1, q3 = g.quantile([0.25, 0.75]); iqr = q3 - q1
        n = ((g < q1 - 1.5*iqr) | (g > q3 + 1.5*iqr)).sum()
        print(f"{v:18s} | {c:14s} | IQR = {iqr:10.3f} | outlier = {n}")

## 3. Validasi Data
#Informasi dataset
print(f"Jumlah Baris: {df.shape[0]}, Jumlah Kolom: {df.shape[1]}\n")
print(df.dtypes)

missing = df.isna().sum().sort_values(ascending=False)
print("Jumlah Missing Value:")
display(missing)

duplikat = df.duplicated().sum()
print("Jumlah duplikat:")
print(duplikat)

#mengidentifikasi variabel kategorik
cat_cols = df.select_dtypes(include="object").columns
print("Variabel kategorik:")
print(cat_cols)
#mengecek konsistensi kategori
for col in cat_cols:
  print(f"\nVariabel: {col}")
  print(df[col].value_counts(dropna=False))

num_cols = ['Major_Axis_Length', 'Minor_Axis_Length', 'Equiv_Diameter',
            'Eccentricity', 'Solidity', 'Extent', 'Compactness']
print(df[num_cols].describe().T[['min', 'mean', 'max', 'std']])

# Cek aturan logika/fisik dataset
invalid_axis = df[df['Major_Axis_Length'] < df['Minor_Axis_Length']]
invalid_ratio = df[(df[['Eccentricity', 'Solidity', 'Extent', 'Compactness']] < 0).any(axis=1) |
                   (df[['Eccentricity', 'Solidity', 'Extent', 'Compactness']] > 1).any(axis=1)]
invalid_non_positive = df[(df[['Major_Axis_Length', 'Minor_Axis_Length', 'Equiv_Diameter']] <= 0).any(axis=1)]

print(f"\nAnomali Major < Minor Axis: {len(invalid_axis)} baris")
print(f"Anomali Rasio di luar [0, 1]: {len(invalid_ratio)} baris")
print(f"Anomali Dimensi <= 0: {len(invalid_non_positive)} baris")

## 4. Pembersihan Data

## 5. Penentuan Objek Data

## 6. Mengonstruksi Data

## 7. Penentuan Label Data

## 8. Pemodelan Data
# Melakukan encoding pada label target kelas
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Membagi data menjadi Data Latih (Train) dan Data Uji (Test) yang sama untuk kedua model
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Melakukan Standardisasi Fitur agar skala data seragam
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Jumlah data latih : {X_train.shape[0]} baris")
print(f"Jumlah data uji   : {X_test.shape[0]} baris")

# Membangun dan Melatih Kedua Model Klasifikasi
# Model 1: Logistic Regression
log_reg = LogisticRegression(random_state=RANDOM_STATE)
log_reg.fit(X_train_scaled, y_train)
# Menampilkan Hasil Prediksi
y_pred_logreg = log_reg.predict(X_test_scaled)

# Model 2: Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_features='sqrt',
    bootstrap=True,
    random_state=42
)
rf_model.fit(X_train_scaled, y_train)
# Menampilkan Hasil Prediksi
y_pred_rf = rf_model.predict(X_test_scaled)

# Mengembalikan nilai prediksi numerik ke label kelas aslinya
y_pred_logreg_labels = le.inverse_transform(y_pred_logreg)
y_pred_rf_labels = le.inverse_transform(y_pred_rf)
y_test_labels = le.inverse_transform(y_test)

# Membuat DataFrame perbandingan 10 data uji pertama
comparison_df = pd.DataFrame({
    'Kelas Aktual': y_test_labels[:10],
    'Prediksi (Logistic Regression)': y_pred_logreg_labels[:10],
    'Prediksi (Random Forest)': y_pred_rf_labels[:10]
})

print("Perbandingan Hasil Prediksi pada 10 Data Uji Pertama:")
display(comparison_df)

from sklearn.tree import plot_tree
# Visualisasi Salah Satu Pohon Keputusan (Decision Tree) di dalam Random Forest
# Karena Random Forest terdiri dari banyak pohon (n_estimators=100)
plt.figure(figsize=(20, 10))
plot_tree(
    rf_model.estimators_[0], # Mengambil pohon pertama dari 100 pohon
    feature_names=X.columns,
    class_names=['Kelas 0', 'Kelas 1'],
    filled=True,
    rounded=True,
    max_depth=3 # Dibatasi kedalamannya agar gambar tetap terbaca jelas
)
plt.title("Visualisasi Struktur Salah Satu Pohon Keputusan di dalam Random Forest", fontsize=16)
plt.show()

#Hyperparameter Tuning
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

# Tentukan ruang pencarian (grid) parameter untuk membatasi kompleksitas pohon
param_grid = {
    'n_estimators': [50, 100, 200],             # Jumlah pohon
    'max_depth': [10, 20],           # Membatasi kedalaman maksimum pohon (mencegah overfitting)
    'min_samples_split': [5, 10],      # Jumlah minimum sampel untuk memecah node
    'min_samples_leaf': [2, 4],        #Jumlah minimum sampel yang harus ada pada leaf node
    'max_features': ['sqrt', 'log2', 0.5]           # Batasi jumlah fitur per split
}

# Inisialisasi base model Random Forest
rf = RandomForestClassifier(random_state=42, class_weight='balanced')

# Gunakan StratifiedKFold agar proporsi kelas seimbang di setiap fold
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring_metrics = {
    'accuracy': 'accuracy',
    'precision': 'precision',
    'recall': 'recall',
    'f1': 'f1'
}
# Inisialisasi RandomizedSearchCV (lebih cepat dari GridSearchCV untuk ruang parameter besar)
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=20,          
    cv=cv_strategy,
    scoring=scoring_metrics, # Sesuaikan dengan metrik evaluasi
    refit='accuracy',
    random_state=42,
    n_jobs=-1,          
    verbose=1
)

# Lakukan proses fitting tuning pada data latih
print("Menjalankan Hyperparameter Tuning...")
random_search.fit(X_train_scaled, y_train)

# Ambil model terbaik hasil tuning
best_rf_model = random_search.best_estimator_

print("Kombinasi Hyperparameter Terbaik:")
print(random_search.best_params_)
print(f"Skor Terbaik Berdasarkan Metrik Acuan: {random_search.best_score_:.4f}")

# Mengubah hasil cv_results_ menjadi tabel agar mudah dilihat
results_df = pd.DataFrame(random_search.cv_results_)

# Menampilkan kolom skor rata-rata untuk masing-masing metrik
kolom_metrik = [
    'mean_test_accuracy',
    'mean_test_precision',
    'mean_test_recall',
    'mean_test_f1'
]

print("Skor rata-rata untuk setiap metrik pada kombinasi terbaik:")
print(results_df.loc[random_search.best_index_, kolom_metrik])

## 9. Evaluasi Pemodelan
