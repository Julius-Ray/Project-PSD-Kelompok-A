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
