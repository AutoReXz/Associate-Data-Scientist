"""
Analisis Data Diabetes - Rumah Sakit XYZ
Data Scientist: Prediksi Dini Risiko Diabetes pada Pasien Perempuan Dewasa
Dataset: Pima Indians Diabetes Database
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi plot
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

def load_and_explore_data():
    """
    Memuat dan melakukan eksplorasi awal data diabetes
    """
    print("="*80)
    print("ANALISIS DATA DIABETES - RUMAH SAKIT XYZ")
    print("Prediksi Dini Risiko Diabetes pada Pasien Perempuan Dewasa")
    print("="*80)
    
    # Memuat data
    df = pd.read_csv('diabetes.csv')
    
    print("\n1. INFORMASI UMUM DATASET")
    print("-" * 40)
    print(f"Jumlah baris: {df.shape[0]}")
    print(f"Jumlah kolom: {df.shape[1]}")
    print(f"\nKolom dalam dataset:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i}. {col}")
    
    print(f"\n5 baris pertama data:")
    print(df.head())
    
    print(f"\nInformasi tipe data:")
    print(df.info())
    
    return df

def descriptive_statistics(df):
    """
    Menghitung dan menampilkan statistik deskriptif untuk fitur Glucose, BMI, dan Age
    """
    print("\n" + "="*80)
    print("1. ANALISIS DATA - STATISTIK DESKRIPTIF")
    print("="*80)
    
    # Fokus pada fitur yang diminta: Glucose, BMI, Age
    features = ['Glucose', 'BMI', 'Age']
    
    print("\na. Statistik Deskriptif untuk fitur Glucose, BMI, dan Age:")
    print("-" * 60)
    
    stats = df[features].describe()
    print(stats.round(2))
    
    # Statistik tambahan
    print(f"\nStatistik Tambahan:")
    print("-" * 30)
    for feature in features:
        print(f"\n{feature}:")
        print(f"  - Rata-rata: {df[feature].mean():.2f}")
        print(f"  - Median: {df[feature].median():.2f}")
        print(f"  - Standar Deviasi: {df[feature].std():.2f}")
        print(f"  - Range: {df[feature].min():.2f} - {df[feature].max():.2f}")
        print(f"  - Missing values: {df[feature].isnull().sum()}")
    
    return stats

def diabetes_proportion(df):
    """
    Menampilkan proporsi pasien diabetes dan tidak diabetes
    """
    print("\nb. Proporsi Pasien Diabetes dan Tidak Diabetes:")
    print("-" * 50)
    
    # Hitung proporsi
    diabetes_counts = df['Outcome'].value_counts()
    diabetes_props = df['Outcome'].value_counts(normalize=True) * 100
    
    print(f"Jumlah pasien:")
    print(f"  - Tidak Diabetes (0): {diabetes_counts[0]} orang ({diabetes_props[0]:.1f}%)")
    print(f"  - Diabetes (1): {diabetes_counts[1]} orang ({diabetes_props[1]:.1f}%)")
    print(f"  - Total: {diabetes_counts.sum()} orang")
    
    return diabetes_counts, diabetes_props

def create_visualizations(df):
    """
    Membuat visualisasi data sesuai permintaan
    """
    print("\n" + "="*80)
    print("2. VISUALISASI DATA")
    print("="*80)
    
    # Setup untuk subplot
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Analisis Data Diabetes - Rumah Sakit XYZ', fontsize=16, fontweight='bold')
    
    # a. Histogram distribusi umur pasien
    print("\na. Membuat histogram distribusi umur pasien...")
    axes[0, 0].hist(df['Age'], bins=20, color='skyblue', alpha=0.7, edgecolor='black')
    axes[0, 0].set_title('Distribusi Umur Pasien', fontweight='bold')
    axes[0, 0].set_xlabel('Umur (tahun)')
    axes[0, 0].set_ylabel('Frekuensi')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Tambahkan statistik pada histogram
    mean_age = df['Age'].mean()
    axes[0, 0].axvline(mean_age, color='red', linestyle='--', linewidth=2, 
                       label=f'Rata-rata: {mean_age:.1f} tahun')
    axes[0, 0].legend()
    
    # b. Bar chart jumlah pasien diabetes vs tidak diabetes
    print("b. Membuat bar chart jumlah pasien diabetes vs tidak diabetes...")
    diabetes_counts = df['Outcome'].value_counts()
    labels = ['Tidak Diabetes', 'Diabetes']
    colors = ['lightgreen', 'salmon']
    
    bars = axes[0, 1].bar(labels, diabetes_counts.values, color=colors, alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('Jumlah Pasien Diabetes vs Tidak Diabetes', fontweight='bold')
    axes[0, 1].set_ylabel('Jumlah Pasien')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Tambahkan nilai di atas bar
    for bar, count in zip(bars, diabetes_counts.values):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                        str(count), ha='center', va='bottom', fontweight='bold')
    
    # Visualisasi tambahan: Distribusi Glucose berdasarkan outcome
    print("c. Membuat visualisasi tambahan - Distribusi Glucose berdasarkan Diabetes...")
    df[df['Outcome']==0]['Glucose'].hist(bins=20, alpha=0.7, label='Tidak Diabetes', 
                                         color='lightgreen', ax=axes[1, 0])
    df[df['Outcome']==1]['Glucose'].hist(bins=20, alpha=0.7, label='Diabetes', 
                                         color='salmon', ax=axes[1, 0])
    axes[1, 0].set_title('Distribusi Glucose berdasarkan Status Diabetes', fontweight='bold')
    axes[1, 0].set_xlabel('Glucose Level')
    axes[1, 0].set_ylabel('Frekuensi')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Visualisasi tambahan: BMI vs Age dengan outcome
    print("d. Membuat scatter plot BMI vs Age berdasarkan status diabetes...")
    diabetes_yes = df[df['Outcome'] == 1]
    diabetes_no = df[df['Outcome'] == 0]
    
    axes[1, 1].scatter(diabetes_no['Age'], diabetes_no['BMI'], alpha=0.6, 
                       color='lightgreen', label='Tidak Diabetes', s=50)
    axes[1, 1].scatter(diabetes_yes['Age'], diabetes_yes['BMI'], alpha=0.6, 
                       color='salmon', label='Diabetes', s=50)
    axes[1, 1].set_title('BMI vs Age berdasarkan Status Diabetes', fontweight='bold')
    axes[1, 1].set_xlabel('Age (tahun)')
    axes[1, 1].set_ylabel('BMI')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('diabetes_analysis_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nVisualisasi telah disimpan sebagai 'diabetes_analysis_visualization.png'")

def correlation_analysis(df):
    """
    Analisis korelasi antar variabel
    """
    print("\n" + "="*80)
    print("3. ANALISIS KORELASI")
    print("="*80)
    
    # Hitung korelasi
    correlation_matrix = df.corr()
    
    # Fokus pada korelasi dengan outcome diabetes
    outcome_corr = correlation_matrix['Outcome'].sort_values(ascending=False)
    
    print("\nKorelasi setiap fitur dengan Outcome (Diabetes):")
    print("-" * 50)
    for feature, corr in outcome_corr.items():
        if feature != 'Outcome':
            print(f"{feature:25}: {corr:6.3f}")
    
    # Visualisasi heatmap korelasi
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f')
    plt.title('Heatmap Korelasi Antar Variabel', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return correlation_matrix

def build_decision_tree_model(df):
    """
    Membangun model Decision Tree untuk prediksi diabetes
    """
    print("\n" + "="*80)
    print("4. MODEL PREDIKSI DECISION TREE")
    print("="*80)
    
    # Persiapan data
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    print(f"\nFitur yang digunakan: {list(X.columns)}")
    print(f"Target variable: Outcome (0=Tidak Diabetes, 1=Diabetes)")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                        random_state=42, stratify=y)
    
    print(f"\nPembagian data:")
    print(f"  - Data training: {X_train.shape[0]} sampel")
    print(f"  - Data testing: {X_test.shape[0]} sampel")
    
    # Build model
    dt_model = DecisionTreeClassifier(random_state=42, max_depth=5, min_samples_split=20)
    dt_model.fit(X_train, y_train)
    
    # Prediksi
    y_pred = dt_model.predict(X_test)
    
    # Evaluasi model
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nHasil Evaluasi Model:")
    print("-" * 30)
    print(f"Akurasi: {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Tidak Diabetes', 'Diabetes']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Tidak Diabetes', 'Diabetes'],
                yticklabels=['Tidak Diabetes', 'Diabetes'])
    plt.title('Confusion Matrix - Decision Tree Model', fontweight='bold')
    plt.xlabel('Prediksi')
    plt.ylabel('Aktual')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': dt_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f"\nTingkat Kepentingan Fitur (Feature Importance):")
    print("-" * 45)
    for idx, row in feature_importance.iterrows():
        print(f"{row['Feature']:25}: {row['Importance']:.3f}")
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance, x='Importance', y='Feature', palette='viridis')
    plt.title('Feature Importance - Decision Tree Model', fontweight='bold')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return dt_model, accuracy, feature_importance

def generate_summary_report(df, stats, diabetes_counts, diabetes_props, correlation_matrix, 
                          dt_model, accuracy, feature_importance):
    """
    Generate laporan ringkasan analisis
    """
    print("\n" + "="*80)
    print("LAPORAN RINGKASAN ANALISIS DATA DIABETES")
    print("RUMAH SAKIT XYZ")
    print("="*80)
    
    print(f"""
RINGKASAN DATASET:
- Total pasien yang dianalisis: {df.shape[0]} orang
- Rentang usia: {df['Age'].min():.0f} - {df['Age'].max():.0f} tahun
- Rata-rata usia: {df['Age'].mean():.1f} tahun
- Prevalensi diabetes: {diabetes_props[1]:.1f}%

STATISTIK KUNCI (Glucose, BMI, Age):
- Glucose rata-rata: {df['Glucose'].mean():.1f} mg/dL
- BMI rata-rata: {df['BMI'].mean():.1f}
- Age rata-rata: {df['Age'].mean():.1f} tahun

FAKTOR RISIKO UTAMA (berdasarkan korelasi dengan diabetes):
""")
    
    # Top 3 faktor risiko
    outcome_corr = correlation_matrix['Outcome'].sort_values(ascending=False)
    top_factors = outcome_corr.drop('Outcome').head(3)
    
    for i, (factor, corr) in enumerate(top_factors.items(), 1):
        print(f"{i}. {factor}: korelasi {corr:.3f}")
    
    print(f"""
PERFORMA MODEL DECISION TREE:
- Akurasi: {accuracy:.1%}
- Fitur paling penting: {feature_importance.iloc[0]['Feature']}

REKOMENDASI:
1. Fokus screening pada pasien dengan {feature_importance.iloc[0]['Feature']} tinggi
2. Monitoring ketat untuk pasien dengan {top_factors.index[0]} > {df[top_factors.index[0]].mean():.1f}
3. Program pencegahan untuk kelompok usia {df['Age'].quantile(0.75):.0f}+ tahun
""")

def main():
    """
    Fungsi utama untuk menjalankan seluruh analisis
    """
    # 1. Load dan eksplorasi data
    df = load_and_explore_data()
    
    # 2. Analisis statistik deskriptif
    stats = descriptive_statistics(df)
    diabetes_counts, diabetes_props = diabetes_proportion(df)
    
    # 3. Visualisasi data
    create_visualizations(df)
    
    # 4. Analisis korelasi
    correlation_matrix = correlation_analysis(df)
    
    # 5. Model Decision Tree
    dt_model, accuracy, feature_importance = build_decision_tree_model(df)
    
    # 6. Laporan ringkasan
    generate_summary_report(df, stats, diabetes_counts, diabetes_props, 
                          correlation_matrix, dt_model, accuracy, feature_importance)
    
    print(f"\n" + "="*80)
    print("ANALISIS SELESAI!")
    print("File yang dihasilkan:")
    print("- diabetes_analysis_visualization.png")
    print("- correlation_heatmap.png") 
    print("- confusion_matrix.png")
    print("- feature_importance.png")
    print("="*80)

if __name__ == "__main__":
    main()
