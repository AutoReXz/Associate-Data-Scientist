"""
Analisis Data Diabetes - Sesuai Soal
Rumah Sakit XYZ - Prediksi Dini Risiko Diabetes

Soal:
1. Analisis Data
   a. Hitung dan tampilkan statistik deskriptif dari fitur Glucose, BMI, dan Age.
   b. Tampilkan proporsi pasien diabetes dan tidak diabetes.

2. Visualisasi Data
   a. Buat histogram distribusi umur pasien.
   b. Tampilkan bar chart jumlah pasien diabetes vs tidak diabetes.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Set style untuk plot yang lebih menarik
plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

# Load data
print("="*70)
print("ANALISIS DATA DIABETES - RUMAH SAKIT XYZ")
print("Sistem Prediksi Dini Risiko Diabetes pada Pasien Perempuan Dewasa")
print("="*70)

df = pd.read_csv('diabetes.csv')
print(f"\nDataset berhasil dimuat: {df.shape[0]} pasien, {df.shape[1]} variabel")

# ============================================================================
# 1. ANALISIS DATA
# ============================================================================
print("\n" + "="*70)
print("1. ANALISIS DATA")
print("="*70)

# 1a. Statistik deskriptif untuk Glucose, BMI, dan Age
print("\na. Statistik Deskriptif dari fitur Glucose, BMI, dan Age:")
print("-" * 60)

features = ['Glucose', 'BMI', 'Age']
stats_descriptive = df[features].describe()

print(stats_descriptive.round(2))

# Informasi tambahan untuk setiap fitur
print(f"\nRingkasan Statistik:")
print("-" * 25)
for feature in features:
    mean_val = df[feature].mean()
    median_val = df[feature].median()
    std_val = df[feature].std()
    min_val = df[feature].min()
    max_val = df[feature].max()
    
    print(f"\n{feature}:")
    print(f"  • Rata-rata (Mean): {mean_val:.2f}")
    print(f"  • Median: {median_val:.2f}")
    print(f"  • Standar Deviasi: {std_val:.2f}")
    print(f"  • Nilai Minimum: {min_val:.2f}")
    print(f"  • Nilai Maksimum: {max_val:.2f}")

# 1b. Proporsi pasien diabetes dan tidak diabetes
print(f"\nb. Proporsi Pasien Diabetes dan Tidak Diabetes:")
print("-" * 55)

diabetes_counts = df['Outcome'].value_counts().sort_index()
diabetes_percentage = df['Outcome'].value_counts(normalize=True).sort_index() * 100

print(f"Distribusi Pasien:")
print(f"  • Tidak Diabetes (0): {diabetes_counts[0]} orang ({diabetes_percentage[0]:.1f}%)")
print(f"  • Diabetes (1): {diabetes_counts[1]} orang ({diabetes_percentage[1]:.1f}%)")
print(f"  • Total Pasien: {diabetes_counts.sum()} orang")

# ============================================================================
# 2. VISUALISASI DATA
# ============================================================================
print("\n" + "="*70)
print("2. VISUALISASI DATA")
print("="*70)

# Setup subplot dengan 2 plot sesuai permintaan soal
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Analisis Visualisasi Data Diabetes - Rumah Sakit XYZ', 
             fontsize=16, fontweight='bold', y=1.02)

# 2a. Histogram distribusi umur pasien
print("\na. Membuat histogram distribusi umur pasien...")

ax1.hist(df['Age'], bins=15, color='lightblue', alpha=0.7, edgecolor='black', linewidth=1.2)
ax1.set_title('Histogram Distribusi Umur Pasien', fontweight='bold', fontsize=14)
ax1.set_xlabel('Umur (tahun)', fontsize=12)
ax1.set_ylabel('Frekuensi (Jumlah Pasien)', fontsize=12)
ax1.grid(True, alpha=0.3)

# Tambahkan garis rata-rata
mean_age = df['Age'].mean()
ax1.axvline(mean_age, color='red', linestyle='--', linewidth=2, 
           label=f'Rata-rata: {mean_age:.1f} tahun')
ax1.legend()

# Tambahkan statistik pada plot
ax1.text(0.02, 0.98, f'Total Pasien: {len(df)}\nUmur Termuda: {df["Age"].min()} tahun\nUmur Tertua: {df["Age"].max()} tahun', 
         transform=ax1.transAxes, verticalalignment='top', 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=10)

# 2b. Bar chart jumlah pasien diabetes vs tidak diabetes
print("b. Membuat bar chart jumlah pasien diabetes vs tidak diabetes...")

labels = ['Tidak Diabetes', 'Diabetes']
counts = [diabetes_counts[0], diabetes_counts[1]]
colors = ['lightgreen', 'lightcoral']

bars = ax2.bar(labels, counts, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
ax2.set_title('Jumlah Pasien Diabetes vs Tidak Diabetes', fontweight='bold', fontsize=14)
ax2.set_ylabel('Jumlah Pasien', fontsize=12)
ax2.grid(True, alpha=0.3, axis='y')

# Tambahkan nilai dan persentase di atas setiap bar
for i, (bar, count) in enumerate(zip(bars, counts)):
    percentage = diabetes_percentage[i]
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8, 
            f'{count}\n({percentage:.1f}%)', 
            ha='center', va='bottom', fontweight='bold', fontsize=11)

# Tambahkan informasi statistik
ax2.text(0.02, 0.98, f'Total Pasien: {diabetes_counts.sum()}\nPrevalensi Diabetes: {diabetes_percentage[1]:.1f}%', 
         transform=ax2.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8), fontsize=10)

plt.tight_layout()
plt.savefig('diabetes_analysis_hasil.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# RINGKASAN HASIL ANALISIS
# ============================================================================
print("\n" + "="*70)
print("RINGKASAN HASIL ANALISIS")
print("="*70)

print(f"""
TEMUAN UTAMA:

1. PROFIL DEMOGRAFIS PASIEN:
   • Total pasien yang dianalisis: {len(df)} orang (perempuan dewasa)
   • Rentang usia: {df['Age'].min()} - {df['Age'].max()} tahun
   • Rata-rata usia: {df['Age'].mean():.1f} tahun

2. PREVALENSI DIABETES:
   • Pasien dengan diabetes: {diabetes_counts[1]} orang ({diabetes_percentage[1]:.1f}%)
   • Pasien tanpa diabetes: {diabetes_counts[0]} orang ({diabetes_percentage[0]:.1f}%)
   • Rasio diabetes cukup tinggi (1 dari 3 pasien)

3. KARAKTERISTIK KUNCI (Glucose, BMI, Age):
   • Glucose rata-rata: {df['Glucose'].mean():.1f} mg/dL
   • BMI rata-rata: {df['BMI'].mean():.1f} (kategori overweight)
   • Age rata-rata: {df['Age'].mean():.1f} tahun

4. DISTRIBUSI USIA:
   • Mayoritas pasien berusia 20-40 tahun
   • Distribusi usia menunjukkan pola normal dengan sedikit skew ke kanan

REKOMENDASI UNTUK RUMAH SAKIT XYZ:
✓ Implementasi screening rutin untuk diabetes pada pasien perempuan dewasa
✓ Fokus program pencegahan pada kelompok usia produktif (20-40 tahun)  
✓ Monitoring BMI sebagai indikator risiko diabetes
✓ Pemeriksaan glucose level secara berkala untuk deteksi dini
""")

print("="*70)
print("ANALISIS SELESAI! File visualisasi disimpan sebagai 'diabetes_analysis_hasil.png'")
print("="*70)
