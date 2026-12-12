import numpy as np
import pandas as pd

df = pd.DataFrame({
    'Cabang': ['Jakarta', 'Jakarta', 'Jakarta', 'Surabaya', 'Surabaya', 'Bandung', 'Medan', ''],
    'Kategori': ['Elektronik', 'Elektronik', 'Pakaian', 'Elektronik', 'Pakaian', 'Pakaian', 'Elektronik', 'Pakaian'],
    'Penjualan': [1200, 800, 300, 1500, 400, 600, 900, 250]
})

print("Data Awal (Medan di Index 6, Kosong di Index 7):")
print(df)
print("============================================")

df = df.replace(r'^\s*$', np.nan, regex=True)
df['Cabang'] = df['Cabang'].fillna('Lainnya')


print("Data Setelah Cleansing:")
print(df)
print("============================================")

ringkasan_multilevel = df.groupby(['Cabang', 'Kategori']).agg(
    total_omset=('Penjualan', 'sum'),
    rata_rata=('Penjualan', 'mean')
).reset_index()


print("Ringkasan Akhir per Cabang & Kategori:")
print(ringkasan_multilevel)