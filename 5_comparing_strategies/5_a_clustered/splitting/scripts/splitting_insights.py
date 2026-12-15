import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# folds = [f"../output/training/fold_{i}.tsv" for i in range(1,6)]
# ala_folds = [f"../output/training/alanine/to_alanine_{i}.tsv" for i in range(1,6)]

fold = []
total = []
alanine = []
ratio = []
avg_DDG = []
std_DDG = []
max_DDG = []
min_DDG = []
ala_avg_DDG = []
ala_std_DDG = []
ala_max_DDG = []
ala_min_DDG = []

for i in range(5):
    df = pd.read_csv(ala[i], sep = '\t')
    f = pd.read_csv(folds[i], sep = '\t')
    fold.append(i+1)
    total.append(f.shape[0])
    alanine.append(df.shape[0])
    ratio.append(df.shape[0]/f.shape[0])
    avg_DDG.append(f['DDG_avg'].mean())
    std_DDG.append(f['DDG_avg'].std())
    max_DDG.append(f['DDG_avg'].max())
    min_DDG.append(f['DDG_avg'].min())
    ala_avg_DDG.append(df['DDG_avg'].mean())
    ala_std_DDG.append(df['DDG_avg'].std())
    ala_max_DDG.append(df['DDG_avg'].max())
    ala_min_DDG.append(df['DDG_avg'].min())

bias_stats = pd.DataFrame({'Fold': fold,
                           'SRVs': total,
                           'DDG_mean': avg_DDG,
                           'std': std_DDG,
                           'max': max_DDG,
                           'min': min_DDG,
                           'SRVs_to_alanine': alanine,
                           'DDG_mean_alanine': ala_avg_DDG,
                           'std_alanine': ala_std_DDG,
                           'max_alanine': ala_max_DDG,
                           'min_alanine': ala_min_DDG,
                           'Ratio_SRVs_to_alanine': ratio
                           }) 

bias_stats.to_csv('../output/split_bias.tsv', sep = '\t')

SRV_x_PDB = s4169['pdb'].value_counts().to_dict()
PDB_x_nsrv = {}
n_srv = []
pdb = []
for key in SRV_x_PDB:
  count = SRV_x_PDB[key]
  n_srv.append(count)
  pdb.append(key)
  # Corrected logic: Always append the PDB_ID to the list for its SRV count
  if count not in PDB_x_nsrv:
    PDB_x_nsrv[count] = []
  PDB_x_nsrv[count].append(key)

counts = []
pdbs = []
for key in PDB_x_nsrv:
  counts.append(key)
  pdbs.append(len(PDB_x_nsrv[key]))

variations_per_PDB = pd.DataFrame({'PDB_ID': pdb, 'SRVs': n_srv})
PDB_per_variation_count = pd.DataFrame({'SRVs': counts, 'PDBs': pdbs})