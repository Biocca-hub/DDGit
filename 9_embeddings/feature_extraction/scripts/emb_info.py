import pandas as pd 
import torch 

data = pd.read_csv('../input/ddgit_dataset.tsv', sep = '\t')
df = pd.read_csv('../input/mut_surr_info.tsv', sep = '\t')

df_ord = df.set_index('mut_id').reindex(data.unique).reset_index()

print(data.head())
print(df_ord.head())

df_ord.to_csv('../input/emb_info.tsv', sep = '\t', index = False)
