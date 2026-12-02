import pandas as pd 

import torch

df = pd.read_csv('../input/emb_info.tsv', sep = '\t')

wts = [f'../input/wt_esmc/{i}.pt' for i in list(df.chain_id)]

muts = [f'../input/mut_esmc/{i}.pt' for i in list(df.unique)]

delta_index = [i for i in list(df['index'])] # ['index'] altrimenti riporta indici df

for i in range(10):
    wt = torch.load(wts[i])[delta_index[i]]
    mut = torch.load(muts[i])[delta_index[i]]
    delta = mut - wt 
    print(len(delta))
