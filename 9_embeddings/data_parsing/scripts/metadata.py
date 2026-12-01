import pandas as pd

dataset = pd.read_csv('../input/dataset_pos.tsv', sep='\t')

mut_id = dataset.unique                 
parts = mut_id.str.split('_')
pdb = parts.str[0]
mut_chain = parts.str[1]
mutation = parts.str[-1]

aa_3_to_1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
             "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
             "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
             "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
             "GLX": "Z", "ASX": "B", "UNK": "X",
             "MSE": "M", "SEC": "U", "PYL": "O"}


def parse_pdb(path):
    """Ritorna {catena: (sequenza, [numerazione residui])} dal primo modello."""
    chains = {}                                   # dict mantiene l'ordine delle catene
    with open(path) as fh:
        for line in fh:
            if line.startswith('ENDMDL'):         # NMR: solo primo modello
                break
            if not line.startswith(('ATOM', 'HETATM')):
                continue
            if line[12:16].strip() != 'CA' or line[16] not in (' ', 'A'):
                continue
            resname = line[17:20].strip()
            if line.startswith('HETATM') and resname not in aa_3_to_1:
                continue                          # ligandi, acqua, ioni
            if resname not in aa_3_to_1:
                print(f'{path}: residuo sconosciuto {resname}')
            chain = line[21]
            resnum = line[22:27].strip()          # numero + insertion code, es. '100A'
            seq, nums = chains.setdefault(chain, ([], []))
            seq.append(aa_3_to_1.get(resname, 'X'))
            nums.append(resnum)
    return {ch: (''.join(s), n) for ch, (s, n) in chains.items()}


seq_ids, sequences, resnums = [], [], []
for p in sorted(set(pdb)):
    for chain, (seq, nums) in parse_pdb(f'../input/PDBs/{p}.pdb').items():
        seq_ids.append(f'{p}_{chain}')
        sequences.append(seq)
        resnums.append(nums)

wt_seq_id = pd.Series(seq_ids, name='wt_seq_id')
wt_seq = pd.Series(sequences, name='sequence')

wt_df = pd.DataFrame({'wt_seq_id': wt_seq_id,
                      'sequence': wt_seq,
                      'length': wt_seq.str.len(),
                      'resnums': resnums})

'''print(len(set(pdb)), 'PDB ->', len(wt_df), 'catene')
print(wt_df.shape[0])
print(wt_df.head())'''

wt_df_sorted = wt_df.sort_values(by = ['length'], ignore_index = True)

wt_df_sorted.to_csv('../output/chain_seq.tsv', sep = '\t', index = False)