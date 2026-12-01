import pandas as pd
import ast

df = pd.read_csv('../output/mutant_sequences.tsv', sep='\t')

chain_seq = pd.read_csv('../output/chain_seq.tsv', sep='\t',
                        converters={'resnums': ast.literal_eval})

# mappa (chain_id, resnum_pdb) -> indice nella sequenza / riga del tensore
pos2idx = {}
for cid, nums in zip(chain_seq.wt_seq_id, chain_seq.resnums):
    for k, n in enumerate(nums):
        pos2idx[(cid, n)] = k


def surroundings(df, pdb_folder, radius, pos2idx):

    aa_3_1 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
              'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
              'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
              'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
              'MSE': 'M'}

    surr = []
    surr_comp = []
    surr_chain = []
    surr_idx = []

    for i in range(df.shape[0]):
        pdb_id, chain = df.chain_id[i].split('_')
        file = f'{pdb_folder}{pdb_id}.pdb'

        pos = str(df.position[i]).upper()
        wt = df.wt[i]

        # 1) coordinate del CA del residuo mutato
        found = False
        with open(file, 'r') as structure:
            for line in structure:
                if line.startswith('ENDMDL'):      # primo modello NMR
                    break
                if not line.startswith(('ATOM', 'HETATM')):
                    continue
                res_num = line[22:26].strip()
                icode = line[26].strip()
                pdb_res = res_num + icode
                res = line[17:20].strip()
                if (line[12:16].strip() == 'CA' and line[21] == chain
                        and pdb_res == pos and aa_3_1.get(res) == wt):
                    found = True
                    xr = float(line[30:38])
                    yr = float(line[38:46])
                    zr = float(line[46:54])
                    break                          # primo CA, ignora altloc B

        if not found:
            print('sito non trovato:', df.mut_id[i], df.chain_id[i],
                  df.position[i], df.wt[i], flush=True)
            surr.append([])
            surr_comp.append([])
            surr_chain.append([])
            surr_idx.append([])
            continue

        # 2) residui del complesso entro il raggio
        surrounding_resnum = []
        surrounding_res = []
        surrounding_chain = []
        surrounding_idx = []

        with open(file, 'r') as structure:
            for line in structure:
                if line.startswith('ENDMDL'):
                    break
                if not line.startswith(('ATOM', 'HETATM')):
                    continue
                res_num = line[22:26].strip()
                icode = line[26].strip()
                pdb_res = res_num + icode
                res = line[17:20].strip()
                if (line[12:16].strip() == 'CA' and line[16] in (' ', 'A')
                        and res in aa_3_1):
                    xa = float(line[30:38])
                    ya = float(line[38:46])
                    za = float(line[46:54])
                    d = ((xa - xr)**2 + (ya - yr)**2 + (za - zr)**2)**0.5

                    if d <= radius:
                        cid = f'{pdb_id}_{line[21]}'
                        idx = pos2idx.get((cid, pdb_res))
                        if idx is None:            # catena/residuo assente in chain_seq
                            continue
                        surrounding_resnum.append(pdb_res)
                        surrounding_res.append(aa_3_1.get(res))
                        surrounding_chain.append(cid)
                        surrounding_idx.append(idx)

        surr.append(surrounding_resnum)
        surr_comp.append(surrounding_res)
        surr_chain.append(surrounding_chain)
        surr_idx.append(surrounding_idx)

    return surr, surr_comp, surr_chain, surr_idx


surr, surr_comp, surr_chain, surr_idx = surroundings(df, '../input/PDBs/', 12, pos2idx)

new_df = pd.DataFrame({'mut_id': df.mut_id,
                       'chain_id': df.chain_id,
                       'position': df.position,
                       'index': df['index'],
                       'resnum': df.resnum,
                       'wt': df.wt,
                       'mut': df.mut,
                       'surrounding_chain': surr_chain,
                       'surrounding_resnum': surr,
                       'surrounding_idx': surr_idx,
                       'surrounding_aa': surr_comp,
                       'length': df.length,
                       'wt_sequence': df.wt_sequence,
                       'mut_sequence': df.mut_sequence})

print(new_df.head())
print(new_df.surrounding_idx.apply(len).describe())
print(sum(len(c) == 0 for c in new_df.surrounding_chain), 'righe senza intorno')

new_df.to_csv('../output/mut_surr_info.tsv', sep='\t', index=False)