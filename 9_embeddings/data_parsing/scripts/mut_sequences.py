import pandas as pd 
import ast

dataset = pd.read_csv('../input/ddgit_dataset.tsv', sep = '\t')

sequences = pd.read_csv('../output/chain_seq.tsv', sep = '\t', converters={'resnums': ast.literal_eval})

mutant_chains = list(dataset.chain)
mut_pos = list(dataset.pdb_pos)
wt = list(dataset.wt)
mut = list(dataset.mut)
mut_sequences = []

chain2seq = {sid: (seq, nums)
             for sid, seq, nums in zip(sequences['wt_seq_id'], sequences['sequence'], sequences['resnums'])}

not_found = []
mismatch = []



string_idx = []
position = []
wild_seq = []
aaidx = []
l = []

for uid, ch, pos, w, m in zip(dataset.unique, dataset.chain, dataset.pdb_pos, dataset.wt, dataset.mut):
    seq, residx = chain2seq[ch]
    pos = str(pos).upper()
    position.append(pos)
    if pos not in residx:
        not_found.append(uid)
        continue
    i = residx.index(pos)
    if seq[i] != w:
        mismatch.append({'unique': uid, 'chain': ch, 'position': pos,
                         'wt': w, 'mut': m, 'seq_aa': seq[i],
                         'is_reverse': seq[i] == m})
    elif seq[i] == w:
        string_idx.append(i)
        new_seq = seq[:i] + m + seq[i+1:]
        if len(new_seq) == len(seq):
            mut_sequences.append(new_seq)
            wild_seq.append(seq)
            aaidx.append(residx)
            l.append(len(seq))

mismatch = pd.DataFrame(mismatch)
#print(len(mismatch), len(not_found))
#print(mismatch['is_reverse'].value_counts())
#print(mismatch['chain'].value_counts().head(20))
#print(not_found)

mutants = pd.DataFrame({'mut_id': dataset.unique,
                        'chain_id': dataset.chain,
                        'position': position,
                        'index': string_idx,
                        'resnum': aaidx,
                        'wt': dataset.wt,
                        'mut': dataset.mut,
                        'length': l,
                        'wt_sequence': wild_seq,
                        'mut_sequence': mut_sequences})

mutants = mutants.sort_values(by = ['length'], ignore_index = True)
mutants.to_csv('../output/mutant_sequences.tsv', sep = '\t', index = False)