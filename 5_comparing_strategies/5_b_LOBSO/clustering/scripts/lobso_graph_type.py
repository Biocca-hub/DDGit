import pandas as pd

data = pd.read_csv('../input/final_data.tsv', sep='\t')
del data['Unnamed: 0']

complexes = set(data.Complex)

# i token senza '_' sono i tipi di interazione, non codici PDB
all_tokens = set()
for old in data.out_protein:
    all_tokens.update(s.strip() for s in str(old).split(',') if s.strip())
types = {t for t in all_tokens if '_' not in t}

# separa vicini PDB e tipi dichiarati
neighbours = {}
by_type = {}
for complex_, old in zip(data.Complex, data.out_protein):
    for token in str(old).split(','):
        token = token.strip()
        if not token:
            continue
        if token in types:
            by_type.setdefault(token, set()).add(complex_)
        else:
            neighbours.setdefault(complex_, set()).add(token)

edges = set()

# archi complesso-complesso da out_protein
for complex_a, partners in neighbours.items():
    for complex_b in partners:
        edges.add(tuple(sorted((complex_a, complex_b))))

# archi dal tipo: stella fra i complessi che condividono lo stesso tipo
for type_, members in by_type.items():
    members = sorted(members)
    hub = members[0]
    for other in members[1:]:
        edges.add(tuple(sorted((hub, other))))

# singoletti come self-loop
nodes_in_edges = set()
for a, b in edges:
    nodes_in_edges.add(a)
    nodes_in_edges.add(b)
for node in complexes - nodes_in_edges:
    edges.add((node, node))

connected = pd.DataFrame(sorted(edges), columns=['complex_a', 'complex_b'])
connected.to_csv('../output/lobso_graph.tsv', sep='\t', index=False)