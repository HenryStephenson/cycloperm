
from cycpep_ml.dataset import load_dataset
from cycpep_ml.gnn.graph_data import smiles_to_graph

# Load the existing dataset
df = load_dataset()

print("Total molecules:", len(df))

# Convert the first 5 molecules into graphs
for i in range(5):
    smiles = df.iloc[i]["smiles"]
    pampa = df.iloc[i]["y"]

    graph = smiles_to_graph(smiles, pampa)

    print(f"\nMolecule {i + 1}")
    print("Atoms:", graph.num_nodes)
    print("Directed edges:", graph.num_edges)
    print("Atom features:", graph.x.shape)
    print("Bond features:", graph.edge_attr.shape)
    print("Experimental PAMPA:", graph.y.item())

print("\nAll 5 molecular graphs created successfully!")


from cycpep_ml.dataset import split_indices

# Use Henry's existing scaffold splitting method
train_idx, val_idx, test_idx = split_indices(
    df,
    method="scaffold",
    seed=42
)

print("\nDataset split completed!")
print("Training molecules:", len(train_idx))
print("Validation molecules:", len(val_idx))
print("Testing molecules:", len(test_idx))

# Verify that no molecule appears in multiple splits
assert not set(train_idx) & set(val_idx)
assert not set(train_idx) & set(test_idx)
assert not set(val_idx) & set(test_idx)

print("No overlapping molecule indices!")


