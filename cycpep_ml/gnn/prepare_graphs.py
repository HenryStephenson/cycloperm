
from cycpep_ml.dataset import load_dataset, split_indices
from cycpep_ml.gnn.graph_data import smiles_to_graph

# 1. Load Henry's cleaned dataset
df = load_dataset()

# 2. Convert all molecules into graphs
graphs = []

for i, row in enumerate(df.itertuples(index=False)):
    graph = smiles_to_graph(row.smiles, row.y)
    graphs.append(graph)

    if (i + 1) % 1000 == 0:
        print(f"Processed {i + 1} molecules")

print("\nTotal graphs created:", len(graphs))

# 3. Reuse Henry's scaffold splitting
train_idx, val_idx, test_idx = split_indices(
    df,
    method="scaffold",
    seed=42
)

# 4. Assign graphs to each partition
train_graphs = [graphs[i] for i in train_idx]
val_graphs = [graphs[i] for i in val_idx]
test_graphs = [graphs[i] for i in test_idx]

print("\nGraph datasets prepared!")
print("Training graphs:", len(train_graphs))
print("Validation graphs:", len(val_graphs))
print("Testing graphs:", len(test_graphs))

assert len(graphs) == len(df)
assert len(train_graphs) + len(val_graphs) + len(test_graphs) == len(df)

print("\nAll checks passed!")
