
import torch
from rdkit import Chem
from torch_geometric.data import Data


def smiles_to_graph(smiles, pampa=None):
    """Convert a cyclic peptide SMILES into a molecular graph."""

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # ----- ATOM FEATURES -----

    atom_features = []

    for atom in mol.GetAtoms():

        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetTotalNumHs(),
            int(atom.GetIsAromatic()),
            int(atom.IsInRing()),

            # Hybridization
            int(atom.GetHybridization()),

            # Chirality
            int(atom.GetChiralTag()),
        ]

        atom_features.append(features)

    x = torch.tensor(
        atom_features,
        dtype=torch.float32
    )

    # ----- BOND FEATURES -----

    edges = []
    bond_features = []

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        features = [
            bond.GetBondTypeAsDouble(),
            int(bond.GetIsConjugated()),
            int(bond.IsInRing()),

            # Bond stereochemistry
            int(bond.GetStereo()),
        ]

        edges.extend([
            [i, j],
            [j, i]
        ])

        bond_features.extend([
            features,
            features
        ])

    edge_index = torch.tensor(
        edges,
        dtype=torch.long
    ).reshape(-1, 2).t().contiguous()

    edge_attr = torch.tensor(
        bond_features,
        dtype=torch.float32
    ).reshape(-1, 4)

    # ----- CREATE MOLECULAR GRAPH -----

    graph = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr
    )

    if pampa is not None:
        graph.y = torch.tensor(
            [pampa],
            dtype=torch.float32
        )

    return graph


# ----- TEST -----

if __name__ == "__main__":

    smiles = (
        "CC1NC(=O)C(C)NC(=O)C(C)NC(=O)"
        "C(C)NC(=O)C(C)NC(=O)C(C)NC1=O"
    )

    graph = smiles_to_graph(smiles)

    print("Molecular graph created successfully!")
    print("Number of atoms:", graph.num_nodes)
    print("Number of directed edges:", graph.num_edges)
    print("Atom feature matrix:", graph.x.shape)
    print("Bond feature matrix:", graph.edge_attr.shape)
    print("Edge connectivity matrix:", graph.edge_index.shape)
