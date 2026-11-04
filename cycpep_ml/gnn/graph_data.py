
import torch
from rdkit import Chem
from torch_geometric.data import Data


# Fixed feature categories
ATOM_TYPES = [1, 6, 7, 8, 9, 15, 16, 17]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
]
CHIRAL_TAGS = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
CIP_CODES = ["R", "S", "unspecified"]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOZ,
]


def one_hot(value, categories):
    """One-hot encoding with an extra unknown category."""
    return [
        float(value == category) for category in categories
    ] + [float(value not in categories)]


def smiles_to_graph(smiles, pampa=None):
    """Convert a SMILES string to a PyTorch Geometric graph."""

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    Chem.AssignStereochemistry(
        mol, cleanIt=True, force=True
    )

    # Atom features
    atom_features = []

    for atom in mol.GetAtoms():

        cip = (
            atom.GetProp("_CIPCode")
            if atom.HasProp("_CIPCode")
            else "unspecified"
        )

        features = (
            one_hot(atom.GetAtomicNum(), ATOM_TYPES)
            + one_hot(
                atom.GetHybridization(), HYBRIDIZATIONS
            )
            + one_hot(atom.GetChiralTag(), CHIRAL_TAGS)
            + one_hot(cip, CIP_CODES)
            + [
                float(atom.GetDegree()),
                float(atom.GetFormalCharge()),
                float(atom.GetTotalNumHs()),
                float(atom.GetIsAromatic()),
                float(atom.IsInRing()),
            ]
        )

        atom_features.append(features)

    x = torch.tensor(
        atom_features, dtype=torch.float32
    )

    # Bond features
    edges = []
    bond_features = []

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        features = (
            one_hot(bond.GetBondType(), BOND_TYPES)
            + one_hot(bond.GetStereo(), BOND_STEREO)
            + [
                float(bond.GetIsConjugated()),
                float(bond.IsInRing()),
            ]
        )

        # Bidirectional edges
        edges.extend([[i, j], [j, i]])
        bond_features.extend([features, features])

    # Fixed tensor dimensions, including edge-free cases
    node_dim = len(atom_features[0])
    edge_dim = len(BOND_TYPES) + 1 + len(BOND_STEREO) + 1 + 2

    edge_index = torch.tensor(
        edges, dtype=torch.long
    ).reshape(-1, 2).t().contiguous()

    edge_attr = torch.tensor(
        bond_features, dtype=torch.float32
    ).reshape(-1, edge_dim)

    graph = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
    )

    if pampa is not None:
        graph.y = torch.tensor(
            [float(pampa)], dtype=torch.float32
        )

    return graph


# Test the updated representation
if __name__ == "__main__":

    smiles = (
        "CC1NC(=O)C(C)NC(=O)C(C)NC(=O)"
        "C(C)NC(=O)C(C)NC(=O)C(C)NC1=O"
    )

    graph = smiles_to_graph(smiles)

    print("Updated molecular graph created!")
    print("Atoms:", graph.num_nodes)
    print("Directed edges:", graph.num_edges)
    print("Atom feature shape:", graph.x.shape)
    print("Bond feature shape:", graph.edge_attr.shape)

    assert graph.x.shape[1] == 26
    assert graph.edge_attr.shape[1] == 11

    print("All feature checks passed!")
