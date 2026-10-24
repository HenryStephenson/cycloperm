import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem

def smiles_to_morgan_fp(smiles_list, radius=2, n_bits=2048):
    """
    Converts a list of SMILES strings into a 2D numpy array of Morgan Fingerprints.
    """
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            arr = np.zeros((0,), dtype=np.int8)
            AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
            fps.append(arr)
        else:
            # Fallback zero vector for invalid smiles
            fps.append(np.zeros((n_bits,), dtype=np.int8))
    return np.array(fps)

def smiles_to_physicochemical_descriptors(smiles_list):
    """
    Extracts standard RDKit descriptors for a list of SMILES.
    """
    features = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            tpsa = Descriptors.TPSA(mol)
            h_donors = Descriptors.NumHDonors(mol)
            h_acceptors = Descriptors.NumHAcceptors(mol)
            rot_bonds = Descriptors.NumRotatableBonds(mol)
            ring_count = Descriptors.RingCount(mol)
            features.append([mw, logp, tpsa, h_donors, h_acceptors, rot_bonds, ring_count])
        else:
            features.append([0.0] * 7)
    return np.array(features)

def extract_baseline_features(smiles_list):
    """
    Combines Morgan fingerprints and physicochemical descriptors into a single feature matrix.
    """
    fps = smiles_to_morgan_fp(smiles_list)
    desc = smiles_to_physicochemical_descriptors(smiles_list)
    return np.hstack([fps, desc])
