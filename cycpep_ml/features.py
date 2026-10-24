import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

def smiles_to_morgan_fp(smiles_list, radius=2, n_bits=2048):
    morgan_gen = GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = morgan_gen.GetFingerprint(mol)
            arr = np.zeros((0,), dtype=np.int8)
            Chem.DataStructs.ConvertToNumpyArray(fp, arr)
            fps.append(arr)
        else:
            fps.append(np.zeros((n_bits,), dtype=np.int8))
    return np.array(fps)

def smiles_to_all_rdkit_descriptors(smiles_list):
    """
    Extracts all available 2D RDKit descriptors (~200 features) 
    instead of just 7 basic properties.
    """
    descriptor_names = [x[0] for x in Descriptors._descList]
    calculator = [x[1] for x in Descriptors._descList]
    
    features = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        row = []
        if mol is not None:
            for desc_func in calculator:
                try:
                    val = desc_func(mol)
                    # Handle potential NaN or infinite values
                    if val is None or np.isnan(val) or np.isinf(val):
                        val = 0.0
                    row.append(float(val))
                except Exception:
                    row.append(0.0)
        else:
            row = [0.0] * len(calculator)
        features.append(row)
    return np.array(features, dtype=np.float32)

def extract_baseline_features(smiles_list):
    fps = smiles_to_morgan_fp(smiles_list)
    desc = smiles_to_all_rdkit_descriptors(smiles_list)
    # Concatenate Morgan binary bits with comprehensive RDKit descriptors
    return np.hstack([fps, desc])
