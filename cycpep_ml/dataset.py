import os
import collections
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

def generate_scaffold(smiles, include_chirality=False):
    """
    Computes the Bemis-Murcko scaffold for a given SMILES string.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except Exception:
        return ""

def scaffold_split(df, smiles_col='SMILES', target_col='PAMPA', train_frac=0.8, val_frac=0.1, test_frac=0.1, seed=42):
    """
    Splits a DataFrame into train, validation, and test sets based on Bemis-Murcko scaffolds
    to prevent data leakage of structurally similar macrocycles across splits.
    """
    assert np.isclose(train_frac + val_frac + test_frac, 1.0), "Split fractions must sum to 1.0"
    
    np.random.seed(seed)
    
    # Map scaffolds to indices
    scaffold_to_indices = collections.defaultdict(list)
    for i, smi in enumerate(df[smiles_col]):
        scaffold = generate_scaffold(smi)
        scaffold_to_indices[scaffold].append(i)
        
    # Sort scaffold groups by size in descending order for balanced assignment
    scaffold_sets = sorted(scaffold_to_indices.values(), key=lambda x: len(x), reverse=True)
    
    train_idx, val_idx, test_idx = [], [], []
    total_size = len(df)
    target_train = int(train_frac * total_size)
    target_val = int(val_frac * total_size)
    
    for scaffold_group in scaffold_sets:
        if len(train_idx) < target_train:
            train_idx.extend(scaffold_group)
        elif len(val_idx) < target_val:
            val_idx.extend(scaffold_group)
        else:
            test_idx.extend(scaffold_group)
            
    # Shuffle indices within splits to remove ordering artifacts
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)
    
    return df.iloc[train_idx].reset_index(drop=True), \
           df.iloc[val_idx].reset_index(drop=True), \
           df.iloc[test_idx].reset_index(drop=True)

def load_pampa_data(filepath="data/raw/REAL_CycPeptMPDB.csv", seed=42):
    """
    Loads CycPeptMPDB, filters for valid PAMPA permeability rows, and returns 
    scaffold-split train, validation, and test dictionaries.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please ensure REAL_CycPeptMPDB.csv is placed there.")
    
    df = pd.read_csv(filepath)
    
    if 'PAMPA' not in df.columns or 'SMILES' not in df.columns:
        raise ValueError("Dataset must contain 'SMILES' and 'PAMPA' columns.")
        
    # Filter rows where PAMPA is populated
    df_filtered = df.dropna(subset=['PAMPA']).copy().reset_index(drop=True)
    
    # Perform Scaffold Split (80% train, 10% val, 10% test)
    train_df, val_df, test_df = scaffold_split(df_filtered, seed=seed)
    
    return {
        "X_train": train_df['SMILES'].values,
        "y_train": train_df['PAMPA'].values,
        "X_val": val_df['SMILES'].values,
        "y_val": val_df['PAMPA'].values,
        "X_test": test_df['SMILES'].values,
        "y_test": test_df['PAMPA'].values,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df
    }

if __name__ == "__main__":
    data = load_pampa_data()
    print(f"Total valid PAMPA samples: {len(data['train_df']) + len(data['val_df']) + len(data['test_df'])}")
    print(f"Train samples (scaffold split): {len(data['X_train'])}")
    print(f"Validation samples: {len(data['X_val'])}")
    print(f"Test samples: {len(data['X_test'])}")
