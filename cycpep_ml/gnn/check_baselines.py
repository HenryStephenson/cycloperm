
import pandas as pd
from pathlib import Path

results_path = (
    Path.home()
    / "exsu500-project"
    / "reports"
    / "cv_results.csv"
)

if results_path.exists():
    results = pd.read_csv(results_path)

    print("Existing model results:")
    print("Columns:", results.columns.tolist())
    print(results.to_string(index=False))
else:
    print("No results file found.")
    print("Existing baseline models may need to be trained.")