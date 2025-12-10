
"""generate_visuals.py
Convenience script to run index builder and churn model to produce CSVs and images.
"""
from pathlib import Path
import subprocess, sys
root = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, str(root / 'code' / 'index_builder.py')])
subprocess.run([sys.executable, str(root / 'code' / 'churn_model.py')])
print('Visuals and data generated in data/ and images/.')
