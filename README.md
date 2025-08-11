Quantum-AI Full Repo (Baselines + Quantum experiments)

This update includes:
- Jupyter notebooks: notebooks/baselines_demo.ipynb, notebooks/hybrid_demo.ipynb
- CI workflow (.github/workflows/smoke.yml) to run lightweight smoke tests on push/PR
- run_experiment.py: reproducible pipeline to run preprocess -> baselines -> quantum kernel demo

Quick start:
1. pip install -r requirements.txt
2. python run_experiment.py
