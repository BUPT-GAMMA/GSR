from setuptools import find_packages, setup

setup(
    name="gsr-perturbation",
    version="1.0.0",
    description="Graph-grounded Semantic Routing (GSR) for Single-Cell Perturbation Prediction (AAAI 2027)",
    license="MIT",
    python_requires=">=3.10",
    packages=find_packages(include=["gsr_core", "gsr_core.*", "gears", "gears.*"]),
    install_requires=[
        "numpy>=1.23",
        "pandas>=1.5",
        "scipy>=1.10",
        "scikit-learn>=1.2",
        "networkx>=3.0",
        "anndata>=0.9",
        "scanpy>=1.9",
        "requests>=2.28",
        "tqdm>=4.65",
    ],
)
