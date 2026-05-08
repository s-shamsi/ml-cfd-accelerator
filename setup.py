from setuptools import setup, find_packages

setup(
    name="ml-cfd-accelerator",
    version="0.1.0",
    description="ML-accelerated CFD: solver-in-the-loop correction models for 2D incompressible Navier-Stokes",
    author="TUM DI-Lab 2021 (reference implementation)",
    packages=find_packages(where="."),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "matplotlib>=3.7",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "pyyaml"],
    },
)
