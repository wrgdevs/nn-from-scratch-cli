from setuptools import find_packages, setup

setup(
    name="nn-from-scratch",
    version="0.1.0",
    description="A NumPy neural network and MNIST classifier with CLI and Streamlit interfaces.",
    packages=find_packages(),
    py_modules=["cli"],
    install_requires=["numpy>=1.23", "matplotlib>=3.7", "pandas>=2.0"],
    extras_require={"app": ["streamlit>=1.30"]},
    entry_points={"console_scripts": ["nn-scratch=cli:main"]},
    python_requires=">=3.10",
)
