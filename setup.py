from setuptools import find_packages, setup

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="FLIPKART-RECOMMENDER",
    version="0.1",
    author="Sudhanshu",
    packages=find_packages(),
    install_requires=requirements,
    python_requires=">=3.10",
)
