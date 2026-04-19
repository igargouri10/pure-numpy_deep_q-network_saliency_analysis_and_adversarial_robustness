from setuptools import find_packages, setup

setup(
    name="mini3_rl",
    version="0.1.0",
    description="EECS 590 Mini-Project 3 — reactor control + Atari DQN saliency",
    author="Ismail Gargouri",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=["numpy>=1.21", "matplotlib>=3.3"],
)
