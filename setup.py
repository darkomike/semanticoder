#!/usr/bin/env python3
"""Setup script for SemantiCoder framework."""

from setuptools import setup, find_packages
import os

# Read the contents of README file
this_directory = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name="semanticoder",
    version="1.0.0",
    author="SemantiCoder Research Team",
    author_email="contact@semanticoder.ai",
    description="A machine learning framework for semantic-aware mutation testing in JavaScript/TypeScript",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/semanticoder/semanticoder",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Testing",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.13.0",
        "transformers>=4.25.0",
        "tokenizers>=0.13.0",
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "datasets>=2.0.0",
        "accelerate>=0.15.0",
        "wandb>=0.13.0",
        "pyyaml>=6.0",
        "click>=8.0.0",
        "rich>=12.0.0",
        "asyncio>=3.4.3",
        "aiofiles>=0.8.0",
        "pydantic>=1.10.0",
        "tree-sitter>=0.20.0",
        "tree-sitter-javascript>=0.20.0",
        "tree-sitter-typescript>=0.20.0",
        "psutil>=5.9.0",
        "tqdm>=4.64.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "plotly>=5.0.0",
        "pandas>=1.4.0",
        "jsonschema>=4.0.0",
        "jinja2>=3.0.0",
        "requests>=2.28.0",
        "docker>=6.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-asyncio>=0.20.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "isort>=5.10.0",
            "flake8>=5.0.0",
            "mypy>=0.991",
            "pre-commit>=2.20.0",
            "sphinx>=5.0.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
        "node": [
            "nodejs>=16.0.0",  # For TypeScript AST parsing
        ]
    },
    entry_points={
        "console_scripts": [
            "semanticoder=semanticoder.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "semanticoder": [
            "configs/*.yaml",
            "data/templates/*.json",
            "assets/js/*.js",
            "assets/js/*.ts",
        ],
    },
)
