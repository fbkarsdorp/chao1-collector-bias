# Fieldwork as Strategy: Recovering Collector Behaviour from Historical Archives

Code and data for reproducing the analyses in:

> Karsdorp, F. (2026). Fieldwork as Strategy: Recovering Collector Behaviour from Historical Archives.

**Folgert Karsdorp**
KNAW Meertens Institute & Utrecht University

## Overview

This repository implements a method for detecting **collector bias** in historical archives. The method identifies whether individual collectors systematically favoured exploring new types (exploration bias) or revisiting known ones (exploitation bias) over time, using only the sequential structure of the archive metadata.

The analysis pipeline has two stages:

1. **Permutation null baseline** — establishes the expected novelty rate at each point in a collector's sequence by shuffling type labels.
2. **Bayesian GP logistic regression** — fits a time-varying deviation from the null using a Hilbert-space Gaussian process approximation (PyMC), yielding a posterior trajectory of exploration/exploitation bias over time.

The method is applied to eight collectors from the VVB (Volks Vertellers en Verhalenbank) Dutch folklore archive.

## Requirements

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) for dependency management

## Setup

```bash
uv sync
```

## Usage

### Run the analysis module with synthetic demo data

```bash
uv run python src/analysis.py
```

### Reproduce the full analysis

```bash
uv run jupyter notebook notebooks/analysis.ipynb
```

The notebook loads the analysis module, reads the VVB dataset, fits models for each collector, and generates all figures.

## Repository structure

```
├── src/
│   └── analysis.py              # Core analysis module
├── notebooks/
│   └── analysis.ipynb           # Main analysis notebook
├── data/
│   └── vvb-collectors-60-70-updated.csv  # VVB collector data
├── images/                      # Generated figures
├── pyproject.toml               # Dependencies
└── uv.lock                      # Locked dependency versions
```

## License

TBD
