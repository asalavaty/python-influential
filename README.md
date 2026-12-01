# influential <a href='https://github.com/asalavaty/python-influential'><img src='https://raw.githubusercontent.com/asalavaty/python-influential/main/influential python package logo.png' align="right" height="221" /></a>

### Network influence analysis, centrality assessment, and experimental feature prioritization in Python

<!-- badges: start -->

[![PyPI Version](https://img.shields.io/pypi/v/influential.svg)](https://pypi.org/project/influential/)
[![PyPI pyversions](https://img.shields.io/pypi/pyversions/influential)](https://pypi.org/project/influential/)
[![PyPI wheels](https://img.shields.io/pypi/wheel/influential.svg)](https://pypi.org/project/influential/)
[![License](https://img.shields.io/badge/license-GPL--3-blue.svg)](https://github.com/asalavaty/python-influential)
[![Integrated Value of Influence: IVI](https://img.shields.io/badge/Integrated%20Value%20of%20Influence-IVI-006400.svg?labelColor=f5f5f5)](https://doi.org/10.1016/j.patter.2020.100052)
[![SIR-based Influence Ranking: SIRIR](https://img.shields.io/badge/SIR--based%20Influence%20Ranking-SIRIR-006400.svg?labelColor=f5f5f5)](https://doi.org/10.1016/j.patter.2020.100052)
[![Experimental data-based Integrative Ranking: ExIR](https://img.shields.io/badge/Experimental%20data--based%20Integrative%20Ranking-ExIR-006400.svg?labelColor=f5f5f5)](https://doi.org/10.1016/j.isci.2026.116303)

<!-- badges: end -->

## Overview

`influential` is a Python package for identifying influential nodes in
networks and for classifying and prioritizing candidate features from
experimental data. It brings together **network reconstruction,
centrality assessment, influence ranking, association/dependence
analysis, and experimental feature prioritization** in a single toolkit.

Two complementary workflows sit at the center of the package:

- **Integrated Value of Influence (IVI)** integrates complementary
  topological information to identify influential network nodes while
  reducing the limitations of relying on any single centrality measure.
- **Experimental data-based Integrative Ranking (ExIR)** combines
  experimental evidence, network reconstruction, and influence ranking
  to classify and prioritize candidate **drivers, biomarkers, and
  mediators** directly from omics data without relying on external
  annotations.

The package also provides the centrality measures required for IVI,
including **neighborhood connectivity, H-index, local H-index, and
collective influence (CI)**, as well as **SIRIR** for simulation-based
influence ranking. Additional functions support the assessment of
dependence and correlation between network centrality measures and the
conditional probability of deviations from their corresponding means
in opposite directions.

### At a glance

| Capability | What `influential` provides |
|:---|:---|
| **Network reconstruction** | Construction and analysis of networks from adjacency matrices and data frames |
| **Centrality analysis** | Neighborhood connectivity, H-index, local H-index, collective influence (CI), and related network-topology measures |
| **Network influence** | IVI and SIRIR for identifying and ranking influential network nodes |
| **Experimental prioritization** | ExIR-based classification and ranking of candidate drivers, biomarkers, and mediators from experimental data |
| **Centrality association** | Assessment of dependence and correlation between network centrality measures |
| **Interactive analysis** | Browser-based Shiny interfaces for IVI and ExIR |

## Quick links

| Resource | Link |
|:---|:---|
| 📦 **PyPI** | [pypi.org/project/influential](https://pypi.org/project/influential/) |
| 💻 **GitHub** | [github.com/asalavaty/python-influential](https://github.com/asalavaty/python-influential) |
| 🌐 **Interactive web portal** | [Influential Software Package](https://influential.erc.monash.edu/) |
| 🐞 **Issues & feature requests** | [GitHub issue tracker](https://github.com/asalavaty/python-influential/issues) |

## Installation

`influential` requires **Python 3.9 or later**.

### Install the latest PyPI release

```bash
python -m pip install influential
```

### Install the development version from GitHub

```bash
python -m pip install git+https://github.com/asalavaty/python-influential.git
```

Then import the package in Python:

```python
import influential
```

## Core methods

### Integrated Value of Influence (IVI)

IVI integrates complementary **local, semi-local, and global**
topological information to identify influential nodes within a network.
The package provides the centrality measures that underpin IVI, including
neighborhood connectivity, H-index, local H-index, and collective
influence (CI).

For the methodological details, see:

[**Integrated Value of Influence: An Integrative Method for the
Identification of the Most Influential Nodes within
Networks**](https://doi.org/10.1016/j.patter.2020.100052)

### Experimental data-based Integrative Ranking (ExIR)

ExIR prioritizes candidate features directly from experimental omics
data by integrating experimental evidence, network reconstruction, and
influence ranking. Depending on the analysis, ExIR can identify
**drivers, biomarkers, DE-mediators, and nonDE-mediators**.

ExIR is now described in the peer-reviewed **iScience** publication:

[**ExIR enables prioritizing driver and biomarker genes from omics data
in a reference free manner**](https://doi.org/10.1016/j.isci.2026.116303)

### SIR-based Influence Ranking (SIRIR)

SIRIR combines a leave-one-out cross-validation strategy with the
conventional SIR model to unsupervisedly rank the influence of network
vertices according to their information-spreading potential.

## Shiny apps

The package's interactive applications are available through the
[Influential Software Package web portal](https://influential.erc.monash.edu/).

### IVI Shiny app

The [IVI Shiny App](https://influential.erc.monash.edu/IVI/) supports
calculation of IVI values and IVI-based network visualization.

### ExIR Shiny app

The [ExIR Shiny App](https://influential.erc.monash.edu/ExIR/) supports
ExIR analysis and visualization of its results.

## How to cite `influential`

If you use `influential` in your research, please cite the protocol publication describing the package, its methodology, and its applications.

Depending on the functionality used in your analysis, additional method-specific citations are required:

- **If you use IVI:** Cite the original IVI publication and the `influential` protocol paper.
- **If you use ExIR:** Cite the original ExIR publication and the `influential` protocol paper.
- **If you use both IVI and ExIR:** Cite all three publications.
- **If you use any other functionality of the package:** Cite the protocol paper.

### General protocol paper (please cite for any use of `influential`)

Salavaty A, Dowe DL, Ramialison M, Currie PD. Protocol for network influence analysis and omics feature prioritization using the influential R and Python ecosystem. *STAR Protocols*. 2026;7(4):105005.

[Read online](https://doi.org/10.1016/j.xpro.2026.105005)

### Integrated Value of Influence (IVI)

If you use IVI for network influence analysis, please additionally cite:

Salavaty A, Ramialison M, Currie PD. Integrated Value of Influence: An Integrative Method for the Identification of the Most Influential Nodes within Networks. *Patterns*. 2020.

[Read online](https://doi.org/10.1016/j.patter.2020.100052)

### Experimental data-based Integrative Ranking (ExIR)

If you use ExIR for experimental data-based feature prioritization, please additionally cite:

Salavaty A, Douek AM, Kaslin J, Ramialison M, Currie PD. ExIR enables prioritizing driver and biomarker genes from omics data in a reference free manner. *iScience*. 2026.

[Read online](https://doi.org/10.1016/j.isci.2026.116303)

## Author

The `influential` package was developed by
[Adrian Salavaty](https://asalavaty.com/).

### Advisors

- Mirana Ramialison
- Peter D. Currie

## Contributing and support

Bug reports, feature requests, documentation suggestions, and other
contributions are welcome.

Please use the
[`python-influential` GitHub issues tracker](https://github.com/asalavaty/python-influential/issues)
to report problems or suggest enhancements.
