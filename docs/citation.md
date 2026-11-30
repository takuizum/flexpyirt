# Citing flexpyirt

English | [日本語](citation.ja.md)

If you use flexpyirt in a paper, report or thesis, please cite the software and state the version
you used. Results can change between versions before 1.0.0, so the version is what makes an
analysis reproducible:

```bash
python -c "import flexpyirt; print(flexpyirt.__version__)"
```

The citation metadata is kept in [`CITATION.cff`](../CITATION.cff) in the repository. On GitHub,
"Cite this repository" in the sidebar exports it as APA or BibTeX.

## Suggested citation

APA style, with the version you used in place of `X.Y.Z`:

> Itamiya, T. (2026). *flexpyirt: Item response theory estimation in Python, built on JAX*
> (Version X.Y.Z) [Computer software]. https://github.com/takuizum/flexpyirt

BibTeX:

```bibtex
@software{flexpyirt,
  author  = {Itamiya, Takumi},
  title   = {{flexpyirt}: Item response theory estimation in {Python}, built on {JAX}},
  year    = {2026},
  version = {X.Y.Z},
  url     = {https://github.com/takuizum/flexpyirt},
  license = {MIT}
}
```

## Methods and related software

The software citation says which program computed the results. Please also cite the methods your
analysis relies on, for example:

- Bock, R. D., & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters:
  Application of an EM algorithm. *Psychometrika*, 46(4), 443–459.
- The papers named in the [theory](theory.md) and [API reference](reference.md) pages for the
  model, standard error, fit statistic or linking method you used.

flexpyirt is checked numerically against the R package mirt (see
[accuracy and validation](accuracy.md)). If you report that agreement, or compare results between
the two, cite mirt as well:

- Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R
  environment. *Journal of Statistical Software*, 48(6), 1–29.

Analyses that use the polychoric correlations, dimensionality checks or classical item analysis
re-exported from [flexpyctt](https://pypi.org/project/flexpyctt/) can cite flexpyctt in the same
way, with its own version.
