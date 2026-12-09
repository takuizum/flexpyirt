# Case studies

English | [日本語](case-studies.ja.md)

Two analyses of public data sets, from the raw responses to the scores. Each is a Jupyter
notebook that runs on Google Colab without installing anything locally: the first cell installs
flexpyirt. The notebooks are kept in their own repository,
[flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials); on GitHub they show their results without running them.

| Case study | Data | What it shows | Open |
|---|---|---|---|
| [LSAT Section 7](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/lsat7.ipynb) | 1000 examinees, 5 dichotomous items (Bock & Lieberman, 1970) | Classical item statistics; Rasch and 2PL models and the likelihood-ratio test between them; the estimates and standard errors next to R mirt's (they agree to about $10^{-9}$); S-X2 item fit, $M_2$ and local dependence; item curves, test information and a Wright map; summed-score conversion table and EAP scores | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/lsat7.ipynb) |
| [A personality scale](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/bfi.ipynb) | 2800 respondents, 25 six-point personality items (`bfi` from the R package psych), with missing answers | Parallel analysis of the 25 items; GRM and GPCM for the five neuroticism items; category curves, information and reliability; item fit and local dependence, and a two-facet model they point to; DIF between men and women with effect sizes; a two-factor model of neuroticism and extraversion; EAP scores | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/bfi.ipynb) |

The notebooks are also available in Japanese:
[LSAT Section 7](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/lsat7.ja.ipynb),
[a personality scale](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/bfi.ja.ipynb).

- The LSAT7 data are built in the notebook from the published table of response patterns. The
  `bfi` data are downloaded from the [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/)
  copy of the psych package's data set; they are not distributed with flexpyirt.
- Each notebook takes a minute or a few on Colab's CPU, most of it compiling the models the first
  time they are fitted.
- The [user guide](guide.md) explains each function used here in more detail.

## References

- Bock, R. D., & Lieberman, M. (1970). Fitting a response model for *n* dichotomously scored
  items. *Psychometrika*, 35(2), 179–197.
- Revelle, W. (2024). *psych: Procedures for psychological, psychometric, and personality
  research* [R package]. Northwestern University. <https://CRAN.R-project.org/package=psych>
