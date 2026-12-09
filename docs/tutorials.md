# Tutorials

English | [日本語](tutorials.ja.md)

Notebooks organised by the kind of analysis, each starting from public data and explaining every step
and every result. They run on Google Colab without installing anything locally: the first cell
installs flexpyirt. The notebooks are kept in their own repository,
[flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials); on GitHub they show their results without running them.

| Tutorial | What it covers | Data | Open |
|---|---|---|---|
| [0. Quickstart](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/00_quickstart.ipynb) | Reading data, fitting a 2PL model, item parameters, item curves and test information, scores, saving the fit | LSAT Section 6: 1000 examinees, 5 items (Bock & Lieberman, 1970) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/00_quickstart.ipynb) |
| [1. Before building a scale](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/01_test_development.ipynb) | Scoring the chosen options with a key, classical item analysis, alpha and omega, option (distractor) analysis, tetrachoric correlations, parallel analysis, the dimensionality report and DETECT | ICAR: 1525 people, 16 multiple-choice items (`iqitems` from psychTools) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/01_test_development.ipynb) |
| [2. Choosing a model for right/wrong items](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/02_dichotomous_models.ipynb) | Rasch, 2PL and 3PL with a prior on guessing; $M_2$; S-X2 and infit / outfit; observed proportions on the item curves; Q3, LD $X^2$ and the jackknife slope index; how local dependence inflates 3PL slopes | ICAR scored right/wrong (`ability` from psychTools) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/02_dichotomous_models.ipynb) |
| [3. Models for polytomous items](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/03_polytomous.ipynb) | PCM, GPCM, GRM and the nominal response model; nested and non-nested comparisons; reading reversed GPCM thresholds; checking the category order with the nominal model's category scores; category curves, information and reliability; merging sparse categories; S-X2 | Conscientiousness scale of `bfi`: 2800 people, 5 six-point items (psych) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/03_polytomous.ipynb) |
| [4. Scoring and reporting](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/04_scoring_and_reporting.ipynb) | EAP, MAP, ML and WLE with missing answers; plausible values; summed-score conversion tables to a reporting scale; reliability and conditional standard errors; the accuracy and consistency of level decisions; person fit | ICAR scored right/wrong, all 1525 people | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/04_scoring_and_reporting.ipynb) |
| [5. Differential item functioning](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/05_dif.ipynb) | Mantel–Haenszel and logistic regression; multiple-group IRT screening with anchor purification; effect sizes and DTF; item curves by group; score tests of the anchors; how DIF changes the comparison of group means | Verbal aggression: 316 people, 24 items, by gender (`VerbAgg` from lme4) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/05_dif.ipynb) |
| [6. Survey data](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/06_survey_data.ipynb) | Cluster-robust standard errors for students sampled within schools; local dependence within item units; latent regression on background variables; plausible values with and without the background model; regression on plausible values combined with Rubin's rules | PISA 2009 mathematics, Austria: 565 students in 51 schools, 11 items (`data.pisaMath` from sirt) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/06_survey_data.ipynb) |
| [7. Linking and equating](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/07_linking_equating.ipynb) | Linking two separately fitted forms by the Stocking–Lord and Haebara methods; screening common items for drift; concurrent calibration of two groups; IRT true-score and observed-score equating with standard errors; linking 14 forms at once and in a chain | TIMSS 2007 mathematics, Russia: 4472 eighth-graders in 14 randomly assigned booklets (`data.timss07.G8.RUS` from sirt) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/07_linking_equating.ipynb) |
| [8. Item banks and FIPC](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/08_item_bank_fipc.ipynb) | Building an item bank and saving it as CSV; fixed item parameter calibration of a new form; comparison with separate calibration and linking; checking the fixed items; a shift of a whole block that item checks miss; adding new items to the bank | TIMSS 2007 mathematics, Russia (as in tutorial 7) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/08_item_bank_fipc.ipynb) |
| [9. Multidimensional and bifactor models](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/09_multidimensional.ipynb) | Local dependence by item type; a confirmatory three-factor model; bifactor models, including one whose specific factor cannot be estimated; standardized loadings and explained common variance; standard errors of scores with and without the local dependence; projective IRT | ICAR, 16 items of four types (as in tutorials 2 and 4) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/09_multidimensional.ipynb) |
| [10. Latent distributions that are not normal](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/10_nonnormal_latent.ipynb) | A scale with a strong floor; empirical histograms, Davidian curves (degree chosen by AIC/BIC) and normal mixtures with several starting values; the shape of the estimated distributions from plausible values; effects on item parameters and on scores at the ends | Negative-affect words of the Motivational State Questionnaire: 2975 people, 10 items rated 0–3 (`msqR` from psychTools) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/10_nonnormal_latent.ipynb) |
| [11. Constraints, LLTM and user-defined models](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/11_constraints_lltm_custom.ipynb) | Item difficulties from item features (LLTM) and their interactions; a common slope and its equivalence to the Rasch model; constraints written in the parameter table; likelihood-ratio tests of constraints; a normal-ogive item model written in Python | Verbal aggression questionnaire (as in tutorial 5) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/11_constraints_lltm_custom.ipynb) |
| [12. Inference and simulation](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/12_inference_simulation.ipynb) | Oakes, sandwich and cross-product standard errors; Wald tests of linear and nonlinear hypotheses against likelihood-ratio tests; profile-likelihood intervals; parametric and nonparametric bootstrap, and a bootstrap test of $M_2$; a simulation of sample size, failed fits and coverage | LSAT6 (as in tutorial 0) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/12_inference_simulation.ipynb) |
| [13. Testlets](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/13_testlets.ipynb) | Residual correlations within and across item units; a bifactor model whose specific slopes cannot be estimated from three items; a testlet model with equal specific slopes; effects on scores, standard errors and reliability; testlets scored as polytomous items; a simulation of how far a unidimensional model overstates reliability | PISA 2009 reading, Austria: 623 students, 12 items in 4 units (`data.pisaRead` from sirt) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/13_testlets.ipynb) |
| [14. Guessing and priors](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/14_priors_guessing.ipynb) | A mixed-format model (3PL for multiple-choice, 2PL for constructed-response items); boundary estimates of the lower asymptote by maximum likelihood; beta priors by the number of options and their strength; an item whose curve maximum likelihood distorts; standard errors of low scores; a recovery simulation; the 4PL with priors | TIMSS 2007 mathematics, Russia (as in tutorial 7) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/14_priors_guessing.ipynb) |
| [15. Test assembly and classification accuracy](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/15_test_assembly.ipynb) | Item information at a cut score; 20-item tests under content quotas, peaked at the cut, random and maximin; classification accuracy and consistency by Rudner's and Lee's methods checked by simulation; accuracy by test length; parallel tests | Item bank from TIMSS 2007 mathematics, Russia (as in tutorial 7) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/15_test_assembly.ipynb) |

The tutorials are also available in Japanese:
[0](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/00_quickstart.ja.ipynb),
[1](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/01_test_development.ja.ipynb),
[2](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/02_dichotomous_models.ja.ipynb),
[3](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/03_polytomous.ja.ipynb),
[4](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/04_scoring_and_reporting.ja.ipynb),
[5](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/05_dif.ja.ipynb),
[6](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/06_survey_data.ja.ipynb),
[7](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/07_linking_equating.ja.ipynb),
[8](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/08_item_bank_fipc.ja.ipynb),
[9](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/09_multidimensional.ja.ipynb),
[10](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/10_nonnormal_latent.ja.ipynb),
[11](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/11_constraints_lltm_custom.ja.ipynb),
[12](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/12_inference_simulation.ja.ipynb),
[13](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/13_testlets.ja.ipynb),
[14](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/14_priors_guessing.ja.ipynb),
[15](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/15_test_assembly.ja.ipynb).

- The data are downloaded when the notebooks run: LSAT6, `bfi` and `VerbAgg` from
  [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), the ICAR and `msqR` data from the CRAN mirror of
  the psychTools package (read with [pyreadr](https://pypi.org/project/pyreadr/)) and the PISA and
  TIMSS data from the CRAN mirror of the sirt package (read with [rdata](https://pypi.org/project/rdata/)); the
  first cell installs the reader. They are not distributed with flexpyirt.
- Tutorials 1, 2 and 4 follow one test from the raw answers to the reported scores, but each notebook
  runs on its own.
- Each notebook takes a minute or a few on Colab's CPU, most of it compiling the models the first
  time they are fitted.
- The [case studies](case-studies.md) analyse two more data sets from start to finish, and the
  [user guide](guide.md) explains each function in more detail.

## References

- Bock, R. D., & Lieberman, M. (1970). Fitting a response model for *n* dichotomously scored
  items. *Psychometrika*, 35(2), 179–197.
- Bradlow, E. T., Wainer, H., & Wang, X. (1999). A Bayesian random effects model for testlets. *Psychometrika*,
  64(2), 153–168.
- Condon, D. M., & Revelle, W. (2014). The International Cognitive Ability Resource: Development and
  initial validation of a public-domain measure. *Intelligence*, 43, 52–64.
- De Boeck, P., & Wilson, M. (Eds.). (2004). *Explanatory item response models: A generalized linear
  and nonlinear approach*. Springer.
- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
- Fischer, G. H. (1973). The linear logistic test model as an instrument in educational research. *Acta
  Psychologica*, 37(6), 359–374.
- Gibbons, R. D., & Hedeker, D. R. (1992). Full-information item bi-factor analysis. *Psychometrika*, 57(3),
  423–436.
- Goldberg, L. R. (1999). A broad-bandwidth, public domain, personality inventory measuring the
  lower-level facets of several five-factor models. In I. Mervielde, I. Deary, F. De Fruyt, &
  F. Ostendorf (Eds.), *Personality psychology in Europe* (Vol. 7, pp. 7–28). Tilburg University Press.
- Ip, E. H. (2010). Empirically indistinguishable multidimensional IRT and locally dependent unidimensional item
  response models. *British Journal of Mathematical and Statistical Psychology*, 63(2), 395–416.
- Kim, S. (2006). A comparative study of IRT fixed parameter calibration methods. *Journal of Educational
  Measurement*, 43(4), 355–381.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- Lord, F. M. (1952). *A theory of test scores* (Psychometric Monograph No. 7). Psychometric Society.
- Mislevy, R. J. (1984). Estimating latent distributions. *Psychometrika*, 49(3), 359–381.
- Mislevy, R. J. (1986). Bayes modal estimation in item response models. *Psychometrika*, 51(2), 177–195.
- OECD. (2012). *PISA 2009 technical report*. OECD Publishing.
- Reise, S. P. (2012). The rediscovery of bifactor measurement models. *Multivariate Behavioral Research*, 47(5),
  667–696.
- Revelle, W. (2024). *psych: Procedures for psychological, psychometric, and personality research*
  [R package]. <https://CRAN.R-project.org/package=psych>
- Revelle, W. (2024). *psychTools: Tools to accompany the 'psych' package for psychological research*
  [R package]. <https://CRAN.R-project.org/package=psychTools>
- Revelle, W., & Anderson, K. J. (1998). *Personality, motivation and cognitive performance* (Final report to the
  Army Research Institute on contract MDA 903-93-K-0008). Northwestern University.
- Robitzsch, A. (2024). *sirt: Supplementary item response theory models* [R package].
  <https://CRAN.R-project.org/package=sirt>
- van der Linden, W. J. (2005). *Linear models for optimal test design*. Springer.
- Watson, D., Clark, L. A., & Tellegen, A. (1988). Development and validation of brief measures of positive and
  negative affect: The PANAS scales. *Journal of Personality and Social Psychology*, 54(6), 1063–1070.
- Woods, C. M. (2007). Empirical histograms in item response theory with ordinal data. *Educational and
  Psychological Measurement*, 67(1), 73–87.
- Woods, C. M., & Lin, N. (2009). Item response theory with estimation of the latent density using Davidian curves.
  *Applied Psychological Measurement*, 33(2), 102–117.
