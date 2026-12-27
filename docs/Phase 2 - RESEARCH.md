---
type: research
status: 100 papers, all scored 3 or higher
as_of: 2026-12-24
---

# Phase 2 - RESEARCH

100 papers in two sets of 50 (1 to 50, then 51 to 100) for the problem in [[Phase 2 - MAIN]]. P1, P2 and P3 are the experiments in [[Phase 2. Transcripts]].

**Fit** is a 1 to 5 score from a separate Sonnet verifier, which also checked that each paper exists and that the descriptions hold up. 5 = answers a phase 2 problem or planned experiment almost as is, 4 = strong with some adapting, 3 = useful in a limited way. Papers below 3 were left out. Here: 6 at 5, 30 at 4, 64 at 3.

Most papers were checked on their abstract, not the full text. Read the paper before building on it. The arXiv entries show the year first posted.

## A. Reading several layers at once

### 1. Nonparametric Bayes Modeling of Multivariate Categorical Data

David B. Dunson and Chuanhua Xing, 2009. [Link](https://doi.org/10.1198/jasa.2009.tm08439). **Fit: 4/5**

- **What it is:** A Bayesian mixture of product multinomials for joint distributions over many categorical variables.
- **Why it fits:** Directly targets the sparse four-type table (90,281 combinations, 3,707 holding half the frames): a combination gets probability through shared latent classes instead of its own count. Also gives a test of independence between layers. Needs thinning, since frames are not independent.

### 2. Multi‐Omics Factor Analysis—a framework for unsupervised integration of multi‐omics data sets

Ricard Argelaguet et al., 2018. [Link](https://doi.org/10.15252/msb.20178124). **Fit: 4/5**

- **What it is:** An unsupervised factor model that finds factors shared across several data types and factors private to one.
- **Why it fits:** Answers 'does the four-way state carry more than each layer alone' as a variance table: how much of each layer's block is shared and how much is its own. Fits fill B, whose blocks are numeric.

### 3. Coupled hidden Markov models for complex action recognition

Matthew Brand et al., 1997. [Link](https://doi.org/10.1109/cvpr.1997.609450). **Fit: 3/5**

- **What it is:** Links several hidden Markov chains so each chain's next state depends on the others' current states, keeping the chains separate.
- **Why it fits:** Closest classical model to the four-layer setup: four chains, coupled in time, none of them the main one. The coupling terms are a parametric version of P1's 4 by 4 'which layer leads which' table.

### 4. Similarity network fusion for aggregating data types on a genomic scale

Bo Wang et al., 2014. [Link](https://doi.org/10.1038/nmeth.2810). **Fit: 3/5**

- **What it is:** Builds a similarity network per data type and fuses them into one by iterative message passing.
- **Why it fits:** Each layer already ships a gap table, which converts to a similarity network. Fusion then gives one similarity between moments or players without a joint vocabulary. Works on samples of pieces or players, not all 1.3 million frames.

### 5. Multimodal Transformer for Unaligned Multimodal Language Sequences

Yao-Hung Hubert Tsai et al., 2019. [Link](https://arxiv.org/abs/1906.00295v1). **Fit: 3/5**

- **What it is:** A transformer whose cross-modal attention lets one stream attend to another without aligning them first.
- **Why it fits:** Directional layer-to-layer attention matches P2's idea of heads looking at one layer at a time. Our layers already share the 0.1 s frame clock, so the part that handles unaligned streams is not needed; only piece borders and lengths differ.

## B. Measuring what one layer says about another

### 6. Measuring Information Transfer

Thomas Schreiber, 2000. [Link](https://arxiv.org/abs/nlin/0001042v1). **Fit: 5/5**

- **What it is:** Introduces transfer entropy, a directed measure of how much one process's past helps predict another beyond its own past.
- **Why it fits:** It is P1's question as one number: does layer B's past reduce uncertainty about A's next step beyond A's own past, and is it asymmetric.

### 7. Nonnegative Decomposition of Multivariate Information

Paul L. Williams and Randall D. Beer, 2010. [Link](https://arxiv.org/abs/1004.2515v1). **Fit: 4/5**

- **What it is:** Defines partial information decomposition: splitting what several sources say about a target into unique, redundant and synergistic parts.
- **Why it fits:** Puts exact terms on problem 1: what is in the four-way state that no layer has alone (synergy), and what all say (redundancy). It would refine the '41% of layer 4's uncertainty removed' result.

### 8. Quantifying & Modeling Multimodal Interactions: An Information Decomposition Framework

Paul Pu Liang et al., 2023. [Link](https://arxiv.org/abs/2302.12247v5). **Fit: 4/5**

- **What it is:** Two estimators of redundancy, uniqueness and synergy that scale to high-dimensional inputs, tested on multimodal datasets.
- **Why it fits:** Makes the decomposition above usable on the frame row, whose blocks are too large for count tables. Handles two sources at a time, so run it on layer pairs.

### 9. Nonsense correlations in neuroscience

Kenneth D. Harris, 2020. [Link](https://doi.org/10.1101/2020.11.29.402719). **Fit: 4/5**

- **What it is:** Compares ways of testing correlation between slowly drifting time series; several, including circular shifting, can give many false positives.
- **Why it fits:** A direct check on the project's luck control. P1 slides the other layers by a quarter of the play, and this paper shows shift-based nulls can fail on drifting signals. Points to alternatives such as swapping in the other layers from a different play.

### 10. Conditional modeling and the jitter method of spike resampling

Asohan Amarasingham et al., 2012. [Link](https://doi.org/10.1152/jn.00633.2011). **Fit: 4/5**

- **What it is:** Reviews jitter resampling: testing for fine timing by moving events within small windows while keeping the slower structure.
- **Why it fits:** A second luck control for P1. Moving cuts by a few frames inside a window keeps the slow play clock and breaks only the fine timing, where a quarter-play slide also breaks the clock.

### 11. Event coincidence analysis for quantifying statistical interrelationships between event time series: On the role of flood events as triggers of epidemic outbreaks

Jonathan Friedemann Donges et al., 2016. [Link](https://doi.org/10.1140/epjst/e2015-50233-y). **Fit: 4/5**

- **What it is:** Counts how often events in one series are preceded or followed by events in another within a time window, with significance tests.
- **Why it fits:** A simple test of 'does a cut in one layer announce a cut in another a few frames later', with separate precursor and trigger rates for direction. Its analytic test assumes independent random events, so use a resampled null.

### 12. A General Framework for Inference on Algorithm-Agnostic Variable Importance

Brian D. Williamson et al., 2022. [Link](https://doi.org/10.1080/01621459.2021.2003200). **Fit: 4/5**

- **What it is:** A framework for inference on how much a group of features adds to the best achievable prediction, whatever algorithm is used.
- **Why it fits:** Leave-one-layer-out scores with confidence intervals: each layer is a feature group, and importance is the loss in prediction when it is removed. The play or player should be the independent unit.

### 13. Entropy and inference, revisited

Ilya Nemenman et al., 2001. [Link](https://arxiv.org/abs/physics/0108025v2). **Fit: 3/5**

- **What it is:** A Bayesian entropy estimator for the regime where samples are far fewer than possible outcomes.
- **Why it fits:** Joint-type entropies from raw counts will be biased with 90,281 occurring combinations. This estimator and its error bars suit the undersampled case.

### 14. Detecting and quantifying causal associations in large nonlinear time series datasets

Jakob Runge et al., 2019. [Link](https://doi.org/10.1126/sciadv.aau4996). **Fit: 3/5**

- **What it is:** PCMCI: finds lagged links among many time series by conditional independence tests that account for each series' own past.
- **Why it fits:** Extends the 4 by 4 lead table by asking whether B leads A once C and D are also accounted for. Four layers from the same x and y do not meet its causal assumptions, so read links as prediction only.

### 15. Measuring diversity: the importance of species similarity

Tom Leinster and Christina A. Cobbold, 2012. [Link](https://doi.org/10.1890/10-2402.1). **Fit: 3/5**

- **What it is:** A family of diversity measures that accounts for similarity between categories as well as their frequencies.
- **Why it fits:** Counts the effective number of types in a layer using the gap table, so near-duplicate types are not counted twice. The gaps must first be turned into similarities with a chosen scale. Each layer uses different units, so counts are not automatically comparable across layers.

### 16. GAIT: A Geometric Approach to Information Theory

Jose Gallego-Posada et al., 2019. [Link](https://doi.org/10.48550/arxiv.1906.08325). **Fit: 3/5**

- **What it is:** Builds entropy, mutual information and divergence that take similarity between symbols into account.
- **Why it fits:** 'Uncertainty removed' across layers that respects the gap tables: confusing two neighbouring types costs little. This is the constraint 'never only same or different' written into the measure. The gaps must first be turned into similarities, and some of the theory rests on an unproven conjecture.

### 17. The Conditional Permutation Test for Independence While Controlling for Confounders

Thomas B. Berrett et al., 2019. [Link](https://doi.org/10.1111/rssb.12340). **Fit: 3/5**

- **What it is:** A permutation test for whether X and Y are related given confounders Z, permuting in a way that respects the X to Z relation.
- **Why it fits:** Asks whether two layers are linked beyond clock, position and side, which is the floor in P1. Needs a model of the layer given the clock and whole-play units.

## C. What happens next, and when

### 18. It's About Time: Using Discrete-Time Survival Analysis to Study Duration and the Timing of Events

Judith D. Singer and John B. Willett, 1993. [Link](https://doi.org/10.3102/10769986018002155). **Fit: 5/5**

- **What it is:** Tutorial on modelling whether and when an event happens in discrete time periods, including censored cases.
- **Why it fits:** The plain version of P1's 'when' and P3.3: a per-frame chance that layer A cuts now. Pieces cut short by the end of the play become censored cases, matching the rule to mark them and not fill them.

### 19. A Scalable Discrete-Time Survival Model for Neural Networks

Michael F. Gensheimer and Balasubramanian Narasimhan, 2018. [Link](https://arxiv.org/abs/1805.00917v3). **Fit: 5/5**

- **What it is:** A neural network that outputs a discrete-time hazard per interval, trained with minibatches and handling censoring.
- **Why it fits:** Fits P2's second head exactly: frames until the next cut as a per-frame hazard, giving a curve and not one number.

### 20. A Point Process Framework for Relating Neural Spiking Activity to Spiking History, Neural Ensemble, and Extrinsic Covariate Effects

Wilson A. Truccolo et al., 2005. [Link](https://doi.org/10.1152/jn.00697.2004). **Fit: 5/5**

- **What it is:** A discrete-time point process framework relating one neuron's firing probability to its own history, the other neurons' activity and outside covariates.
- **Why it fits:** The same nested design as P1's 'when': a layer's chance of cutting now, from its own past, the other layers' past, and clock and position. Can be fitted as a logistic regression per frame.

### 21. Attention is not Explanation

Sarthak Jain and Byron C. Wallace, 2019. [Link](https://arxiv.org/abs/1902.10186v3). **Fit: 4/5**

- **What it is:** Shows attention weights often disagree with gradient-based importance and that different weights can give the same prediction.
- **Why it fits:** Backs the caution already in the transcripts: read P2's attention as where it looked and confirm with leave-one-layer-out scores.

### 22. Spatio-temporal correlations and visual signalling in a complete neuronal population

Jonathan W. Pillow et al., 2008. [Link](https://doi.org/10.1038/nature07140). **Fit: 4/5**

- **What it is:** Fits a coupled point process model to a full population of retinal neurons and measures how much the coupling adds to prediction.
- **Why it fits:** Coupling filters show how a cut in layer B raises or lowers the chance of a cut in layer A at each lag of a few frames, and comparing models with and without coupling is P1's gain over own past.

### 23. Competing risks analysis for discrete time‐to‐event data

Matthias C. Schmid and Moritz Berger, 2020. [Link](https://doi.org/10.1002/wics.1529). **Fit: 4/5**

- **What it is:** Reviews discrete-time survival methods for events that can be of several kinds.
- **Why it fits:** Joins P1's two targets: per frame, the chance of a cut and which type follows it. Rare types need grouping or shrinkage because there can be over 100 types.

### 24. Strictly Proper Scoring Rules, Prediction, and Estimation

Tilmann Gneiting and Adrian E. Raftery, 2007. [Link](https://doi.org/10.1198/016214506000001437). **Fit: 4/5**

- **What it is:** Sets out which scoring rules reward honest probability forecasts, including rules that use distances between outcomes.
- **Why it fits:** P1 to P3 give distributions over types and times. Log score and the energy or kernel type scores, which can use the gap tables, make the comparisons fair across models. A gap-based score is only proper if the gap table meets a mathematical condition (negative type), so check or transform the table first.

### 25. Recurrent Marked Temporal Point Processes: Embedding Event History to Vector

Nan Du et al., 2016. [Link](https://doi.org/10.1145/2939672.2939875). **Fit: 3/5**

- **What it is:** A recurrent network that jointly models the time and the type (marker) of the next event from the event history.
- **Why it fits:** Cuts are events with a time and a type, so this predicts 'what' and 'when' together. A compact baseline for P2.

### 26. Neural Temporal Point Processes: A Review

Oleksandr Shchur et al., 2021. [Link](https://arxiv.org/abs/2104.03528v5). **Fit: 3/5**

- **What it is:** Reviews neural temporal point processes: design choices, training, uses and open problems.
- **Why it fits:** A map for choosing how to model the time and type of cuts across four layers before building P2 or P3.3.

### 27. Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting

Bryan Lim et al., 2019. [Link](https://arxiv.org/abs/1912.09363v3). **Fit: 3/5**

- **What it is:** A forecasting model with static context, variable selection and attention, giving interpretable multi-horizon predictions with quantiles.
- **Why it fits:** Has separate slots for what P1 and P2 have: static context (position, side), known clock inputs and past-only observed inputs. Its variable selection is a second reading of which layer matters.

### 28. iTransformer: Inverted Transformers Are Effective for Time Series Forecasting

Yong Liu et al., 2023. [Link](https://arxiv.org/abs/2310.06625v4). **Fit: 3/5**

- **What it is:** iTransformer: makes each variable a token, so attention runs across variables and not across time steps.
- **Why it fits:** With layers as tokens, attention becomes layer-to-layer, which is closer to the phase 2 question than frame-to-frame attention.

### 29. Bayesian Nonparametric Modeling of Higher Order Markov Chains

Abhra Sarkar and David B. Dunson, 2016. [Link](https://doi.org/10.1080/01621459.2015.1115763). **Fit: 3/5**

- **What it is:** A Bayesian model of higher-order Markov chains that selects which lags matter and shares strength across histories.
- **Why it fits:** Tells how many past pieces matter for the next type without a full table of histories, and gives uncertainty. Best suited to the smaller vocabularies.

### 30. Bayesian Conditional Tensor Factorizations for High-Dimensional Classification

Yun Yang and David B. Dunson, 2016. [Link](https://doi.org/10.1080/01621459.2015.1029129). **Fit: 3/5**

- **What it is:** A Bayesian tensor factorization for predicting a categorical response from many categorical predictors and their interactions, with selection of predictors.
- **Why it fits:** Predict layer A's next type from the finished types of the others, plus the numbers so far of their running pieces cut into bins, with interactions, without a cell for each of the 90,281 combinations. Selection says which layers matter.

### 31. Bayesian Context Trees: Modelling and Exact Inference for Discrete Time Series

Ioannis Kontoyiannis et al., 2022. [Link](https://doi.org/10.1111/rssb.12511). **Fit: 3/5**

- **What it is:** Bayesian variable-memory Markov chains with exact and fast inference of the model and its predictions.
- **Why it fits:** An own-past baseline for P1 that picks how far back to look instead of fixing two pieces. Needs a small alphabet, so layer 4's 18 types fit best.

### 32. Attention is not not Explanation

Sarah Wiegreffe and Yuval Pinter, 2019. [Link](https://doi.org/10.18653/v1/d19-1002). **Fit: 3/5**

- **What it is:** Argues that attention can be informative depending on the definition of explanation, and proposes tests for when it is.
- **Why it fits:** Gives checks to run on P2's attention, such as comparing with frozen uniform weights, before saying anything about where it looked.

### 33. On Calibration of Modern Neural Networks

Chuan Guo et al., 2017. [Link](https://doi.org/10.48550/arxiv.1706.04599). **Fit: 3/5**

- **What it is:** Shows modern neural networks are often overconfident and that simple temperature scaling largely fixes it.
- **Why it fits:** P2's type probabilities and hazards should be checked for calibration before being compared with P3's uncertainty.

## D. Small counts and per-player numbers

### 34. A hierarchical Dirichlet language model

David Mackay and Linda C. Bauman Peto, 1995. [Link](https://doi.org/10.1017/s1351324900000218). **Fit: 5/5**

- **What it is:** A bigram language model whose next-word probabilities shrink toward a shared distribution through a Dirichlet prior.
- **Why it fits:** The same problem as P3.1: 'after type A comes type B' tables with many rare rows. Shows how to learn the prior strength from the data instead of picking it.

### 35. Meta-Analytics: Tools for Understanding the Statistical Properties of Sports Metrics

Alexander Franks et al., 2016. [Link](https://arxiv.org/abs/1609.09830v1). **Fit: 5/5**

- **What it is:** Defines stability, discrimination and independence scores for sports metrics.
- **Why it fits:** Provides the scorecard for whether anything about the player survives: does a metric repeat, does it separate players, does it add something new. Directly relevant to the 1 to 6% between-player finding.

### 36. Data Analysis Using Stein's Estimator and its Generalizations

Bradley Efron and Carl N. Morris, 1975. [Link](https://doi.org/10.1080/01621459.1975.10479864). **Fit: 4/5**

- **What it is:** Shows on real data, including baseball averages, that shrinking many estimates toward a common mean cuts total error.
- **Why it fits:** The basis of P3.2: a player with 8 pieces is pulled toward his position's average and one with 300 mostly keeps his own value.

### 37. Multilevel (Hierarchical) Modeling: What It Can and Cannot Do

Andrew E. Gelman, 2006. [Link](https://doi.org/10.1198/004017005000000661). **Fit: 4/5**

- **What it is:** Explains what multilevel models do well (prediction, partial pooling) and where they do not support causal claims.
- **Why it fits:** Guides the hierarchical player model, with players inside positions, and what may be claimed from it.

### 38. A multilevel model with heterogeneous variances for snap timing in the National Football League

Quang Nguyen and Ronald Yurko, 2025. [Link](https://doi.org/10.1093/jrsssa/qnaf185). **Fit: 4/5**

- **What it is:** A Bayesian multilevel model of snap timing in which quarterbacks affect the variance as well as the mean, using NFL tracking data.
- **Why it fits:** A worked NFL example of P3.2. It also raises an untested place for player identity to survive: how consistent a player is, not only his average.

### 39. Bayesian Semiparametric Mixed Effects Markov Models With Application to Vocalization Syntax

Abhra Sarkar et al., 2018. [Link](https://doi.org/10.1080/01621459.2018.1423986). **Fit: 4/5**

- **What it is:** A Bayesian mixed effects Markov model for syllable sequences, with group covariates and individual-level effects on transitions.
- **Why it fits:** P3.1 and P3.2 in one model: next-type tables that differ by position or context, with each player's deviation shrunk toward the group. Built for a small set of syllables, so larger vocabularies need reducing first.

### 40. Repeatability for Gaussian and non‐Gaussian data: a practical guide for biologists

Shinichi Nakagawa and Holger Schielzeth, 2010. [Link](https://doi.org/10.1111/j.1469-185x.2010.00141.x). **Fit: 4/5**

- **What it is:** A guide to estimating repeatability, the share of variance between individuals, for normal and non-normal data.
- **Why it fits:** The between-player shares in MAIN (1 to 6% inside a type, under 1% for cut cost) are repeatabilities. Gives estimators with intervals, including for counts and proportions such as type use.

### 41. Why we (usually) don't have to worry about multiple comparisons

Andrew Gelman et al., 2009. [Link](https://arxiv.org/abs/0907.2478v1). **Fit: 3/5**

- **What it is:** Argues that partial pooling in multilevel models largely handles multiple-comparison worries.
- **Why it fits:** Phase 2 reads very many type-by-player and type-by-outcome cells. Shrinking them together is an alternative to correcting each one.

### 42. A new method for non-parametric multivariate analysis of variance

Marti Jane Anderson, 2001. [Link](https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x). **Fit: 3/5**

- **What it is:** PERMANOVA: splits variation in any distance matrix between factors and tests it by permutation.
- **Why it fits:** Runs directly on the gap tables to ask how much of the difference between pieces belongs to player, position, drill or route, with no type labels. Permute whole plays or players, not frames.

## E. Types, their gaps and longer units

### 43. Learning with a Wasserstein Loss

Charlie Frogner et al., 2015. [Link](https://arxiv.org/abs/1506.05439v3). **Fit: 4/5**

- **What it is:** Trains classifiers with a Wasserstein loss that uses a known distance between classes.
- **Why it fits:** Every layer has a table of gaps between types. Adding a term built on that table to the usual cross-entropy loss makes a near miss cost less, as the constraints ask. Add it, do not replace cross-entropy: the paper's best results combine the two kinds of loss.

### 44. Predictability and hierarchy in Drosophila behavior

Gordon J Berman et al., 2016. [Link](https://doi.org/10.1073/pnas.1607601113). **Fit: 3/5**

- **What it is:** Finds that fly behaviour is organized hierarchically, with transitions predictable over long times beyond a simple Markov model.
- **Why it fits:** Offers a test for our sequences: how far ahead types stay predictable, and whether types that predict the same futures form coarser groups. A route to a smaller cross-layer vocabulary.

### 45. Neural Word Embedding as Implicit Matrix Factorization

Omer Levy and Yoav Goldberg, 2014. [Link](https://openalex.org/W2125031621). **Fit: 3/5**

- **What it is:** Shows that skip-gram word embedding factorizes a shifted pointwise mutual information matrix.
- **Why it fits:** Types can be embedded by what occurs beside them, in time or in other layers, from a count matrix. Gives a usage-based gap between types to set beside the shape-based gap tables.

## F. Shared cuts and recurring patterns

### 46. Selective review of offline change point detection methods

Charles Truong et al., 2018. [Link](https://arxiv.org/abs/1801.00718v3). **Fit: 3/5**

- **What it is:** Reviews offline change point detection by cost function, search method and penalty.
- **Why it fits:** A common frame for comparing how path, speed and angle cut, and for choosing a method if agreed boundaries across layers (D13) are built. The layers' own cuts stay frozen.

### 47. Matrix Profile VI: Meaningful Multidimensional Motif Discovery

Chin‐Chia Michael Yeh et al., 2017. [Link](https://doi.org/10.1109/icdm.2017.66). **Fit: 3/5**

- **What it is:** Finds repeated patterns in multidimensional series and argues that requiring all dimensions to match rarely gives meaningful motifs.
- **Why it fits:** Warns against looking for patterns that repeat in all four layers at once and gives a way to find those shared by only some layers.

## G. Football outcomes, and testing safely

### 48. Leakage and the Reproducibility Crisis in ML-based Science

Sayash Kapoor and Arvind Narayanan, 2022. [Link](https://arxiv.org/abs/2207.07048v1). **Fit: 4/5**

- **What it is:** Surveys data leakage across ML-based science, gives a taxonomy and a checklist-style model info sheet.
- **Why it fits:** The full frame row knows the future (final type, length, play max). The taxonomy is a check for P1 to P3: past-only inputs, player-level folds and the 75 locked players.

### 49. Here Comes the STRAIN: Analyzing Defensive Pass Rush in American Football with Player Tracking Data

Quang Nguyen et al., 2023. [Link](https://arxiv.org/abs/2305.10262v3). **Fit: 3/5**

- **What it is:** STRAIN: a frame-level measure of pass-rush pressure from tracking data, checked for stability and predictive value.
- **Why it fits:** A possible per-frame outcome for DL and EDGE, where sacks are too rare. It is defined for pass rushers, not blockers, so it is not an OL outcome as is. It needs quarterback positions and who is rushing, which MAIN does not list; check the raw data first. Also shows a multilevel model for player effects.

### 50. Cross‐validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure

David R. Roberts et al., 2017. [Link](https://doi.org/10.1111/ecog.02881). **Fit: 3/5**

- **What it is:** Reviews how ordinary cross-validation underestimates error on data with time, space or group structure, and recommends blocking.
- **Why it fits:** Supports splitting by player, and raises the question of plays shared by several players, who should not leak across folds.

# Second set (51 to 100)

Same sections as above, chosen with P1, P2 and P3 in mind.

## A. Reading several layers at once (second set)

### 51. Joint and individual variation explained (JIVE) for integrated analysis of multiple data types

Eric F. Lock et al., 2013. [Link](https://doi.org/10.1214/12-aoas597). **Fit: 3/5**

- **What it is:** Splits several data types measured on the same units into joint structure, individual structure and noise.
- **Why it fits:** Gives how much of the four blocks is shared and how much belongs to each layer, on fill B's numbers. A linear counterpart to factor models.

## B. Measuring what one layer says about another (second set)

### 52. Granger Causality Networks for Categorical Time Series

Alex Tank et al., 2017. [Link](https://arxiv.org/abs/1706.02781v1). **Fit: 4/5**

- **What it is:** Granger causality for categorical series, using the mixture transition distribution and penalized estimation.
- **Why it fits:** Close to P1's lead table for type sequences: which layer's past types enter the prediction of layer A's next type, with the unneeded ones shrunk to zero. The method needs one shared time step with a category at each, so the sequences must first be rebuilt from finished pieces; a running piece's type is not past-only.

### 53. Large-scale directed network inference with multivariate transfer entropy and hierarchical statistical testing

Leonardo Novelli et al., 2019. [Link](https://doi.org/10.1162/netn_a_00092). **Fit: 4/5**

- **What it is:** Builds directed networks by adding sources greedily with multivariate transfer entropy and layered significance tests.
- **Why it fits:** Handles the overlap between layers: B counts only for what it adds after A's past and the sources already chosen. Permutations should be done on whole plays.

### 54. Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance

Giles Hooker et al., 2021. [Link](https://doi.org/10.1007/s11222-021-10057-z). **Fit: 4/5**

- **What it is:** Shows permuting features misleads when features are correlated, and recommends refitting or conditional alternatives.
- **Why it fits:** The four layers are strongly tied together, so shuffling one layer creates frames that never occur. Supports refitting without the layer.

### 55. Investigating Causal Relations by Econometric Models and Cross-spectral Methods

Clive W. J. Granger, 1969. [Link](https://doi.org/10.2307/1912791). **Fit: 3/5**

- **What it is:** Defines Granger causality: one series helps if its past improves prediction of another beyond that series' own past.
- **Why it fits:** The original statement of P1's nested comparison, inputs 2 against inputs 3. Built for stationary linear series, so take the test logic and use models that fit types and cuts.

### 56. Estimating the directed information to infer causal relationships in ensemble neural spike train recordings

Christopher J. Quinn et al., 2010. [Link](https://doi.org/10.1007/s10827-010-0247-2). **Fit: 3/5**

- **What it is:** Estimates directed information between spike trains to infer which neurons influence which.
- **Why it fits:** Cuts are sparse on-off events on a clock, like spikes. Gives a directed, own-past-controlled measure for which layer's cuts lead which.

### 57. Event synchronization: A simple and fast method to measure synchronicity and time delay patterns

Rodrigo Quian Quiroga et al., 2002. [Link](https://doi.org/10.1103/physreve.66.041904). **Fit: 3/5**

- **What it is:** Measures how synchronized two event series are and which one tends to come first, from the relative timing of events.
- **Why it fits:** A quick first look at whether speed, angle and path cuts line up and which comes first, before fitting P1.

### 58. Neural Granger Causality

Alex Tank et al., 2018. [Link](https://arxiv.org/abs/1802.05842v2). **Fit: 3/5**

- **What it is:** Neural networks with sparsity penalties on each input series, so unneeded series drop out of the prediction.
- **Why it fits:** A nonlinear version of the 4 by 4 lead table that also selects how far back each layer matters.

### 59. Quantifying Unique Information

Nils Bertschinger et al., 2014. [Link](https://doi.org/10.3390/e16042161). **Fit: 3/5**

- **What it is:** Defines unique, shared and synergistic information from two sources by an optimization over distributions with fixed pairwise margins.
- **Why it fits:** A well-founded definition of what one layer says about A's next type that another does not. Suits small vocabularies or layer pairs.

### 60. Quantifying high-order interdependencies via multivariate extensions of the mutual information

Fernando E. Rosas et al., 2019. [Link](https://doi.org/10.1103/physreve.100.032305). **Fit: 3/5**

- **What it is:** Introduces O-information, one number for whether a set of variables is mostly redundant or mostly synergistic.
- **Why it fits:** Applies to all four types at once: do the layers mostly repeat each other or say something only together? Needs undersampling corrections given 90,281 combinations.

### 61. Correcting for the Sampling Bias Problem in Spike Train Information Measures

Stefano Panzeri et al., 2007. [Link](https://doi.org/10.1152/jn.00559.2007). **Fit: 3/5**

- **What it is:** Compares methods for removing sampling bias from information estimates and gives practical advice.
- **Why it fits:** Tells which correction to use for uncertainty removed when type counts are small, which matters when comparing layers with 181 and 18 types.

### 62. Mutual Information between Discrete and Continuous Data Sets

Brian C. Ross, 2014. [Link](https://doi.org/10.1371/journal.pone.0087357). **Fit: 3/5**

- **What it is:** A nearest-neighbour estimator of mutual information between a discrete and a continuous variable.
- **Why it fits:** Links a type in one layer to exact numbers in another without binning them, such as speed type against amount turned.

### 63. Information theoretic measures for clusterings comparison: is a correction for chance necessary?

Nguyen Xuan Vinh et al., 2009. [Link](https://doi.org/10.1145/1553374.1553511). **Fit: 3/5**

- **What it is:** Studies clustering comparison measures and shows the need to correct mutual information for chance.
- **Why it fits:** Chance agreement grows with the number of types, so overlap between layers of 181, 156, 48 and 18 types needs this correction. The correction assumes independent items, so it does not replace the slid-play luck check.

## C. What happens next, and when (second set)

### 64. DeepHit: A Deep Learning Approach to Survival Analysis With Competing Risks

Changhee Lee et al., 2018. [Link](https://doi.org/10.1609/aaai.v32i1.11842). **Fit: 4/5**

- **What it is:** A network that learns the joint distribution of event time and event type, without assuming a form for the hazard.
- **Why it fits:** P2's two heads in one: when the current piece ends and what type comes. The many rare types need grouping.

### 65. Dynamic-DeepHit: A Deep Learning Approach for Dynamic Survival Analysis With Competing Risks Based on Longitudinal Data

Changhee Lee et al., 2020. [Link](https://doi.org/10.1109/tbme.2019.2909027). **Fit: 4/5**

- **What it is:** Extends DeepHit to update event predictions as new repeated measurements arrive.
- **Why it fits:** Matches the P1 and P2 setting where the forecast is refreshed at every frame using only what has happened so far.

### 66. Discrete Time Rescaling Theorem: Determining Goodness of Fit for Discrete Time Statistical Models of Neural Spiking

Robert Haslinger et al., 2010. [Link](https://doi.org/10.1162/neco_a_00015). **Fit: 4/5**

- **What it is:** Shows the usual rescaling test misleads in coarse discrete time and gives a corrected version.
- **Why it fits:** The version needed at 10 Hz, where pieces last only a handful of frames. Pieces cut off by the play's end need separate handling.

### 67. Assessment and comparison of prognostic classification schemes for survival data

Erika Graf et al., 1999. [Link](https://doi.org/10.1002/%28sici%291097-0258%2819990915/30%2918:17/18%3C2529::aid-sim274%3E3.0.co;2-5). **Fit: 4/5**

- **What it is:** Proposes prediction error scores for survival models with censored data, including the integrated Brier score.
- **Why it fits:** Scores P1's 'when' over the whole curve, and not just error in frames while still using cut-off pieces. The score reweights for cut-offs, and those weights must depend on time since the snap, because the play's end does not cut pieces at random.

### 68. The Mixture Transition Distribution Model for High-Order Markov Chains and Non-Gaussian Time Series

André Berchtold and Adrian E. Raftery, 2002. [Link](https://doi.org/10.1214/ss/1042727943). **Fit: 3/5**

- **What it is:** Models a high-order Markov chain as a weighted mix of one-step contributions from each past value.
- **Why it fits:** A small-parameter next-type model for P1's own-past baseline, with readable weights on how far back matters. The basic model mixes the past of one chain; adding the other layers needs its multi-series extension.

### 69. XGBoost: A Scalable Tree Boosting System

Tianqi Chen and Carlos Guestrin, 2016. [Link](https://doi.org/10.1145/2939672.2939785). **Fit: 3/5**

- **What it is:** A scalable gradient boosted tree system that handles sparse inputs.
- **Why it fits:** A strong plain model for P1's nested inputs, with mixed types and numbers. It gives P2 a serious baseline to beat.

### 70. Tutorial in biostatistics: competing risks and multi‐state models

Hein Putter et al., 2006. [Link](https://doi.org/10.1002/sim.2712). **Fit: 3/5**

- **What it is:** Tutorial on competing risks and multi-state models: moving between states over time with censoring.
- **Why it fits:** Types are states and cuts are transitions. Gives plain estimates for when a piece ends and what follows, with end-of-play cut-offs treated as censored.

### 71. When will you do what? - Anticipating Temporal Occurrences of Activities

Yazan Abu Farha et al., 2018. [Link](https://doi.org/10.1109/cvpr.2018.00560). **Fit: 3/5**

- **What it is:** Predicts the future sequence of actions and how long each lasts from the part of a video seen so far.
- **Why it fits:** The nearest vision task to P1 and P2: given the pieces so far, forecast the next types and their lengths.

### 72. Are Transformers Effective for Time Series Forecasting?

Ailing Zeng et al., 2023. [Link](https://doi.org/10.1609/aaai.v37i9.26317). **Fit: 3/5**

- **What it is:** Shows simple linear models beat many transformers on long-term forecasting benchmarks.
- **Why it fits:** A warning for P2, and support for the rule that a fancier model must beat P1's plain one on the same held-out players.

### 73. Self-Attention with Relative Position Representations

Peter Martin Shaw et al., 2018. [Link](https://doi.org/10.18653/v1/n18-2074). **Fit: 3/5**

- **What it is:** Adds learned relative positions to self-attention.
- **Why it fits:** In P2 what matters is frames before now and frames since a cut, not the absolute frame. Relative positions also reduce leaning on the play clock.

### 74. What went wrong and when? Instance-wise Feature Importance for Time-series Models

Sana Tonekaboni et al., 2020. [Link](https://doi.org/10.48550/arxiv.2003.02821). **Fit: 3/5**

- **What it is:** Scores which features at which time steps shifted a time-series model's prediction.
- **Why it fits:** Says which layer at which frame moved P2's forecast, close to the forecast-shift idea, as an alternative to reading attention.

### 75. Transformer-Based Neural Marked Spatio Temporal Point Process Model for Football Match Events Analysis

Calvin C. K. Yeung et al., 2023. [Link](https://arxiv.org/abs/2302.09276v1). **Fit: 3/5**

- **What it is:** A transformer point process that predicts the time, zone and action of the next soccer event together.
- **Why it fits:** Joint 'what' and 'how soon' in sports, with factored outputs. Close to P2's two heads.

### 76. The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process

Hongyuan Mei and Jason Eisner, 2016. [Link](https://arxiv.org/abs/1612.09328v3). **Fit: 3/5**

- **What it is:** A continuous-time LSTM point process in which past events raise or lower the rates of future event types.
- **Why it fits:** Allows a cut in one layer to excite or suppress cuts in another, which is the question of whether one layer's cut announces another's.

### 77. A Time Series is Worth 64 Words: Long-term Forecasting with Transformers

Yuqi Nie et al., 2022. [Link](https://arxiv.org/abs/2211.14730v2). **Fit: 3/5**

- **What it is:** PatchTST: splits a series into patches used as transformer tokens and treats channels independently.
- **Why it fits:** Smoothed 10 Hz frames are nearly copies of their neighbours. Patches of a few frames are a natural alternative to P2's one-token-per-frame design, and channel independence is a useful ablation.

## D. Small counts and per-player numbers (second set)

### 78. Prior distributions for variance parameters in hierarchical models (comment on article by Browne and Draper)

Andrew E. Gelman, 2006. [Link](https://doi.org/10.1214/06-ba117a). **Fit: 4/5**

- **What it is:** Shows common 'noninformative' variance priors misbehave with few groups and suggests half-t and similar priors.
- **Why it fits:** Between-player variance in P3.2 is small (1 to 6%), so the prior on it can drive the answer, more so with positions as groups.

### 79. An Application of a Mixed‐Effects Location Scale Model for Analysis of Ecological Momentary Assessment (EMA) Data

Donald Hedeker et al., 2008. [Link](https://doi.org/10.1111/j.1541-0420.2007.00924.x). **Fit: 4/5**

- **What it is:** A mixed model where people differ in their variability as well as their average.
- **Why it fits:** Tests whether what survives of a player is how consistent he is inside a type, which averages would miss.

### 80. A psychometrics of individual differences in experimental tasks

Jeffrey N. Rouder and Julia M. Haaf, 2019. [Link](https://doi.org/10.3758/s13423-018-1558-y). **Fit: 4/5**

- **What it is:** Uses hierarchical models to separate trial noise from true individual differences in tasks.
- **Why it fits:** Pieces are trials and players are people. Shows that player-level stability is underestimated when noise from few pieces is ignored.

### 81. Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC

Aki Vehtari et al., 2016. [Link](https://doi.org/10.1007/s11222-016-9696-4). **Fit: 3/5**

- **What it is:** A fast estimate of a Bayesian model's out-of-sample accuracy from a single fit, with diagnostics.
- **Why it fits:** Compares versions of the P3 models. Leaving out single rows is too easy here, so leave out players or plays.

### 82. A General Framework for the Parametrization of Hierarchical Models

Omiros Papaspiliopoulos et al., 2007. [Link](https://doi.org/10.1214/088342307000000014). **Fit: 3/5**

- **What it is:** Compares centered and non-centered ways of writing hierarchical models and when each samples well.
- **Why it fits:** P3.2 has players with 8 pieces and others with 300. The best form depends on how much data each has, so this prevents bad fits.

### 83. Bayesian Workflow

Andrew Gelman et al., 2020. [Link](https://arxiv.org/abs/2011.01808). **Fit: 3/5**

- **What it is:** Lays out steps for building, checking, comparing and expanding Bayesian models.
- **Why it fits:** A checklist for P3: prior checks, simulated data and posterior checks before reading any player number.

### 84. In-season prediction of batting averages: A field test of empirical Bayes and Bayes methodologies

Lawrence D. Brown, 2008. [Link](https://doi.org/10.1214/07-aoas138). **Fit: 3/5**

- **What it is:** Tests empirical Bayes and related methods for predicting later batting averages from early ones with unequal at-bats.
- **Why it fits:** The same shape as P3.2: uneven counts per player, shrinkage and a check on later data. Shows how to test that shrinkage helps.

### 85. The reliability paradox: Why robust cognitive tasks do not produce reliable individual differences

Craig Hedge et al., 2017. [Link](https://doi.org/10.3758/s13428-017-0935-1). **Fit: 3/5**

- **What it is:** Shows tasks with strong, repeatable group effects often have poor reliability across people because people vary little.
- **Why it fits:** A possible explanation, by analogy from cognitive tasks, for the MAIN finding that types say little about the player: a vocabulary built to be common to all may leave little between-player spread.

### 86. Mixed Hidden Markov Models: An Extension of the Hidden Markov Model to the Longitudinal Data Setting

Rachel MacKay Altman, 2007. [Link](https://doi.org/10.1198/016214506000001086). **Fit: 3/5**

- **What it is:** Adds random effects to hidden Markov models so that individuals can differ.
- **Why it fits:** Lets players differ in how they move between types while sharing one vocabulary. With observed types the hidden part can be dropped.

### 87. Functional connectome fingerprinting: identifying individuals using patterns of brain connectivity

Emily S Finn et al., 2015. [Link](https://doi.org/10.1038/nn.4135). **Fit: 3/5**

- **What it is:** Identifies individuals from their brain connectivity patterns by matching one session to another.
- **Why it fits:** The same test as matching a player to himself (72% on raw speeds). Suggests trying the pattern of links between layers as a signature, not only the use of each type.

### 88. A hierarchical Bayesian language model based on Pitman-Yor processes

Yee Whye Teh, 2006. [Link](https://doi.org/10.3115/1220175.1220299). **Fit: 3/5**

- **What it is:** A hierarchical Pitman-Yor language model that backs off from long contexts to short ones, with power-law behaviour.
- **Why it fits:** Type use is heavy-tailed (18 path types hold 90%, 114 are tiny). This handles longer histories, such as the last two types, by backing off when a context is rare.

## E. Types, their gaps and longer units (second set)

### 89. The information bottleneck method

Naftali Tishby et al., 2000. [Link](https://arxiv.org/abs/physics/0004057v1). **Fit: 4/5**

- **What it is:** Compresses one variable while keeping what it says about another.
- **Why it fits:** Merge the four-type combinations into the few states that keep what matters for the next types, a direct answer to problem 2.

### 90. Making Better Mistakes: Leveraging Class Hierarchies With Deep Networks

Luca Bertinetto et al., 2020. [Link](https://doi.org/10.1109/cvpr42600.2020.01252). **Fit: 3/5**

- **What it is:** Uses a class hierarchy in training so that errors land on closer classes.
- **Why it fits:** Serves the rule that near misses count. A tree built from the gap table could play the part of the hierarchy.

### 91. Computational Mechanics: Pattern and Prediction, Structure and Simplicity

Cosma Rohilla Shalizi and James P. Crutchfield, 1999. [Link](https://arxiv.org/abs/cond-mat/9907176v2). **Fit: 3/5**

- **What it is:** Groups pasts that predict the same futures into causal states, the smallest sufficient description.
- **Why it fits:** Defines a joint state by what comes next, not by enumeration. Exact versions need long sequences, so it is mostly a guiding idea for short plays.

### 92. Class-Based n-gram Models of Natural Language

Peter F. Brown et al., 1992. [Link](https://aclanthology.org/J92-4003/). **Fit: 3/5**

- **What it is:** Merges words into classes so that class-to-class transitions keep the most information.
- **Why it fits:** Groups types by what follows them. Could cut 181 path or 156 speed types to a size where next-type tables have enough counts.

### 93. Multichannel Sequence Analysis Applied to Social Science Data

Jacques-Antoine Gauthier et al., 2010. [Link](https://doi.org/10.1111/j.1467-9531.2010.01227.x). **Fit: 3/5**

- **What it is:** Extends optimal matching to several parallel categorical sequences per person.
- **Why it fits:** Compares whole plays on all four type sequences at once, which is the phase 2 data shape. Substitution costs can come from each layer's gap table.

### 94. What Matters in Differences Between Life Trajectories: A Comparative Review of Sequence Dissimilarity Measures

Matthias Studer and Gilbert Ritschard, 2015. [Link](https://doi.org/10.1111/rssa.12125). **Fit: 3/5**

- **What it is:** Reviews dissimilarity measures for categorical sequences and what each is sensitive to: timing, duration or order.
- **Why it fits:** Helps choose how to compare type sequences across plays, and warns that measures differ in what they treat as different.

### 95. Mixture Hidden Markov Models for Sequence Data: The seqHMM Package in R

Satu Helske and Jouni Helske, 2019. [Link](https://doi.org/10.18637/jss.v088.i03). **Fit: 3/5**

- **What it is:** An R package for hidden Markov and mixture models on single and multichannel categorical sequences.
- **Why it fits:** Handles several parallel type sequences with missing values and covariates, giving a small set of joint states. Uses the frozen types as observed data.

### 96. Discovering frequently recurring movement sequences in team-sport athlete spatiotemporal data

Alice J. Sweeting et al., 2017. [Link](https://doi.org/10.1080/02640414.2016.1273536). **Fit: 3/5**

- **What it is:** Finds recurring movement sequences in athlete tracking data by clustering movement features and comparing the strings.
- **Why it fits:** A close sports precedent: turn movement into symbols, then look for recurring sequences and compare groups of players.

### 97. PRISE: LLM-Style Sequence Compression for Learning Temporal Action Abstractions in Control

Ruijie Zheng et al., 2024. [Link](https://arxiv.org/abs/2402.10450v3). **Fit: 3/5**

- **What it is:** Quantizes continuous actions, then applies byte pair encoding to learn variable-length skill tokens.
- **Why it fits:** Merging frequent neighbouring types into longer units is a cheap way to find recurring phrases inside a layer or across layers, since the type sequences already exist.

## G. Football outcomes, and testing safely (second set)

### 98. Inference for the Generalization Error

Claude Nadeau and Yoshua Bengio, 2003. [Link](https://doi.org/10.1023/a:1024068626366). **Fit: 3/5**

- **What it is:** Shows variance across cross-validation repeats is underestimated and gives a corrected test.
- **Why it fits:** With 5 folds, a small gain from adding a layer can look real when it is not. A correction for P1's comparisons.

### 99. Cross-Validation: What Does It Estimate and How Well Does It Do It?

Stephen Bates et al., 2023. [Link](https://doi.org/10.1080/01621459.2023.2197686). **Fit: 3/5**

- **What it is:** Explains what cross-validation error estimates and shows naive intervals are too narrow, with a nested fix.
- **Why it fits:** Every P1 and P2 score needs a range beside it. Folds should stay by player and errors be averaged per player.

### 100. Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn

Belinda Phipson and Gordon K Smyth, 2010. [Link](https://doi.org/10.2202/1544-6115.1585). **Fit: 3/5**

- **What it is:** Shows random permutation p-values must count the observed value, so they are never zero.
- **Why it fits:** Every 'luck' number made from a finite number of slides or shuffles should use this.

