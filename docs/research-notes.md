# Research notes: ideas from quant and equity research, translated to crypto

Started 2026-12-16. These notes say where each candidate feature or model came from, what it
becomes for 5 spot coins on 1-minute data, and how strong the published evidence is.
**Nothing here is adopted until it passes the feature lab** (`meridian research`, see
`docs/review-log.md` entries 46-51). Results are filled in as the lab finishes.

## How ideas are judged

- One harness, 2020-08-11 to 2024-12-31 only, 7 walk-forward folds from 2022. The
  2025+ hold-out is never read.
- A family is added to the 46 base features and compared with the base alone:
  - daily rank IC gain, Newey-West t >= 3 (the Harvey, Liu & Zhu hurdle for many tests);
  - at least 4 of 7 folds better;
  - no horizon worse by more than 0.002 IC;
  - **and** beating the t of every one of 3 pure-noise placebo families (lab v2).
- Why the placebo rule exists: in lab v1, noise alone reached t = 4.0. Refitting a model
  is random, and that randomness is shared by every day the model predicts. Lab v2 averages
  3 seeds, turns off column sampling, and uses the placebos as an empirical null.

## A. New information

| Idea | Crypto version (family) | Evidence |
|---|---|---|
| Trade-flow imbalance (Cont, Kukanov & Stoikov 2014; Silantyev 2019 on BitMEX) | `trades`: taker buy-sell imbalance, 15m/1h | Peer-reviewed for crypto, short horizons |
| VPIN, order-flow toxicity (Easley, López de Prado & O'Hara 2012) | `trades.vpin_24h`, 5-minute time buckets | Contested even in equities (Andersen & Bondarenko) |
| Kyle's lambda, price impact | `trades.kyle_lambda_24h`, in volatility units | Standard microstructure |
| Large-trade ("whale") flow | `trades.whale_imb_*`, thresholds from the previous month | Industry practice; little peer review |
| Reflexivity, Hawkes branching ratio (Filimonov & Sornette 2012; Mark, Sila & Weber 2022 on Bitcoin) | `trades.branching_*`, Fano factor of 1-minute counts | Real, but estimates are biased by regime shifts (Filimonov & Sornette 2013) |
| BTC flow leads alts | `trades.btc_*`, BTC's flow for every coin | Our hypothesis |
| Perp basis, funding, open interest, long/short | `derivatives` (historical only; live API geo-blocked) | Mostly industry anecdote |

## B. Better transforms of 1-minute candles

| Idea | Family | Evidence |
|---|---|---|
| Time-series momentum (Moskowitz, Ooi & Pedersen 2012; Liu & Tsyvinski 2021 on crypto) | `memory`: 14-90 day returns, vol-scaled | Strong at weekly horizons in crypto |
| 52-week-high anchoring (George & Hwang 2004) | `memory.dist_high/low_30d/90d` in volatility units | Equities; untested in crypto |
| Range volatility (Parkinson; Garman-Klass; Rogers-Satchell) | `ranges` | Textbook; more efficient than close-to-close |
| Jumps, bipower variation (Barndorff-Nielsen & Shephard 2004); HAR (Corsi 2009) | `ranges.jump_share_*`, `signed_jump_4h` | Strong for volatility forecasting, including Bitcoin |
| Variance ratio (Lo & MacKinlay 1988), Hurst exponent, permutation entropy (Bandt & Pompe 2002), Kaufman efficiency | `efficiency` | Regime gauges: tell a model *when* reversal works |
| Path signatures (Lyons; Chevyrev & Kormilitzin 2016), Lévy area | `signature`: lead-lag area of price vs flow and of BTC vs coin | Strong in ML on paths; new for this use |
| Explicit lead-lag | `leadlag`: BTC and market returns of the last 1-15 minutes, lagged correlations | Documented BTC leadership at minute scale |
| Calendar and event clocks (crypto periodicity, arXiv 2109.12142) | `clocks`: funding cycle, US session (DST-aware), CME weekend gap, option expiries | Patterns documented; whether they can be traded is unclear |
| Spreads from candles (Corwin & Schultz 2012; Abdi & Ranaldo 2017), round-number clustering | `liquidity` | Validated estimators in equities |

## C. Bayesian and regime models

| Idea | Where | Evidence |
|---|---|---|
| Bayesian online changepoint detection (Adams & MacKay 2007) | `bocpd`: run length and recent-change probability, per coin and market | Causal by construction |
| Hidden Markov model, filtered probabilities only | `hmm`: 3 volatility states | Common; smoothed probabilities would look ahead |
| Statistical jump model (Nystrup, Kolm & Lindström; Cortese et al. 2023 on crypto) | `jumpmodel` | Persistent regimes beat the HMM in those papers |
| Wasserstein k-means regimes (Horvath, Issa & Muguruza 2021) | `wasserstein`: distance to each regime's return distribution | Model-free; new |
| Kalman time-varying beta | `kalman`: beta to the market and its surprise | Standard |
| Dynamic model averaging (Raftery, Kárný & Ettler 2010) | `models/combine.py` | **Rejected:** weights stayed near 1/3 each and daily IC fell at every horizon (entry 48) |
| Adaptive conformal inference (Gibbs & Candès 2021) | `models/conformal.py` | **Works:** 68% band coverage restored, every month within 1 point at 5m-4h (entry 49) |

## D. Topology

| Idea | Where | Evidence |
|---|---|---|
| Persistent homology of the multi-asset return cloud (Gidea & Katz 2018; Gidea et al. 2019 on crypto) | `topology`: H1 landscape norm over 1h/24h, its variance and autocorrelation | In-sample crash case studies only |
| The controls it must beat: absorption ratio (Kritzman et al. 2011) and critical slowing down (rolling variance, lag-1 autocorrelation) | `fragility` | Absorption ratio is out-of-sample in equities |

## E. Pruning and compression (`meridian research compress`)

- **Clustered permutation importance** (López de Prado): groups of |Spearman| > 0.5 are
  shuffled together, so near-duplicates cannot hide each other's value.
- **Unsupervised maps:** PCA (control), Nyström kernel PCA, and UMAP (McInnes et al.).
  These compress variance, not signal: with IC near 0.05, the signal may sit in low-variance
  directions.
- **Supervised maps:** PLS, and a shallow multi-horizon bottleneck network after the idea of
  Gu, Kelly & Xiu's conditional autoencoder (2021). Kelly, Pruitt & Su's IPCA is the same
  idea in linear form. Supervised compression beat PCA in those papers.
- Each map runs as "replace" and as "augment" (raw + embedding), and is fitted inside each
  training window.

## Sources

- Gidea & Katz, TDA of financial time series: https://arxiv.org/abs/1703.04385; crypto critical transitions: https://arxiv.org/abs/1809.00695
- Liu & Tsyvinski, Risks and Returns of Cryptocurrency: https://nber.org/papers/w24877; Liu, Tsyvinski & Wu, Common Risk Factors: https://www.nber.org/papers/w25882
- Adams & MacKay, BOCPD: https://arxiv.org/abs/0710.3742
- Path signatures: https://arxiv.org/abs/1603.03788
- Cont, Kukanov & Stoikov, order flow imbalance: https://arxiv.org/abs/1011.6402; Silantyev: https://link.springer.com/doi/10.1007/s42521-019-00007-w
- Filimonov & Sornette, reflexivity: https://arxiv.org/abs/1201.3572; estimation bias: https://arxiv.org/abs/1308.6756; Bitcoin: https://infoscience.epfl.ch/record/278329/files/Mark-Sila-Weber-EJoF-2022.pdf
- Horvath, Issa & Muguruza, Wasserstein regimes: https://arxiv.org/abs/2110.11848
- Harvey, Liu & Zhu, t > 3: https://nber.org/papers/w20592
- Raftery, Kárný & Ettler, dynamic model averaging: https://sites.stat.washington.edu/raftery/Research/PDF/Karny2010.pdf
- Gibbs & Candès, adaptive conformal inference: https://arxiv.org/abs/2106.00170
- Kelly, Pruitt & Su, IPCA: https://www.nber.org/papers/w24540.pdf; Gu, Kelly & Xiu, autoencoder: https://papers.ssrn.com/abstract=3335536
- HAR and jumps for Bitcoin: https://arxiv.org/abs/1912.05228
- Crypto intraday periodicity: https://arxiv.org/abs/2109.12142
- Binance public data: https://github.com/binance/binance-public-data/
