# RIS-Assisted Localization using Sparrow Search Algorithm and Deep Neural Networks

Course project for **Wireless Mobile Communication** (VIT), by Arnesh Das, under the guidance of Dr. Vijaya Durga Chintala.

A MATLAB simulation of user-equipment (UE) localization in a non-ideal (NLOS-like) 2-D environment using a Reconfigurable Intelligent Surface (RIS). The UE position is estimated with the Sparrow Search Algorithm (SSA), and a Deep Neural Network (DNN) is trained to correct the systematic part of the SSA error.

![Simulation geometry](images/geometry.png)

## Model

- **Geometry:** BS at (0, 0). RIS is a 64-element uniform linear array (spacing lambda/2, carrier 3 GHz, lambda = 0.1 m) on the line y = 10, centred at x = 10. The UE lies in front of the RIS in the area 0 to 20 m by 0 to 6 m.
- **Signal:** each RIS element observes the spherical-wave phase of the RIS-UE path. The BS-RIS link is static and assumed known, so its phase is compensated.
- **Non-ideal effects:**
  1. *Multipath:* 3 random scatterers per trial add paths UE -> scatterer -> RIS (total amplitude 0.3 of the direct path).
  2. *Model mismatch:* the true RIS is rotated by 2 degrees and shifted by (0.25, -0.15) m relative to the nominal geometry assumed by the estimators (installation error). This creates a systematic, position-dependent bias.
- **Noise:** complex Gaussian, SNR defined per element.

## Method

1. **Matched-filter metric:** `f(p) = |a(p)^H y| / N`, with `a(p)` the nominal steering vector for candidate position `p`.
2. **Grid search (baseline):** evaluates the metric on a 0.1 m grid over the whole area.
3. **SSA:** full Sparrow Search Algorithm (producers, scroungers, scouts, greedy selection), 80 sparrows and 100 iterations, maximizing the same metric. It needs fewer metric evaluations than the grid.
4. **DNN correction:** a `fitnet([80 60 40])` network (trainscg) takes the SSA estimate and predicts the correction (true - SSA). It is trained on 6000 (SSA estimate, true position) pairs with random UE positions and random SNR in 0 to 30 dB. The DNN can compensate the systematic mismatch bias; it cannot remove the random error caused by noise and multipath.

## Experiments

`src/main_simulation.m` runs, in order:

| # | Experiment | Output figure (saved to `src/results/`) |
|---|---|---|
| 1 | Single UE at (12, 1): grid search vs SSA | `localization_grid_vs_ssa.png` |
| 2 | DNN training and held-out test RMSE | MATLAB training windows, printed in the console |
| 3 | RMSE vs SNR: grid, SSA, SSA + DNN | `rmse_vs_snr.png` |
| 4 | CDF of localization error at 10 dB | `error_cdf.png` |
| 5 | RMSE vs number of RIS elements (grid, SSA) | `rmse_vs_ris_elements.png` |
| 6 | RMSE vs number of snapshots (grid, SSA) | `rmse_vs_snapshots.png` |

## Running

Requires MATLAB with the **Deep Learning (Neural Network) Toolbox**. Open `src/` in MATLAB and run:

```matlab
main_simulation
```

The random seed is fixed (`rng(2026)`), and runtime is a few minutes, mostly the DNN training-data generation. The trained network is saved as `src/trained_dnn.mat`; set `retrain_dnn = false` in the script to reuse it.

## Results

Run `main_simulation` to generate the figures in `src/results/`, and add them here after checking them.

## Repository structure

```
.
├── README.md
├── images/geometry.png
└── src/
    ├── main_simulation.m          runs all experiments
    ├── ris_params.m               geometry, mismatch and multipath parameters
    ├── ris_steering.m             spherical-wave steering matrix
    ├── generate_rx_signal.m       received RIS observations (multipath, noise, mismatch)
    ├── compute_metric.m           matched-filter metric
    ├── grid_search_localize.m     grid-search baseline
    ├── ssa_localize.m             Sparrow Search Algorithm
    ├── run_trial.m                one simulate-and-estimate trial
    ├── train_dnn_correction.m     DNN training
    └── apply_dnn_correction.m     apply the trained DNN to SSA estimates
```


## 📊 Simulation Results

The proposed RIS-assisted localization framework was evaluated using MATLAB simulations. The following figures compare Grid Search, Sparrow Search Algorithm (SSA), and SSA with DNN-based error correction.

### 1. Localization: Grid Search vs SSA

![Grid Search vs SSA](src/results/localization_grid_vs_ssa.png)

### 2. RMSE vs SNR

![RMSE vs SNR](src/results/rmse_vs_snr.png)

### 3. Cumulative Distribution Function of Localization Error

![Localization Error CDF](src/results/error_cdf.png)

### 4. RMSE vs Number of RIS Elements

![RMSE vs RIS Elements](src/results/rmse_vs_ris_elements.png)

### 5. RMSE vs Number of Snapshots

![RMSE vs Number of Snapshots](src/results/rmse_vs_snapshots.png)

### Key Observations

- SSA + DNN achieved a held-out test-set RMSE of 0.344 m, compared with 0.672 m for SSA alone.
- The DNN correction reduced held-out test RMSE by approximately 48.8%.
- SSA required approximately 34.1% fewer metric evaluations than Grid Search in the single-UE demonstration.


### Key Observations

- SSA + DNN achieved a held-out test-set RMSE of 0.344 m, compared with 0.672 m for SSA alone.
- The DNN-based correction reduced held-out test RMSE by approximately 48.8%.
- SSA required approximately 34.1% fewer metric evaluations than Grid Search in the single-UE demonstration.
- Localization performance generally improved with increasing RIS elements, although results varied between algorithms.

## Limitations

Simulation only (2-D, single UE, one RIS, known BS-RIS link). The mismatch and multipath models are simplified, and the DNN is trained and tested on the same simulated distribution.

## References

1. A. K. Alhafid, Y. E. Mohammed Ali, and S. Younis, "Emerging Development of Wireless Localization Technologies Aided with Reconfigurable Intelligent Surfaces: A Comprehensive Survey," NTU Journal of Engineering and Technology, vol. 3, no. 2, 2024.
2. A. Umer, I. Müürsepp, M. M. Alam, and H. Wymeersch, "Reconfigurable Intelligent Surfaces in 6G Radio Localization: A Survey of Recent Developments, Opportunities, and Challenges," arXiv:2312.07288, 2023.
3. K. Li, J. He, M. El-Hajjar, and L.-L. Yang, "Localization in Reconfigurable Intelligent Surface Aided mmWave Systems," arXiv:2402.16129, 2024.
4. M. Bayraktar, J. Palacios, N. González-Prelcic, and C. J. Zhang, "Multidimensional Orthogonal Matching Pursuit-Based RIS-Aided Joint Localization and Channel Estimation," arXiv:2203.13327, 2022.
5. J. Dong, Z. Lian, J. Xu, and Z. Yue, "An Improved Adaptive Sparrow Search Algorithm for TDOA-Based Localization," ISPRS International Journal of Geo-Information, vol. 12, no. 8, 2023.
6. J. Xue and B. Shen, "A novel swarm intelligence optimization approach: sparrow search algorithm," Systems Science & Control Engineering, vol. 8, no. 1, 2020.
