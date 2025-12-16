# 📓 CODS 622 – Data Science with Machine Learning

## Term Project: Discovering Interpretable Latent Attributes in Fashion-MNIST

This repository contains the materials submitted for the **CODS 622 (Data Science with Machine Learning)** term project. The project investigates whether sparse regularization and Independent Component Analysis (ICA) can automatically discover interpretable latent attribute directions in Fashion-MNIST using Variational Autoencoders (VAEs). Three approaches are compared: Standard VAE, Sparse VAE with L1 regularization, and ICA-VAE with post-hoc transformation.

## 📂 Contents

### Python Scripts
- **`standard-vae.py`** — Standard VAE implementation with Gaussian prior, baseline model for comparison.
- **`sparse-vae.py`** — Sparse VAE with Laplace prior and L1 regularization for sparsity-inducing latent representations.
- **`ica-vae.py`** — ICA-VAE that applies FastICA post-processing to improve disentanglement through linear unmixing.
- **`plot-loss-curves.py`** — Script for generating training loss comparison plots across all three models.

### Results Directory
- **`results/`** — Contains all generated figures, metrics, and analysis outputs:
  - **`std_vae_results/`** — Standard VAE outputs (reconstructions, traversals, JSON metrics)
  - **`sparse_vae_results/`** — Sparse VAE outputs including sparsity analysis visualizations
  - **`ica_vae_results/`** — ICA-VAE outputs including mixing/unmixing matrices and transformed space traversals
  - **`loss_curves_comparison.png`** — Training dynamics comparison across all models
  - **`convergence_analysis.png`** — Loss reduction and stability metrics

## 📝 Notes

This repository is private and is intended solely as documentation and backup for the course submission for **CODS 622 – Data Science with Machine Learning**. All experiments were conducted on Fashion-MNIST dataset with 50 training epochs per model. Code is reproducible with fixed random seed (42).
