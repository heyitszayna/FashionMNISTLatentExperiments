"""
Plot Training Loss Curves for VAE Comparison
Reads CSV files and creates publication-ready loss curve plots
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read loss data from CSV files
standard_losses = pd.read_csv('results/std_vae_results/standard_vae_losses.csv')
sparse_losses = pd.read_csv('results/sparse_vae_results/sparse_vae_losses.csv')
ica_losses = pd.read_csv('results/ica_vae_results/ica_vae_losses.csv')

# Create figure with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Colors for each model
colors = {
    'standard': '#3498db',  # Blue
    'sparse': '#e74c3c',    # Red
    'ica': '#2ecc71'        # Green
}

# Plot 1: Reconstruction Loss Comparison
axes[0].plot(standard_losses['epoch'], standard_losses['recon_loss'], 
             label='Standard VAE', linewidth=2, color=colors['standard'])
axes[0].plot(sparse_losses['epoch'], sparse_losses['recon_loss'], 
             label='Sparse VAE', linewidth=2, color=colors['sparse'])
axes[0].plot(ica_losses['epoch'], ica_losses['recon_loss'], 
             label='ICA-VAE', linewidth=2, color=colors['ica'])

axes[0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Reconstruction Loss', fontsize=12, fontweight='bold')
axes[0].set_title('Reconstruction Loss Over Time', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Plot 2: KL Divergence Comparison
axes[1].plot(standard_losses['epoch'], standard_losses['kl_loss'], 
             label='Standard VAE', linewidth=2, color=colors['standard'])
axes[1].plot(sparse_losses['epoch'], sparse_losses['kl_loss'], 
             label='Sparse VAE', linewidth=2, color=colors['sparse'])
axes[1].plot(ica_losses['epoch'], ica_losses['kl_loss'], 
             label='ICA-VAE', linewidth=2, color=colors['ica'])

axes[1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
axes[1].set_ylabel('KL Divergence', fontsize=12, fontweight='bold')
axes[1].set_title('KL Divergence Over Time', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

# Plot 3: Total Loss (Recon + KL + Sparsity for Sparse VAE)
standard_total = standard_losses['recon_loss'] + standard_losses['kl_loss']
sparse_total = sparse_losses['recon_loss'] + sparse_losses['kl_loss'] + \
               0.05 * sparse_losses['sparsity_loss']  # Include weighted sparsity
ica_total = ica_losses['recon_loss'] + ica_losses['kl_loss']

axes[2].plot(standard_losses['epoch'], standard_total, 
             label='Standard VAE', linewidth=2, color=colors['standard'])
axes[2].plot(sparse_losses['epoch'], sparse_total, 
             label='Sparse VAE', linewidth=2, color=colors['sparse'])
axes[2].plot(ica_losses['epoch'], ica_total, 
             label='ICA-VAE', linewidth=2, color=colors['ica'])

axes[2].set_xlabel('Epoch', fontsize=12, fontweight='bold')
axes[2].set_ylabel('Total Loss', fontsize=12, fontweight='bold')
axes[2].set_title('Total Loss Over Time', fontsize=14, fontweight='bold')
axes[2].legend(fontsize=10)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_curves_comparison.png', dpi=200, bbox_inches='tight')
print("Saved: loss_curves_comparison.png")
plt.close()

# Create separate detailed plot for Sparse VAE (showing all loss components)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Sparse VAE - Reconstruction Loss
axes[0, 0].plot(sparse_losses['epoch'], sparse_losses['recon_loss'], 
                linewidth=2, color=colors['sparse'])
axes[0, 0].set_xlabel('Epoch', fontsize=11)
axes[0, 0].set_ylabel('Reconstruction Loss', fontsize=11)
axes[0, 0].set_title('Sparse VAE: Reconstruction Loss', fontsize=12, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3)

# Sparse VAE - KL Loss
axes[0, 1].plot(sparse_losses['epoch'], sparse_losses['kl_loss'], 
                linewidth=2, color=colors['sparse'])
axes[0, 1].set_xlabel('Epoch', fontsize=11)
axes[0, 1].set_ylabel('KL Divergence', fontsize=11)
axes[0, 1].set_title('Sparse VAE: KL Divergence', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# Sparse VAE - Sparsity Loss
axes[1, 0].plot(sparse_losses['epoch'], sparse_losses['sparsity_loss'], 
                linewidth=2, color=colors['sparse'])
axes[1, 0].set_xlabel('Epoch', fontsize=11)
axes[1, 0].set_ylabel('Sparsity Loss (L1)', fontsize=11)
axes[1, 0].set_title('Sparse VAE: Sparsity Loss', fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

# Sparse VAE - All components stacked
axes[1, 1].plot(sparse_losses['epoch'], sparse_losses['recon_loss'], 
                label='Reconstruction', linewidth=2, alpha=0.7)
axes[1, 1].plot(sparse_losses['epoch'], sparse_losses['kl_loss'], 
                label='KL Divergence', linewidth=2, alpha=0.7)
axes[1, 1].plot(sparse_losses['epoch'], sparse_losses['sparsity_loss'], 
                label='Sparsity (L1)', linewidth=2, alpha=0.7)
axes[1, 1].set_xlabel('Epoch', fontsize=11)
axes[1, 1].set_ylabel('Loss Value', fontsize=11)
axes[1, 1].set_title('Sparse VAE: All Loss Components', fontsize=12, fontweight='bold')
axes[1, 1].legend(fontsize=9)
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('sparse_vae_detailed_losses.png', dpi=200, bbox_inches='tight')
print("Saved: sparse_vae_detailed_losses.png")
plt.close()

# Print summary statistics
print("\n" + "="*60)
print("Loss Summary Statistics")
print("="*60)

print("\nStandard VAE:")
print(f"  Final Recon Loss: {standard_losses['recon_loss'].iloc[-1]:.4f}")
print(f"  Final KL Loss: {standard_losses['kl_loss'].iloc[-1]:.4f}")
print(f"  Final Total Loss: {standard_total.iloc[-1]:.4f}")

print("\nSparse VAE:")
print(f"  Final Recon Loss: {sparse_losses['recon_loss'].iloc[-1]:.4f}")
print(f"  Final KL Loss: {sparse_losses['kl_loss'].iloc[-1]:.4f}")
print(f"  Final Sparsity Loss: {sparse_losses['sparsity_loss'].iloc[-1]:.4f}")
print(f"  Final Total Loss: {sparse_total.iloc[-1]:.4f}")

print("\nICA-VAE:")
print(f"  Final Recon Loss: {ica_losses['recon_loss'].iloc[-1]:.4f}")
print(f"  Final KL Loss: {ica_losses['kl_loss'].iloc[-1]:.4f}")
print(f"  Final Total Loss: {ica_total.iloc[-1]:.4f}")

print("\n" + "="*60)
print("Convergence Analysis")
print("="*60)

# Calculate average loss in last 5 epochs (stability indicator)
print("\nAverage Loss (Last 5 Epochs):")
print(f"  Standard VAE Total: {standard_total.iloc[-5:].mean():.4f}")
print(f"  Sparse VAE Total: {sparse_total.iloc[-5:].mean():.4f}")
print(f"  ICA-VAE Total: {ica_total.iloc[-5:].mean():.4f}")

# Calculate loss reduction from epoch 0 to 49
print("\nLoss Reduction (Epoch 0 → 49):")
print(f"  Standard VAE: {standard_total.iloc[0]:.2f} → {standard_total.iloc[-1]:.2f} "
      f"({(1 - standard_total.iloc[-1]/standard_total.iloc[0])*100:.1f}% reduction)")
print(f"  Sparse VAE: {sparse_total.iloc[0]:.2f} → {sparse_total.iloc[-1]:.2f} "
      f"({(1 - sparse_total.iloc[-1]/sparse_total.iloc[0])*100:.1f}% reduction)")
print(f"  ICA-VAE: {ica_total.iloc[0]:.2f} → {ica_total.iloc[-1]:.2f} "
      f"({(1 - ica_total.iloc[-1]/ica_total.iloc[0])*100:.1f}% reduction)")

