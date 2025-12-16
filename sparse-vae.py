"""
Simple Sparse VAE for Fashion-MNIST
Adds L1 sparsity regularization to encourage interpretable latent codes
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
from sklearn.linear_model import LogisticRegression
import json

# Configuration
TRAIN_BUF = 60000
BATCH_SIZE = 512
TEST_BUF = 10000
DIMS = (28, 28, 1)
N_TRAIN_BATCHES = int(TRAIN_BUF/BATCH_SIZE)
N_TEST_BATCHES = int(TEST_BUF/BATCH_SIZE)
N_Z = 10
N_EPOCHS = 50
SPARSITY_WEIGHT = 0.05  # Weight for L1 sparsity penalty

# Load dataset
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()

train_images = train_images.reshape(train_images.shape[0], 28, 28, 1).astype("float32") / 255.0
test_images = test_images.reshape(test_images.shape[0], 28, 28, 1).astype("float32") / 255.0

train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(TRAIN_BUF).batch(BATCH_SIZE)
test_dataset = tf.data.Dataset.from_tensor_slices(test_images).shuffle(TEST_BUF).batch(BATCH_SIZE)


class SparseVAE(tf.keras.Model):
    """Sparse VAE with L1 regularization"""
    
    def __init__(self, **kwargs):
        super(SparseVAE, self).__init__()
        self.__dict__.update(kwargs)
        self.enc = tf.keras.Sequential(self.enc)
        self.dec = tf.keras.Sequential(self.dec)

    def encode(self, x):
        mu, sigma = tf.split(self.enc(x), num_or_size_splits=2, axis=1)
        return mu, sigma

    def reparameterize(self, mean, logvar):
        eps = tf.random.normal(shape=mean.shape)
        return eps * tf.exp(logvar * 0.5) + mean

    def decode(self, z):
        return self.dec(z)

    def compute_loss(self, x):
        mu, sigma = self.encode(x)
        z = self.reparameterize(mu, sigma)
        x_recon = self.decode(z)
        
        # Reconstruction loss
        recon_loss = tf.reduce_mean(tf.reduce_sum(tf.math.square(x - x_recon), axis=[1,2,3]))
        
        # KL divergence (modified for Laplace-like prior)
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + sigma - tf.square(mu) - tf.exp(sigma), axis=1))
        kl_loss += 0.1 * tf.reduce_mean(tf.reduce_sum(tf.abs(mu) + tf.exp(0.5 * sigma), axis=1))
        
        # L1 sparsity on latent codes
        sparsity_loss = tf.reduce_mean(tf.reduce_sum(tf.abs(z), axis=1))
        
        return recon_loss, kl_loss, sparsity_loss

    @tf.function
    def train(self, train_x):
        with tf.GradientTape() as tape:
            recon_loss, kl_loss, sparsity_loss = self.compute_loss(train_x)
            total_loss = recon_loss + kl_loss + self.sparsity_weight * sparsity_loss
        gradients = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        return recon_loss, kl_loss, sparsity_loss


# Define encoder
encoder = [
    tf.keras.layers.InputLayer(input_shape=DIMS),
    tf.keras.layers.Conv2D(filters=32, kernel_size=3, strides=(2, 2), activation="relu"),
    tf.keras.layers.Conv2D(filters=64, kernel_size=3, strides=(2, 2), activation="relu"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(units=N_Z*2),
]

# Define decoder
decoder = [
    tf.keras.layers.Dense(units=7 * 7 * 64, activation="relu"),
    tf.keras.layers.Reshape(target_shape=(7, 7, 64)),
    tf.keras.layers.Conv2DTranspose(filters=64, kernel_size=3, strides=(2, 2), padding="SAME", activation="relu"),
    tf.keras.layers.Conv2DTranspose(filters=32, kernel_size=3, strides=(2, 2), padding="SAME", activation="relu"),
    tf.keras.layers.Conv2DTranspose(filters=1, kernel_size=3, strides=(1, 1), padding="SAME", activation="sigmoid"),
]

# Create model
optimizer = tf.keras.optimizers.Adam(1e-3)
model = SparseVAE(enc=encoder, dec=decoder, optimizer=optimizer, sparsity_weight=SPARSITY_WEIGHT)


def plot_reconstruction(model, example_data, epoch, nex=8):
    """Plot original, reconstructed, and sampled images"""
    mu, sigma = model.encode(example_data)
    z = model.reparameterize(mu, sigma)
    example_data_reconstructed = model.decode(z)
    samples = model.decode(tf.random.normal(shape=(BATCH_SIZE, N_Z)))
    
    fig, axs = plt.subplots(ncols=nex, nrows=3, figsize=(nex*2, 6))
    for axi, (dat, lab) in enumerate(zip([example_data, example_data_reconstructed, samples],
                                          ["Original", "Reconstructed", "Sampled"])):
        for ex in range(nex):
            axs[axi, ex].matshow(dat.numpy()[ex].squeeze(), cmap=plt.cm.Greys, vmin=0, vmax=1)
            axs[axi, ex].axis('off')
        axs[axi, 0].set_ylabel(lab, fontsize=12)
    
    plt.suptitle(f'Sparse VAE - Epoch {epoch}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'sparse_vae_epoch_{epoch}.png', dpi=150, bbox_inches='tight')
    plt.close()


def latent_traversal(model, n_steps=10):
    """Generate latent traversals for each dimension"""
    for dim in range(N_Z):
        fig, axes = plt.subplots(1, n_steps, figsize=(20, 2))
        z = np.zeros((n_steps, N_Z))
        z[:, dim] = np.linspace(-3, 3, n_steps)
        images = model.decode(tf.constant(z, dtype=tf.float32))
        
        for i in range(n_steps):
            axes[i].imshow(images[i].numpy().squeeze(), cmap='gray', vmin=0, vmax=1)
            axes[i].axis('off')
        
        plt.suptitle(f'Sparse VAE - Dimension {dim}', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'sparse_vae_traversal_dim_{dim}.png', dpi=150, bbox_inches='tight')
        plt.close()


def analyze_sparsity(model, test_data, n_samples=5000):
    """Analyze sparsity of latent codes"""
    indices = np.random.choice(len(test_data), n_samples, replace=False)
    mu, _ = model.encode(test_data[indices])
    latents = mu.numpy()
    
    # L0 norm: count of active dimensions (|z| > 0.1)
    l0_norms = np.sum(np.abs(latents) > 0.1, axis=1)
    mean_l0 = np.mean(l0_norms)
    
    # Hoyer sparsity measure
    l1_norms = np.sum(np.abs(latents), axis=1)
    l2_norms = np.sqrt(np.sum(latents ** 2, axis=1))
    n = latents.shape[1]
    hoyer = (np.sqrt(n) - (l1_norms / (l2_norms + 1e-10))) / (np.sqrt(n) - 1)
    mean_hoyer = np.mean(hoyer)
    
    # Plot sparsity distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].hist(l0_norms, bins=20, edgecolor='black', alpha=0.7)
    axes[0].axvline(mean_l0, color='red', linestyle='--', label=f'Mean: {mean_l0:.2f}')
    axes[0].set_xlabel('Number of Active Dimensions')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Sparsity Distribution')
    axes[0].legend()
    
    sparsity_per_dim = np.mean(np.abs(latents) < 0.1, axis=0)
    axes[1].bar(range(N_Z), sparsity_per_dim, alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Latent Dimension')
    axes[1].set_ylabel('Fraction Inactive')
    axes[1].set_title('Per-Dimension Sparsity')
    
    plt.tight_layout()
    plt.savefig('sparse_vae_sparsity_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    return mean_l0, mean_hoyer


def compute_sap_score(model, test_data, test_labels, n_samples=5000):
    """Compute SAP score for disentanglement"""
    indices = np.random.choice(len(test_data), n_samples, replace=False)
    mu, _ = model.encode(test_data[indices])
    latents = mu.numpy()
    labels = test_labels[indices]
    
    scores = []
    for dim in range(N_Z):
        clf = LogisticRegression(max_iter=200, random_state=42)
        clf.fit(latents[:, dim:dim+1], labels)
        scores.append(clf.score(latents[:, dim:dim+1], labels))
    
    scores = np.array(scores)
    sorted_scores = np.sort(scores)[::-1]
    sap = sorted_scores[0] - sorted_scores[1]
    return sap, scores


def compute_mig_score(model, test_data, test_labels, n_samples=5000):
    """Compute MIG score for disentanglement"""
    indices = np.random.choice(len(test_data), n_samples, replace=False)
    mu, _ = model.encode(test_data[indices])
    latents = mu.numpy()
    labels = test_labels[indices]
    
    # Discretize latents
    n_bins = 20
    latents_discrete = np.zeros_like(latents, dtype=int)
    for dim in range(N_Z):
        bins = np.linspace(latents[:, dim].min(), latents[:, dim].max(), n_bins)
        latents_discrete[:, dim] = np.digitize(latents[:, dim], bins)
    
    # Compute mutual information
    mi_matrix = np.zeros((N_Z, 10))
    for lat_dim in range(N_Z):
        for class_idx in range(10):
            contingency = np.histogram2d(latents_discrete[:, lat_dim], labels,
                                        bins=(len(np.unique(latents_discrete[:, lat_dim])), 10))[0]
            mi = 0.0
            n = np.sum(contingency)
            for i in range(contingency.shape[0]):
                for j in range(contingency.shape[1]):
                    if contingency[i, j] > 0:
                        px = np.sum(contingency[i, :]) / n
                        py = np.sum(contingency[:, j]) / n
                        pxy = contingency[i, j] / n
                        mi += pxy * np.log(pxy / (px * py + 1e-10))
            mi_matrix[lat_dim, class_idx] = mi
    
    # Compute MIG
    mig_scores = []
    for class_idx in range(10):
        sorted_mi = np.sort(mi_matrix[:, class_idx])[::-1]
        if len(sorted_mi) > 1:
            mig_scores.append(sorted_mi[0] - sorted_mi[1])
    
    mig = np.mean(mig_scores)
    return mig


# Training loop
losses = pd.DataFrame(columns=['epoch', 'recon_loss', 'kl_loss', 'sparsity_loss'])
example_data = next(iter(test_dataset))

print("Training Sparse VAE...")
print(f"Sparsity weight: {SPARSITY_WEIGHT}")

for epoch in range(N_EPOCHS):
    epoch_recon = []
    epoch_kl = []
    epoch_sparsity = []
    
    for train_x in tqdm(train_dataset, desc=f'Epoch {epoch+1}/{N_EPOCHS}'):
        recon, kl, sparsity = model.train(train_x)
        epoch_recon.append(recon.numpy())
        epoch_kl.append(kl.numpy())
        epoch_sparsity.append(sparsity.numpy())
    
    avg_recon = np.mean(epoch_recon)
    avg_kl = np.mean(epoch_kl)
    avg_sparsity = np.mean(epoch_sparsity)
    losses.loc[len(losses)] = [epoch, avg_recon, avg_kl, avg_sparsity]
    
    print(f"Epoch {epoch+1}: Recon={avg_recon:.4f}, KL={avg_kl:.4f}, Sparsity={avg_sparsity:.4f}")
    
    if (epoch + 1) % 10 == 0 or epoch == 0:
        plot_reconstruction(model, example_data, epoch+1)

# Final evaluation
print("\nEvaluating metrics...")
mean_l0, mean_hoyer = analyze_sparsity(model, test_images)
sap, sap_scores = compute_sap_score(model, test_images, test_labels)
mig = compute_mig_score(model, test_images, test_labels)

print(f"\nSparsity Metrics:")
print(f"  Mean active dimensions: {mean_l0:.2f}/{N_Z}")
print(f"  Hoyer sparsity: {mean_hoyer:.4f}")
print(f"\nDisentanglement Metrics:")
print(f"  SAP Score: {sap:.4f}")
print(f"  MIG Score: {mig:.4f}")

# Generate traversals
print("\nGenerating latent traversals...")
latent_traversal(model)

# Save results
results = {
    'model': 'Sparse VAE',
    'latent_dim': N_Z,
    'sparsity_weight': SPARSITY_WEIGHT,
    'mean_active_dims': float(mean_l0),
    'mean_hoyer_sparsity': float(mean_hoyer),
    'sap_score': float(sap),
    'mig_score': float(mig),
    'final_recon_loss': float(losses['recon_loss'].iloc[-1]),
    'final_kl_loss': float(losses['kl_loss'].iloc[-1]),
    'final_sparsity_loss': float(losses['sparsity_loss'].iloc[-1])
}

with open('sparse_vae_results.json', 'w') as f:
    json.dump(results, f, indent=4)

losses.to_csv('sparse_vae_losses.csv', index=False)
# model.save_weights('sparse_vae.weights.h5')

print("\nTraining complete!")
print(f"Results saved to sparse_vae_results.json")
