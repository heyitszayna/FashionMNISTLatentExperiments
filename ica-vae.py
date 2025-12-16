"""
Simple ICA-VAE for Fashion-MNIST
Trains a standard VAE, then applies ICA to improve interpretability
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
from sklearn.decomposition import FastICA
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

# Load dataset
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()

train_images = train_images.reshape(train_images.shape[0], 28, 28, 1).astype("float32") / 255.0
test_images = test_images.reshape(test_images.shape[0], 28, 28, 1).astype("float32") / 255.0

train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(TRAIN_BUF).batch(BATCH_SIZE)
test_dataset = tf.data.Dataset.from_tensor_slices(test_images).shuffle(TEST_BUF).batch(BATCH_SIZE)


class ICAVAE(tf.keras.Model):
    """VAE with ICA post-processing"""
    
    def __init__(self, **kwargs):
        super(ICAVAE, self).__init__()
        self.__dict__.update(kwargs)
        self.enc = tf.keras.Sequential(self.enc)
        self.dec = tf.keras.Sequential(self.dec)
        self.ica = None
        self.ica_mean = None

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
        
        # KL divergence
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + sigma - tf.square(mu) - tf.exp(sigma), axis=1))
        
        return recon_loss, kl_loss

    @tf.function
    def train(self, train_x):
        with tf.GradientTape() as tape:
            recon_loss, kl_loss = self.compute_loss(train_x)
            total_loss = recon_loss + kl_loss
        gradients = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        return recon_loss, kl_loss

    def fit_ica(self, data, n_samples=10000):
        """Fit ICA transformation on latent codes"""
        print("\nFitting ICA transformation...")
        indices = np.random.choice(len(data), min(n_samples, len(data)), replace=False)
        mu, _ = self.encode(data[indices])
        latents = mu.numpy()
        
        # Center and fit ICA
        self.ica_mean = np.mean(latents, axis=0)
        latents_centered = latents - self.ica_mean
        self.ica = FastICA(n_components=N_Z, random_state=42, max_iter=500)
        self.ica.fit(latents_centered)
        print("ICA fitting complete!")

    def transform_ica(self, z):
        """Transform latent codes to ICA space"""
        if isinstance(z, tf.Tensor):
            z = z.numpy()
        z_centered = z - self.ica_mean
        return self.ica.transform(z_centered)

    def inverse_transform_ica(self, z_ica):
        """Transform from ICA space back to original latent space"""
        z_original = self.ica.inverse_transform(z_ica) + self.ica_mean
        return tf.constant(z_original, dtype=tf.float32)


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
model = ICAVAE(enc=encoder, dec=decoder, optimizer=optimizer)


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
    
    plt.suptitle(f'ICA-VAE - Epoch {epoch}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'ica_vae_epoch_{epoch}.png', dpi=150, bbox_inches='tight')
    plt.close()


def latent_traversal(model, use_ica=False, n_steps=10):
    """Generate latent traversals for each dimension"""
    prefix = "ica" if use_ica else "original"
    
    for dim in range(N_Z):
        fig, axes = plt.subplots(1, n_steps, figsize=(20, 2))
        z = np.zeros((n_steps, N_Z))
        z[:, dim] = np.linspace(-3, 3, n_steps)
        
        if use_ica and model.ica is not None:
            z_original = model.inverse_transform_ica(z)
            images = model.decode(z_original)
        else:
            images = model.decode(tf.constant(z, dtype=tf.float32))
        
        for i in range(n_steps):
            axes[i].imshow(images[i].numpy().squeeze(), cmap='gray', vmin=0, vmax=1)
            axes[i].axis('off')
        
        space_name = "ICA Space" if use_ica else "Original Space"
        plt.suptitle(f'ICA-VAE ({space_name}) - Dimension {dim}', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'ica_vae_traversal_{prefix}_dim_{dim}.png', dpi=150, bbox_inches='tight')
        plt.close()


def plot_ica_comparison(model):
    """Compare original vs ICA transformed space"""
    if model.ica is None:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Mixing matrix
    im1 = axes[0].imshow(model.ica.mixing_, cmap='RdBu', aspect='auto')
    axes[0].set_xlabel('Original Latent Dimensions')
    axes[0].set_ylabel('ICA Components')
    axes[0].set_title('ICA Mixing Matrix')
    plt.colorbar(im1, ax=axes[0])
    
    # Unmixing matrix
    im2 = axes[1].imshow(model.ica.components_, cmap='RdBu', aspect='auto')
    axes[1].set_xlabel('Original Latent Dimensions')
    axes[1].set_ylabel('ICA Components')
    axes[1].set_title('ICA Unmixing Matrix')
    plt.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig('ica_vae_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()


def compute_sap_score(model, test_data, test_labels, use_ica=False, n_samples=5000):
    """Compute SAP score for disentanglement"""
    indices = np.random.choice(len(test_data), n_samples, replace=False)
    mu, _ = model.encode(test_data[indices])
    
    if use_ica and model.ica is not None:
        latents = model.transform_ica(mu)
    else:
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


def compute_mig_score(model, test_data, test_labels, use_ica=False, n_samples=5000):
    """Compute MIG score for disentanglement"""
    indices = np.random.choice(len(test_data), n_samples, replace=False)
    mu, _ = model.encode(test_data[indices])
    
    if use_ica and model.ica is not None:
        latents = model.transform_ica(mu)
    else:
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
print("Phase 1: Training VAE...")
losses = pd.DataFrame(columns=['epoch', 'recon_loss', 'kl_loss'])
example_data = next(iter(test_dataset))

for epoch in range(N_EPOCHS):
    epoch_recon = []
    epoch_kl = []
    
    for train_x in tqdm(train_dataset, desc=f'Epoch {epoch+1}/{N_EPOCHS}'):
        recon, kl = model.train(train_x)
        epoch_recon.append(recon.numpy())
        epoch_kl.append(kl.numpy())
    
    avg_recon = np.mean(epoch_recon)
    avg_kl = np.mean(epoch_kl)
    losses.loc[len(losses)] = [epoch, avg_recon, avg_kl]
    
    print(f"Epoch {epoch+1}: Recon={avg_recon:.4f}, KL={avg_kl:.4f}")
    
    if (epoch + 1) % 10 == 0 or epoch == 0:
        plot_reconstruction(model, example_data, epoch+1)

# Phase 2: Fit ICA
print("\nPhase 2: Fitting ICA transformation...")
model.fit_ica(train_images, n_samples=10000)

# Evaluate both spaces
print("\nPhase 3: Evaluating both spaces...")

print("\n--- Original Latent Space ---")
sap_orig, _ = compute_sap_score(model, test_images, test_labels, use_ica=False)
mig_orig = compute_mig_score(model, test_images, test_labels, use_ica=False)
print(f"SAP Score: {sap_orig:.4f}")
print(f"MIG Score: {mig_orig:.4f}")

print("\n--- ICA-Transformed Space ---")
sap_ica, _ = compute_sap_score(model, test_images, test_labels, use_ica=True)
mig_ica = compute_mig_score(model, test_images, test_labels, use_ica=True)
print(f"SAP Score: {sap_ica:.4f} (Δ = {sap_ica - sap_orig:+.4f})")
print(f"MIG Score: {mig_ica:.4f} (Δ = {mig_ica - mig_orig:+.4f})")

# Generate visualizations
print("\nGenerating visualizations...")
plot_ica_comparison(model)
latent_traversal(model, use_ica=False)
latent_traversal(model, use_ica=True)

# Save results
results = {
    'model': 'ICA-VAE',
    'latent_dim': N_Z,
    'original_space': {
        'sap_score': float(sap_orig),
        'mig_score': float(mig_orig)
    },
    'ica_space': {
        'sap_score': float(sap_ica),
        'mig_score': float(mig_ica)
    },
    'improvements': {
        'sap_improvement': float(sap_ica - sap_orig),
        'mig_improvement': float(mig_ica - mig_orig)
    },
    'final_recon_loss': float(losses['recon_loss'].iloc[-1]),
    'final_kl_loss': float(losses['kl_loss'].iloc[-1])
}

with open('ica_vae_results.json', 'w') as f:
    json.dump(results, f, indent=4)

losses.to_csv('ica_vae_losses.csv', index=False)
# model.save_weights('ica_vae.weights.h5')

print("\nTraining complete!")
print(f"Results saved to ica_vae_results.json")
