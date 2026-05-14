import numpy as np
import torch
from sklearn.mixture import GaussianMixture

class EMScorer:
    """
    Phase 3: Anomaly Scoring via EM Algorithm (Gaussian Mixture Model)
    Fits a GMM on normal (training) embeddings and calculates log-likelihood for new data.
    Low log-likelihood indicates an anomaly.
    """
    def __init__(self, n_components=3, covariance_type='diag', random_state=42):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.random_state = random_state
        self.gmm = GaussianMixture(
            n_components=n_components, 
            covariance_type=covariance_type, 
            random_state=random_state
        )
        self.is_fitted = False

    def _prepare_data(self, embeddings):
        """Converts PyTorch tensors to numpy arrays if necessary."""
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.detach().cpu().numpy()
        
        # Ensure 2D shape: [Num_Samples, Embedding_Dim]
        if len(embeddings.shape) > 2:
            embeddings = embeddings.reshape(-1, embeddings.shape[-1])
            
        return embeddings

    def fit(self, train_embeddings):
        """
        E-Step & M-Step: Fits the GMM to the training embeddings.
        Assumes the training data represents 'normal' behavior.
        
        Args:
            train_embeddings (Tensor or ndarray): Shape [N_train, D]
        """
        print(f"Fitting EM (GMM) with {self.n_components} components...")
        X = self._prepare_data(train_embeddings)
        
        # Optional: Normalize embeddings before fitting to prevent distance-scale bias
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0) + 1e-6
        X_scaled = (X - self.mean_) / self.std_
        
        self.gmm.fit(X_scaled)
        self.is_fitted = True
        print("EM fitting complete.")

    def score(self, embeddings):
        """
        Calculates the anomaly score for new embeddings based on Log-Likelihood.
        
        Args:
            embeddings (Tensor or ndarray): Shape [N, D]
            
        Returns:
            anomaly_scores (ndarray): Negative Log-Likelihood (Higher means more anomalous)
            log_likelihood (ndarray): Raw Log-Likelihood (Lower means more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("EMScorer must be fitted before calling score().")
            
        X = self._prepare_data(embeddings)
        X_scaled = (X - self.mean_) / self.std_
        
        # score_samples returns the log of the probability density function (Log-Likelihood)
        log_likelihood = self.gmm.score_samples(X_scaled)
        
        # Anomaly score is typically negative log-likelihood (NLL)
        # Higher NLL -> Lower probability -> More likely an anomaly
        anomaly_scores = -log_likelihood
        
        return anomaly_scores, log_likelihood
