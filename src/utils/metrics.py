import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score, roc_curve

def compute_mv_curve(em_scorer, val_embeddings, n_uniform_samples=10000):
    """
    Phase 4: Computes the Mass-Volume (MV) Curve.
    
    Mass M(\lambda) = Probability mass of the region where density f(x) >= \lambda
    Volume V(\lambda) = Lebesgue measure (volume) of that region.
    
    We estimate Volume using Monte Carlo sampling from a uniform distribution 
    bounding the validation embeddings.
    
    Args:
        em_scorer: Fitted EMScorer instance.
        val_embeddings: Embeddings of the validation/test set.
        n_uniform_samples: Number of points for Monte Carlo volume estimation.
        
    Returns:
        masses: Array of mass values.
        volumes_norm: Array of normalized volume values.
        auc_mv: Area Under the MV Curve.
    """
    X = em_scorer._prepare_data(val_embeddings)
    
    # 1. Compute density (log-likelihood) for the actual validation data
    _, ll_val = em_scorer.score(X)
    
    # 2. Generate Uniform Reference Sample to estimate Volume
    # Define bounding box
    min_vals = np.min(X, axis=0) - 0.5 * np.std(X, axis=0)
    max_vals = np.max(X, axis=0) + 0.5 * np.std(X, axis=0)
    
    # Sample uniformly within the box
    U = np.random.uniform(low=min_vals, high=max_vals, size=(n_uniform_samples, X.shape[1]))
    
    # Compute density for uniform samples
    _, ll_uniform = em_scorer.score(U)
    
    # 3. Create Thresholds (\lambda in log scale)
    # Sort log-likelihoods from highest to lowest
    thresholds = np.sort(ll_val)[::-1]
    
    masses = []
    vol_props = []
    
    n_val = len(ll_val)
    
    for lambda_th in thresholds:
        # Mass: proportion of validation points with log-likelihood >= \lambda
        mass = np.sum(ll_val >= lambda_th) / n_val
        
        # Volume proportion: proportion of uniform points with log-likelihood >= \lambda
        vol_prop = np.sum(ll_uniform >= lambda_th) / n_uniform_samples
        
        masses.append(mass)
        vol_props.append(vol_prop)
        
    masses = np.array(masses)
    vol_props = np.array(vol_props)
    
    # Normalize volume to [0, 1]. Since Volume = vol_prop * box_volume, 
    # normalizing by max cancels out the box_volume factor, avoiding float overflow.
    if np.max(vol_props) > 0:
        volumes_norm = vol_props / np.max(vol_props)
    else:
        volumes_norm = vol_props
        
    auc_mv = auc(masses, volumes_norm)
    
    return masses, volumes_norm, auc_mv

def evaluate_baselines(anomaly_scores, true_labels):
    """
    Computes standard classification metrics for baselines.
    
    Args:
        anomaly_scores: Array of anomaly scores (higher = more anomalous).
        true_labels: Binary array where 1 indicates an actual anomaly.
        
    Returns:
        Dictionary of metrics (ROC_AUC, PR_AUC).
    """
    # AUC-ROC
    roc_auc = roc_auc_score(true_labels, anomaly_scores)
    
    # Precision-Recall
    precision, recall, _ = precision_recall_curve(true_labels, anomaly_scores)
    pr_auc = auc(recall, precision)
    
    return {
        'ROC_AUC': roc_auc,
        'PR_AUC': pr_auc
    }

def plot_mv_curve(masses, volumes, save_path=None):
    """Plots the Mass-Volume curve."""
    plt.figure(figsize=(8, 6))
    plt.plot(masses, volumes, lw=2, color='darkorange', label='MV Curve')
    plt.xlabel('Mass (Probability)')
    plt.ylabel('Normalized Volume')
    plt.title('Mass-Volume (MV) Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()
