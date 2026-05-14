import numpy as np
import warnings
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

def compute_mv_auc(s_X, s_U, box_volume, alpha_min=0.9, alpha_max=0.999, n_steps=100, normalize_volume=True):
    """
    Computes the Area Under the Mass-Volume (MV) Curve over the interval [alpha_min, alpha_max].
    
    MV_s(\alpha) = inf { Leb(s >= u) s.t. P_n(s(X) >= u) >= \alpha }
    """
    alphas = np.linspace(alpha_min, alpha_max, n_steps)
    mv_vals = []
    
    for alpha in alphas:
        # Find threshold u such that P(s(X) >= u) >= alpha
        # This corresponds to the (1 - alpha)-quantile of s_X
        u_alpha = np.quantile(s_X, 1.0 - alpha)
        
        # Estimate Relative volume (normalized to [0, 1] of the bounding box)
        # using Monte-Carlo approximation. This ensures fair comparison across spaces.
        if normalize_volume:
            vol = np.mean(s_U >= u_alpha)
        else:
            vol = box_volume * np.mean(s_U >= u_alpha)
        mv_vals.append(vol)
        
    # Calculate Area Under the MV Curve using Trapezoidal rule
    auc_mv = np.trapz(mv_vals, alphas)
    return auc_mv, alphas, mv_vals

def compute_em_auc(s_X, s_U, box_volume, target_em=0.9, n_steps=1000, normalize_volume=True):
    """
    Computes the Area Under the Excess-Mass (EM) Curve over the interval [0, EM_s^{-1}(target_em)].
    
    EM_s(t) = sup_{u >= 0} { P_n(s(X) >= u) - t * Leb(s >= u) }
    """
    # Use unique values in s_X as candidate thresholds for the supremum
    # To optimize performance, we can sample percentiles if the dataset is too large
    if len(s_X) > 1000:
        thresholds = np.quantile(s_X, np.linspace(0, 1, 1000))
    else:
        thresholds = np.unique(s_X)
        
    masses = np.array([np.mean(s_X >= u) for u in thresholds])
    
    if normalize_volume:
        volumes = np.array([np.mean(s_U >= u) for u in thresholds])
    else:
        volumes = box_volume * np.array([np.mean(s_U >= u) for u in thresholds])
    
    # Find t_max such that EM_s(t_max) = target_em
    # For all u where Mass(u) > target_em, we need t >= (Mass(u) - target_em) / Vol(u)
    valid_idx = masses > target_em
    if not np.any(valid_idx):
        t_max = 0.0
    else:
        vol_valid = volumes[valid_idx]
        mass_valid = masses[valid_idx]
        
        # Smooth zero volumes to avoid infinity
        vol_smoothed = np.maximum(vol_valid, 1e-4)
        t_candidates = (mass_valid - target_em) / vol_smoothed
        
        # Cap t_max to a reasonable density multiplier (e.g. 100) to ensure comparability
        t_max = min(np.max(t_candidates), 100.0)
            
    if t_max <= 0:
        return 0.0, [], []
        
    t_vals = np.linspace(0, t_max, n_steps)
    em_vals = []
    
    for t in t_vals:
        em_t = np.max(masses - t * volumes)
        em_vals.append(em_t)
        
    auc_em = np.trapz(em_vals, t_vals)
    return auc_em, t_vals, em_vals

import matplotlib.pyplot as plt

def plot_goix_curves(mv_alphas, mv_vals, em_t_vals, em_vals, save_path_mv=None, save_path_em=None):
    """Plots and saves the MV and EM curves."""
    if len(mv_alphas) > 0 and len(mv_vals) > 0:
        plt.figure(figsize=(8, 6))
        plt.plot(mv_alphas, mv_vals, lw=2, color='darkorange', label='MV Curve')
        plt.xlabel('Alpha (Mass)')
        plt.ylabel('Volume')
        plt.title('Mass-Volume (MV) Curve')
        plt.legend(loc='upper left')
        plt.grid(True)
        if save_path_mv:
            plt.savefig(save_path_mv)
        else:
            plt.show()
        plt.close()
        
    if len(em_t_vals) > 0 and len(em_vals) > 0:
        plt.figure(figsize=(8, 6))
        plt.plot(em_t_vals, em_vals, lw=2, color='blue', label='EM Curve')
        plt.xlabel('t')
        plt.ylabel('Excess Mass')
        
        if np.max(em_t_vals) > 1:
            plt.xscale('symlog', linthresh=0.01)
            plt.xlabel('t (symlog scale)')
            
        plt.title('Excess-Mass (EM) Curve')
        plt.legend(loc='upper right')
        plt.grid(True)
        if save_path_em:
            plt.savefig(save_path_em)
        else:
            plt.show()
        plt.close()

def evaluate_high_dim(ad_algorithm, X, d_prime=5, m=50, n_uniform_samples=10000, algo_name=None):
    """
    Algorithm 1: Evaluates an AD algorithm on high dimensional data by averaging 
    the MV and EM AUC scores over m random sub-spaces of dimension d_prime.
    
    Args:
        ad_algorithm: Scikit-learn style anomaly detection model.
        X: Dataset (numpy array of shape [n_samples, n_features]).
        d_prime: Dimension of the random sub-spaces.
        m: Number of iterations (random sub-spaces).
        n_uniform_samples: Number of uniform samples for Monte Carlo volume estimation.
        
    Returns:
        Dictionary containing the mean and std of MV and EM AUC scores.
    """
    n_features = X.shape[1]
    d_prime = min(d_prime, n_features)
    
    mv_aucs = []
    em_aucs = []
    
    for k in range(m):
        # 1. Randomly select d' features
        features = np.random.choice(n_features, d_prime, replace=False)
        X_sub = X[:, features]
        
        # 2. Train model on the sub-space
        ad_algorithm.fit(X_sub)
        
        # 3. Compute scoring function s(X)
        # Note: Goix's formulation assumes s(X) is higher for NORMAL points (like a density).
        # In sklearn, `score_samples` or `decision_function` usually follow this convention.
        if hasattr(ad_algorithm, "score_samples"):
            s_X = ad_algorithm.score_samples(X_sub)
        elif hasattr(ad_algorithm, "decision_function"):
            s_X = ad_algorithm.decision_function(X_sub)
        else:
            raise ValueError("Algorithm must implement 'score_samples' or 'decision_function'.")
            
        # 4. Generate Uniform Reference Sample U in the bounding box
        # Expand the bounding box slightly by 5% to avoid edge artifacts
        min_vals = np.min(X_sub, axis=0)
        max_vals = np.max(X_sub, axis=0)
        margin = 0.05 * (max_vals - min_vals)
        margin[margin == 0] = 1e-3  # Handle zero-variance features
        
        min_vals = min_vals - margin
        max_vals = max_vals + margin
        
        box_volume = np.prod(max_vals - min_vals)
        U_sub = np.random.uniform(low=min_vals, high=max_vals, size=(n_uniform_samples, d_prime))
        
        # 5. Score uniform samples s(U)
        if hasattr(ad_algorithm, "score_samples"):
            s_U = ad_algorithm.score_samples(U_sub)
        else:
            s_U = ad_algorithm.decision_function(U_sub)
            
        # 6. Compute MV and EM AUC Criteria
        auc_mv, alphas, mv_vals = compute_mv_auc(s_X, s_U, box_volume)
        auc_em, t_vals, em_vals = compute_em_auc(s_X, s_U, box_volume)
        
        if k == 0 and algo_name is not None:
            import os
            os.makedirs('logs', exist_ok=True)
            plot_goix_curves(alphas, mv_vals, t_vals, em_vals, 
                             save_path_mv=f'logs/{algo_name}_mv_curve.png',
                             save_path_em=f'logs/{algo_name}_em_curve.png')
        
        mv_aucs.append(auc_mv)
        em_aucs.append(auc_em)
        
    return {
        'MV_AUC_mean': np.mean(mv_aucs),
        'MV_AUC_std': np.std(mv_aucs),
        'EM_AUC_mean': np.mean(em_aucs),
        'EM_AUC_std': np.std(em_aucs)
    }

if __name__ == "__main__":
    # --- Example Usage ---
    np.random.seed(42)
    # Generate some high-dimensional random dataset
    X_dummy = np.random.randn(500, 50)
    
    print("Evaluating Isolation Forest...")
    iso_forest = IsolationForest(n_estimators=100, random_state=42)
    results_if = evaluate_high_dim(iso_forest, X_dummy, d_prime=5, m=10)
    for k, v in results_if.items():
        print(f"  {k}: {v:.4f}")
        
    print("\nEvaluating One-Class SVM...")
    ocsvm = OneClassSVM(gamma='auto')
    results_svm = evaluate_high_dim(ocsvm, X_dummy, d_prime=5, m=10)
    for k, v in results_svm.items():
        print(f"  {k}: {v:.4f}")
        
    # Note on LOF: LocalOutlierFactor with novelty=True is required to use decision_function
    print("\nEvaluating Local Outlier Factor...")
    lof = LocalOutlierFactor(novelty=True)
    results_lof = evaluate_high_dim(lof, X_dummy, d_prime=5, m=10)
    for k, v in results_lof.items():
        print(f"  {k}: {v:.4f}")
