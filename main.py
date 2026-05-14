import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader.bitcoin_otc import BitcoinOTCLoader
from src.models.hybrid import HybridGNNPatchTST
from src.engine.em_scorer import EMScorer
from src.utils.metrics import compute_mv_curve, evaluate_baselines, plot_mv_curve

def main():
    # 1. Configuration
    SEQ_LEN = 3         # Lookback window for temporal patterns
    TARGET_NUM_SNAPSHOTS = 50 # Automatically compute interval to get ~50 snapshots
    GNN_HIDDEN = 32
    PATCH_LEN = 1
    
    # 2. Load Data (Phase 1)
    print("--- PHASE 1: DATA ENGINEERING ---")
    loader = BitcoinOTCLoader(target_num_snapshots=TARGET_NUM_SNAPSHOTS)
    graphs, num_nodes = loader.get_dataset()
    
    T = len(graphs)
    if T <= SEQ_LEN:
        raise ValueError("Not enough snapshots to form a sequence. Increase data or decrease interval.")
        
    print(f"Total Snapshots: {T}, Nodes: {num_nodes}")
    
    # Extract feature tensor: Shape [T, Nodes, Features]
    features_list = [g.x for g in graphs]
    X_full = torch.stack(features_list) # [T, N, F]
    
    # For simplicity, we use the graph structure of the most recent time step in the window
    # In a full dynamic GNN, you might pass a list of edge_indexes. 
    # Here we simplify by using the last edge_index of the sequence.
    
    # We no longer construct a giant X_windows tensor to avoid OOM.
    # Instead, we will slice X_full directly during inference.
    edge_indexes = [graphs[i+SEQ_LEN-1].edge_index for i in range(T - SEQ_LEN)]
    
    # 3. Model Initialization (Phase 2)
    print("\n--- PHASE 2: HYBRID MODEL EMBEDDING EXTRACTION ---")
    in_features = X_full.shape[-1]
    
    model = HybridGNNPatchTST(
        num_nodes=num_nodes,
        in_features=in_features,
        gnn_hidden_dim=GNN_HIDDEN,
        seq_len=SEQ_LEN,
        patch_len=PATCH_LEN,
        stride=1,
        pred_len=1 # Not used when return_embedding=True
    )
    
    model.eval()
    
    # Extract embeddings (Assuming pre-trained or using as random feature extractor)
    # In a full scenario, you would train this model with a self-supervised loss first.
    print("Extracting embeddings for all temporal windows...")
    all_embeddings = []
    num_windows = T - SEQ_LEN
    with torch.no_grad():
        for b in range(num_windows):
            # Extract window directly from X_full to save memory
            x_batch = X_full[b:b+SEQ_LEN].unsqueeze(0) # [1, SeqLen, N, F]
            edge_idx = edge_indexes[b]
            emb = model(x_batch, edge_index=edge_idx, return_embedding=True) # [1, N, EmbDim]
            all_embeddings.append(emb.squeeze(0)) # [N, EmbDim]
            
            if (b + 1) % 10 == 0:
                print(f"Processed {b+1}/{num_windows} windows...")
            
    all_embeddings = torch.stack(all_embeddings) # [Batch, N, EmbDim]
    
    # Data Split: Chronological
    total_samples = all_embeddings.shape[0]
    train_end = int(0.7 * total_samples)
    val_end = int(0.85 * total_samples)
    
    train_emb = all_embeddings[:train_end] # [Train_Batch, N, EmbDim]
    val_emb = all_embeddings[train_end:val_end]
    test_emb = all_embeddings[val_end:]
    
    print(f"Train samples: {train_emb.shape[0]}, Val samples: {val_emb.shape[0]}, Test samples: {test_emb.shape[0]}")
    
    # 4. Anomaly Scoring via EM (Phase 3)
    print("\\n--- PHASE 3: EM ALGORITHM ---")
    # Flatten across batch and nodes to fit GMM on all node states in training period
    train_emb_flat = train_emb.view(-1, train_emb.shape[-1]).cpu().numpy()
    val_emb_flat = val_emb.view(-1, val_emb.shape[-1]).cpu().numpy()
    test_emb_flat = test_emb.view(-1, test_emb.shape[-1]).cpu().numpy()
    
    # Dimensionality Reduction using PCA
    # High-dimensional space (e.g. 3000+ D) causes the Curse of Dimensionality for GMM
    # and makes Monte Carlo Volume estimation impossible (Volume jumps from 0 to 1).
    # Reducing to 5D solves this mathematically and improves anomaly detection.
    from sklearn.decomposition import PCA
    print("Applying PCA to reduce dimensions to 5D for robust GMM fitting...")
    pca = PCA(n_components=5, random_state=42)
    train_emb_pca = pca.fit_transform(train_emb_flat)
    val_emb_pca = pca.transform(val_emb_flat)
    test_emb_pca = pca.transform(test_emb_flat)
    
    # Subsample training embeddings to avoid OOM during EM fitting
    max_train_samples = 20000
    if train_emb_pca.shape[0] > max_train_samples:
        print(f"Subsampling {max_train_samples} training samples for GMM fitting...")
        indices = np.random.permutation(train_emb_pca.shape[0])[:max_train_samples]
        train_emb_sampled = train_emb_pca[indices]
    else:
        train_emb_sampled = train_emb_pca
        
    scorer = EMScorer(n_components=5)
    scorer.fit(train_emb_sampled)
    
    val_scores, _ = scorer.score(val_emb_pca)
    test_scores, _ = scorer.score(test_emb_pca)
    
    # 5. Evaluation (Phase 4)
    print("\\n--- PHASE 4: EVALUATION ---")
    # For baseline evaluation, we need ground truth.
    # Bitcoin-OTC ratings are [-10, 10]. We consider ratings <= -5 as anomalous.
    # Let's extract the actual ratings for the Test period.
    # The test period starts at snapshot index `val_end + SEQ_LEN`.
    test_start_idx = val_end + SEQ_LEN
    true_labels = []
    
    for b in range(test_emb.shape[0]):
        snap_idx = test_start_idx + b
        g = graphs[snap_idx]
        
        # Determine node-level anomaly based on incoming edge ratings.
        # If a node receives a rating <= -5 in this snapshot, it's considered an anomaly.
        node_is_anomaly = np.zeros(num_nodes)
        if g.edge_attr.numel() > 0:
            edges = g.edge_index.numpy()
            ratings = g.edge_attr.numpy()
            for i, target in enumerate(edges[1]):
                if ratings[i] <= -5.0:
                    node_is_anomaly[target] = 1
        
        true_labels.append(node_is_anomaly)
        
    true_labels_flat = np.concatenate(true_labels)
    
    # 5. Evaluation (Phase 4)
    print("\n--- PHASE 4: HYBRID MODEL EVALUATION ---")
    from src.utils.metrics import evaluate_baselines
    from src.utils.goix_evaluation import compute_mv_auc, compute_em_auc, plot_goix_curves
    import os
    
    # 5.1 Supervised Baseline (ROC/PR using Ratings)
    metrics = evaluate_baselines(test_scores, true_labels_flat)
    print(f"Hybrid Model ROC-AUC: {metrics['ROC_AUC']:.4f}")
    print(f"Hybrid Model PR-AUC:  {metrics['PR_AUC']:.4f}")
    
    # 5.2 Unsupervised Evaluation (Goix MV/EM Curves)
    print("Computing MV/EM Curves for Hybrid Model...")
    # EMScorer was trained on 5D PCA embeddings, so we generate 5D uniform samples to evaluate it
    min_vals = np.min(test_emb_pca, axis=0)
    max_vals = np.max(test_emb_pca, axis=0)
    margin = 0.05 * (max_vals - min_vals)
    margin[margin == 0] = 1e-3
    min_vals -= margin
    max_vals += margin
    
    box_volume = np.prod(max_vals - min_vals)
    U_pca = np.random.uniform(low=min_vals, high=max_vals, size=(10000, 5))
    
    _, s_X = scorer.score(test_emb_pca)
    _, s_U = scorer.score(U_pca)
    
    auc_mv, mv_alphas, mv_vals = compute_mv_auc(s_X, s_U, box_volume)
    auc_em, em_t_vals, em_vals = compute_em_auc(s_X, s_U, box_volume)
    
    print(f"Hybrid Model MV-AUC: {auc_mv:.4f}")
    print(f"Hybrid Model EM-AUC: {auc_em:.4f}")
    
    os.makedirs('logs', exist_ok=True)
    plot_goix_curves(mv_alphas, mv_vals, em_t_vals, em_vals, 
                     save_path_mv='logs/hybrid_mv_curve.png', 
                     save_path_em='logs/hybrid_em_curve.png')
    print("Hybrid Model curves saved to logs/hybrid_mv_curve.png and logs/hybrid_em_curve.png")

    print("\n--- PHASE 4.5: UNSUPERVISED EVALUATION (Nicolas Goix Methodology on Baselines) ---")
    from src.utils.goix_evaluation import evaluate_high_dim
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    from sklearn.neighbors import LocalOutlierFactor
    
    # Evaluate on the original high-dimensional test embeddings using random sub-spaces
    X_test_eval = test_emb_flat
    
    # Subsample to speed up OCSVM and LOF which scale O(N^2) and take too long on large datasets
    max_test_samples = 5000
    if X_test_eval.shape[0] > max_test_samples:
        print(f"\nSubsampling {max_test_samples} test samples for fast evaluation...")
        indices = np.random.permutation(X_test_eval.shape[0])[:max_test_samples]
        X_test_eval = X_test_eval[indices]
    
    print("\nEvaluating Isolation Forest...")
    iso_forest = IsolationForest(n_estimators=100, random_state=42)
    if_results = evaluate_high_dim(iso_forest, X_test_eval, d_prime=5, m=50, algo_name='iforest')
    for k, v in if_results.items():
        print(f"  {k}: {v:.4f}")
        
    print("\nEvaluating One-Class SVM...")
    ocsvm = OneClassSVM(gamma='auto')
    svm_results = evaluate_high_dim(ocsvm, X_test_eval, d_prime=5, m=50, algo_name='ocsvm')
    for k, v in svm_results.items():
        print(f"  {k}: {v:.4f}")
        
    print("\nEvaluating Local Outlier Factor...")
    lof = LocalOutlierFactor(novelty=True)
    lof_results = evaluate_high_dim(lof, X_test_eval, d_prime=5, m=50, algo_name='lof')
    for k, v in lof_results.items():
        print(f"  {k}: {v:.4f}")
        
    print("\nEvaluation complete.")

if __name__ == '__main__':
    main()
