import torch
import numpy as np

def build_knn_graph(node_features, k=5, metric='euclidean'):
    """
    Builds a K-Nearest Neighbors graph from node features.
    This is useful when you don't have an explicit predefined graph structure.
    
    Args:
        node_features (numpy.ndarray or torch.Tensor): Shape [Num_Nodes, Feature_Dim].
                                                       Could be geographical coordinates or 
                                                       historical average features.
        k (int): Number of nearest neighbors.
        metric (str): Distance metric (e.g., 'euclidean').
        
    Returns:
        edge_index (torch.LongTensor): Graph connectivity of shape [2, num_edges].
        edge_weight (torch.FloatTensor): Edge weights (e.g., inverse distances).
    """
    if isinstance(node_features, torch.Tensor):
        node_features = node_features.numpy()
        
    from sklearn.neighbors import kneighbors_graph
    
    # Create KNN graph (sparse matrix)
    # mode='distance' gives the distances as values
    A = kneighbors_graph(node_features, n_neighbors=k, mode='distance', metric=metric, include_self=False)
    
    # Convert sparse matrix to edge_index and edge_weight
    A_coo = A.tocoo()
    
    # edge_index
    row = torch.from_numpy(A_coo.row).to(torch.long)
    col = torch.from_numpy(A_coo.col).to(torch.long)
    edge_index = torch.stack([row, col], dim=0)
    
    # edge_weight: Convert distance to similarity weight (e.g., Gaussian kernel)
    distances = torch.from_numpy(A_coo.data).to(torch.float)
    sigma = torch.std(distances)
    if sigma == 0: sigma = 1.0 # prevent division by zero
    edge_weight = torch.exp(- (distances ** 2) / (2 * sigma ** 2))
    
    return edge_index, edge_weight

def load_adjacency_matrix(csv_path):
    """
    Placeholder function to load an explicit adjacency matrix from a CSV file.
    """
    # Example implementation:
    # import pandas as pd
    # df = pd.read_csv(csv_path, index_col=0)
    # A = df.values
    # ... convert to edge_index ...
    pass
