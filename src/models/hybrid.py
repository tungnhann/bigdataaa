import torch
import torch.nn as nn
from .gnn import SpatiotemporalGNN
from .patchtst import PatchTST

class HybridGNNPatchTST(nn.Module):
    """
    Hybrid model combining GNN (for spatial features) and PatchTST (for temporal features).
    
    Data Flow:
    1. Input Shape: [Batch, SeqLen, Nodes, Features]
    2. Pass through GNN at each time step to get spatial embeddings.
       Shape becomes: [Batch, SeqLen, Nodes, HiddenFeatures]
    3. Reshape for PatchTST: [Batch * Nodes, HiddenFeatures, SeqLen]
    4. Pass through PatchTST to capture temporal dependencies.
    5. Output Shape (for anomaly detection/forecasting): [Batch, Nodes, PredLen] or Embeddings
    """
    def __init__(self, 
                 num_nodes, 
                 in_features, 
                 gnn_hidden_dim, 
                 gnn_layers=2,
                 seq_len=96, 
                 pred_len=24, 
                 patch_len=16, 
                 stride=8,
                 tst_d_model=32, 
                 tst_heads=4, 
                 tst_layers=2,
                 dropout=0.2):
        super(HybridGNNPatchTST, self).__init__()
        
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.gnn_hidden_dim = gnn_hidden_dim
        
        # 1. Spatial Encoder
        self.gnn = SpatiotemporalGNN(
            in_channels=in_features,
            hidden_channels=gnn_hidden_dim,
            out_channels=gnn_hidden_dim,
            num_layers=gnn_layers,
            dropout=dropout
        )
        
        # 2. Temporal Encoder
        # c_in is the output channel of GNN
        self.patchtst = PatchTST(
            c_in=gnn_hidden_dim,
            seq_len=seq_len,
            pred_len=pred_len,
            patch_len=patch_len,
            stride=stride,
            d_model=tst_d_model,
            n_heads=tst_heads,
            e_layers=tst_layers,
            dropout=dropout
        )

    def forward(self, x, edge_index, edge_weight=None, return_embedding=False):
        """
        Args:
            x (Tensor): Input tensor of shape [Batch, SeqLen, Nodes, Features].
            edge_index (LongTensor): Graph connectivity.
            edge_weight (Tensor, optional): Edge weights.
            return_embedding (bool): If True, return latent embeddings instead of predictions.
        
        Returns:
            Tensor: Predictions or Embeddings.
        """
        B, S, N, F = x.shape
        
        # --- Spatial Processing (GNN) ---
        # We need to process each time step through the GNN.
        # Reshape to treat B*S as the new batch dimension for PyG
        x_reshaped = x.view(B * S, N, F)
        
        # Placeholder for GNN outputs
        gnn_outs = []
        for i in range(B * S):
            # Process graph by graph
            # Note: For efficiency, you might want to use PyG's DataLoader to batch graphs
            out = self.gnn(x_reshaped[i], edge_index, edge_weight)
            gnn_outs.append(out)
            
        x_gnn = torch.stack(gnn_outs, dim=0) # [B*S, N, gnn_hidden_dim]
        
        # Reshape back to include Sequence dimension
        x_gnn = x_gnn.view(B, S, N, self.gnn_hidden_dim)
        
        # --- Temporal Processing (PatchTST) ---
        # PatchTST expects [Batch, Channels, SeqLen]. 
        # Here, Channels = Features, and we process each Node independently 
        # (or consider Nodes as independent samples).
        
        # Reshape to [Batch * Nodes, gnn_hidden_dim, SeqLen]
        x_tst = x_gnn.permute(0, 2, 3, 1).contiguous() # [B, N, F, S]
        x_tst = x_tst.view(B * N, self.gnn_hidden_dim, S)
        
        # Forward through PatchTST
        if return_embedding:
            out_tst = self.patchtst(x_tst, return_embedding=True) # [B*N, gnn_hidden_dim, PatchNum * d_model]
            
            # Reshape to [Batch, Nodes, Embedding_Dim]
            embedding_dim = out_tst.shape[-1]
            out_final = out_tst.view(B, N, self.gnn_hidden_dim * embedding_dim)
            return out_final
        else:
            out_tst = self.patchtst(x_tst) # [B*N, gnn_hidden_dim, PredLen]
            
            # --- Final Aggregation/Prediction Head ---
            out_tst = out_tst.mean(dim=1) # [B*N, PredLen]
            
            # Reshape to [Batch, Nodes, PredLen]
            out_final = out_tst.view(B, N, self.pred_len)
            
            return out_final
