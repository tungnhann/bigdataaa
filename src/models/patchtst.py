import torch
import torch.nn as nn

class PatchTST(nn.Module):
    """
    Patch Time Series Transformer for capturing temporal dependencies.
    Splits a time series into overlapping patches before passing to a Transformer.
    """
    def __init__(self, c_in, seq_len, pred_len, patch_len, stride, 
                 d_model=16, n_heads=4, e_layers=3, dropout=0.2):
        super(PatchTST, self).__init__()
        self.c_in = c_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        
        # Calculate number of patches
        self.patch_num = int((seq_len - patch_len) / stride + 1)
        
        # Patch embedding layer
        self.patch_embedding = nn.Linear(patch_len, d_model)
        
        # Position embedding
        self.position_embedding = nn.Parameter(torch.randn(1, self.patch_num, d_model))
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=d_model * 4, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        
        # Flatten and prediction head
        # We predict for each channel independently, so output is [Batch, Channels, PredLen]
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(self.patch_num * d_model, pred_len)
        )

    def forward(self, x, return_embedding=False):
        """
        Args:
            x (Tensor): Input time series of shape [Batch, Channels, SeqLen].
                        Note: In a hybrid GNN-PatchTST model, 'Channels' could 
                        represent 'Nodes' or 'Features per Node'.
            return_embedding (bool): If True, returns the flattened transformer embeddings 
                                     instead of the final prediction.
        
        Returns:
            Tensor: Predictions of shape [Batch, Channels, PredLen] if return_embedding is False.
                    Embeddings of shape [Batch, Channels, PatchNum * d_model] if return_embedding is True.
        """
        B, C, L = x.shape
        
        # 1. Patching
        # Shape: [Batch * Channels, PatchNum, PatchLen]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = x.reshape(B * C, -1, self.patch_len)
        
        # 2. Patch Embedding
        # Shape: [Batch * Channels, PatchNum, d_model]
        x = self.patch_embedding(x)
        
        # 3. Add Positional Encoding
        x = x + self.position_embedding
        
        # 4. Transformer Encoder
        # Shape: [Batch * Channels, PatchNum, d_model]
        x = self.transformer_encoder(x)
        
        # Flatten for prediction head or embedding return
        x_flat = x.flatten(start_dim=-2) # [Batch * Channels, PatchNum * d_model]
        
        if return_embedding:
            # Reshape to [Batch, Channels, Embedding_Dim]
            return x_flat.reshape(B, C, -1)
            
        # 5. Prediction Head
        # Shape: [Batch * Channels, PredLen]
        # We need to bypass the Flatten in self.head since we already flattened
        # Or just use the linear layer directly if we redefine it. 
        # But self.head is nn.Sequential(nn.Flatten, nn.Linear). We can just pass x.
        x = self.head(x)
        
        # Reshape back to [Batch, Channels, PredLen]
        x = x.reshape(B, C, self.pred_len)
        
        return x
