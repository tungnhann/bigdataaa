import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv

class SpatiotemporalGNN(nn.Module):
    """
    Graph Neural Network for spatial feature extraction.
    Supports GCN, GraphSAGE, or GAT layers.
    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, gnn_type='sage', dropout=0.2):
        super(SpatiotemporalGNN, self).__init__()
        self.num_layers = num_layers
        self.gnn_type = gnn_type.lower()
        self.dropout = dropout

        self.convs = nn.ModuleList()
        
        # Select GNN Layer type
        if self.gnn_type == 'gcn':
            layer_class = GCNConv
        elif self.gnn_type == 'sage':
            layer_class = SAGEConv
        elif self.gnn_type == 'gat':
            layer_class = GATConv
        else:
            raise ValueError(f"Unsupported GNN type: {gnn_type}. Choose 'gcn', 'sage', or 'gat'.")

        # Build layers
        if num_layers == 1:
            self.convs.append(layer_class(in_channels, out_channels))
        else:
            self.convs.append(layer_class(in_channels, hidden_channels))
            for _ in range(num_layers - 2):
                self.convs.append(layer_class(hidden_channels, hidden_channels))
            self.convs.append(layer_class(hidden_channels, out_channels))

    def forward(self, x, edge_index, edge_weight=None):
        """
        Args:
            x (Tensor): Node feature matrix of shape [num_nodes, in_channels].
                        In a spatiotemporal context, this could be the features 
                        at a specific time step.
            edge_index (LongTensor): Graph connectivity of shape [2, num_edges].
            edge_weight (Tensor, optional): Edge weights.
        
        Returns:
            Tensor: Updated node embeddings of shape [num_nodes, out_channels].
        """
        for i in range(self.num_layers):
            if self.gnn_type == 'sage':
                # GraphSAGE typically doesn't use edge weights in the default PyG implementation
                x = self.convs[i](x, edge_index)
            else:
                x = self.convs[i](x, edge_index, edge_weight)
            
            if i != self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
                
        return x
