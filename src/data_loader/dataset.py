import torch
from torch.utils.data import Dataset
import numpy as np

class SpatiotemporalDataset(Dataset):
    """
    Custom PyTorch Dataset for Spatiotemporal Data.
    Handles sliding window generation over time series data.
    """
    def __init__(self, data, seq_len, pred_len, transform=None):
        """
        Args:
            data (numpy.ndarray or torch.Tensor): The input data of shape 
                                                  [Total_Time_Steps, Num_Nodes, Num_Features].
            seq_len (int): Length of the input sequence (lookback window).
            pred_len (int): Length of the prediction sequence.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.transform = transform
        
        # Calculate total number of valid samples
        self.total_samples = len(data) - seq_len - pred_len + 1

    def __len__(self):
        return max(0, self.total_samples)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # Get the input sequence (x) and the target sequence (y)
        x_start = idx
        x_end = idx + self.seq_len
        y_start = x_end
        y_end = y_start + self.pred_len

        x = self.data[x_start:x_end]
        y = self.data[y_start:y_end]

        # Convert to tensors if they are numpy arrays
        if isinstance(x, np.ndarray):
            x = torch.FloatTensor(x)
        if isinstance(y, np.ndarray):
            y = torch.FloatTensor(y)

        if self.transform:
            x = self.transform(x)
            
        return x, y
