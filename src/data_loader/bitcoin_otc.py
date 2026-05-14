import os
import urllib.request
import pandas as pd
import numpy as np
import torch
import networkx as nx
from torch_geometric.data import Data
from tqdm import tqdm

class BitcoinOTCLoader:
    """
    Phase 1: Data Engineering for Bitcoin-OTC Dataset.
    Generates temporal graph snapshots and extracts structural features.
    """
    def __init__(self, data_dir='data/raw', interval_days=None, target_num_snapshots=50):
        self.data_dir = data_dir
        self.interval_days = interval_days
        self.target_num_snapshots = target_num_snapshots
        self.file_path = os.path.join(data_dir, 'soc-sign-bitcoinotc.csv')
        self.url = "https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz"
        os.makedirs(data_dir, exist_ok=True)
        
    def download_data(self):
        if not os.path.exists(self.file_path):
            print(f"Downloading dataset from {self.url}...")
            import gzip
            gz_path = self.file_path + ".gz"
            urllib.request.urlretrieve(self.url, gz_path)
            with gzip.open(gz_path, 'rb') as f_in:
                with open(self.file_path, 'wb') as f_out:
                    f_out.write(f_in.read())
            os.remove(gz_path)
            print("Download complete.")

    def load_and_split(self):
        """
        Loads the CSV and splits it into discrete temporal snapshots.
        """
        print("Loading and processing dataset...")
        cols = ['SOURCE', 'TARGET', 'RATING', 'TIME']
        df = pd.read_csv(self.file_path, names=cols)
        
        # Normalize ratings from [-10, 10] to [0, 1] or use raw for specific logic.
        # Here we keep raw but note it for model weights.
        
        # Convert TIME to datetime
        df['TIME'] = pd.to_datetime(df['TIME'], unit='s')
        
        # Normalize Node IDs to be contiguous 0-indexed integers
        unique_nodes = pd.concat([df['SOURCE'], df['TARGET']]).unique()
        self.num_nodes = len(unique_nodes)
        node_mapping = {node_id: i for i, node_id in enumerate(unique_nodes)}
        df['SOURCE'] = df['SOURCE'].map(node_mapping)
        df['TARGET'] = df['TARGET'].map(node_mapping)
        
        # Determine temporal splits
        start_time = df['TIME'].min()
        end_time = df['TIME'].max()
        
        if self.interval_days is not None:
            interval = pd.Timedelta(days=self.interval_days)
        elif self.target_num_snapshots is not None:
            total_duration = end_time - start_time
            interval = total_duration / self.target_num_snapshots
            self.interval_days = interval.total_seconds() / (24 * 3600)
        else:
            raise ValueError("Must provide either interval_days or target_num_snapshots")
        
        snapshots = []
        current_time = start_time
        while current_time < end_time:
            next_time = current_time + interval
            mask = (df['TIME'] >= current_time) & (df['TIME'] < next_time)
            snapshot_df = df[mask]
            
            if not snapshot_df.empty:
                snapshots.append(snapshot_df)
            current_time = next_time
            
        print(f"Generated {len(snapshots)} temporal snapshots (interval={self.interval_days:.2f} days).")
        return snapshots

    def build_graphs(self, snapshots):
        """
        Constructs PyG Data objects and extracts features for each snapshot.
        Features: Degree centrality, Clustering coefficient, Avg rating received.
        """
        print("Building graph snapshots and extracting features...")
        graphs = []
        
        for t, df_snap in enumerate(tqdm(snapshots, desc="Processing Snapshots")):
            # Build networkx graph for easy feature extraction
            G = nx.DiGraph()
            G.add_nodes_from(range(self.num_nodes)) # Ensure all nodes exist in every snapshot
            
            edges = list(zip(df_snap['SOURCE'], df_snap['TARGET'], df_snap['RATING']))
            G.add_weighted_edges_from(edges)
            
            # Feature 1: Degree Centrality (In and Out)
            in_degree = dict(G.in_degree(weight=None))
            out_degree = dict(G.out_degree(weight=None))
            
            # Feature 2: Clustering Coefficient (Treating as undirected for standard clustering)
            G_undirected = G.to_undirected()
            clustering = nx.clustering(G_undirected)
            
            # Feature 3: Avg Rating Received (In-weight / In-degree)
            in_weight = dict(G.in_degree(weight='weight'))
            avg_rating_recv = {node: (in_weight[node] / in_degree[node]) if in_degree[node] > 0 else 0 
                               for node in G.nodes()}
            
            # Construct Node Feature Matrix X [N, F]
            x = np.zeros((self.num_nodes, 4), dtype=np.float32)
            for i in range(self.num_nodes):
                x[i, 0] = in_degree.get(i, 0)
                x[i, 1] = out_degree.get(i, 0)
                x[i, 2] = clustering.get(i, 0.0)
                x[i, 3] = avg_rating_recv.get(i, 0.0)
            
            # Normalize features (Standardization could also be applied globally later)
            x = torch.tensor(x)
            
            # Edge Index and Weights
            if len(df_snap) > 0:
                edge_index = torch.tensor([df_snap['SOURCE'].values, df_snap['TARGET'].values], dtype=torch.long)
                edge_weight = torch.tensor(df_snap['RATING'].values, dtype=torch.float32)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_weight = torch.empty((0,), dtype=torch.float32)
                
            # Create PyG Data
            # We also store the ratings to use later for evaluating anomalies
            data = Data(x=x, edge_index=edge_index, edge_attr=edge_weight)
            data.snapshot_idx = t
            graphs.append(data)
            
        return graphs

    def get_dataset(self):
        self.download_data()
        snapshots_df = self.load_and_split()
        graphs = self.build_graphs(snapshots_df)
        return graphs, self.num_nodes

if __name__ == '__main__':
    loader = BitcoinOTCLoader()
    graphs, num_nodes = loader.get_dataset()
    print(f"Total nodes in dataset: {num_nodes}")
    print(f"Node feature shape in snapshot 0: {graphs[0].x.shape}")
