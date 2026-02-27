import torch
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import GATv2Conv
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm
from torch_geometric.loader import NeighborLoader

def create_loader(data, input_nodes=None, batch_size=128, num_neighbors=[15, 10, 5]):
    """
    data: your full Data object
    input_nodes: optional mask or list of nodes to use as seed nodes
    batch_size: number of seed nodes per batch
    num_neighbors: number of neighbors to sample at each layer (3-hop GNN in this case)
    """
    loader = NeighborLoader(
        data,
        input_nodes=input_nodes,  # or None to use all nodes
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=True
    )
    return loader


class GAT_auto(torch.nn.Module):
    def __init__(self, dim_in, dim_h, latent_dim, heads, dropout=0.0, batch_size=30):
        super().__init__()

        self.gat1 = GATv2Conv(dim_in, dim_h, heads=heads, share_weights=False, concat=False)
        self.gat1b = GATv2Conv(dim_h, dim_h, heads=heads, share_weights=False, concat=False)
        self.gat2 = GATv2Conv(dim_h, latent_dim, heads=heads, share_weights=False, concat=False)
        
        self.gat3 = GATv2Conv(latent_dim, dim_h, heads=heads, share_weights=False, concat=False)
        self.gat3b = GATv2Conv(dim_h, dim_h, heads=heads, share_weights=False, concat=False)
        self.gat4 = GATv2Conv(dim_h, dim_h, heads=1, share_weights=False, concat=False)

        self.linear = torch.nn.Linear(dim_h, dim_in)

        self.dropout = torch.nn.Dropout(p=dropout)

        self.batch_size = batch_size  

    def encode(self, x, edge_index):
        x, attn_weights = self.gat1(x, edge_index, return_attention_weights=True)
        x = F.elu(x)
        x = self.dropout(x)

        x = self.gat1b(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)

        z = self.gat2(x, edge_index)
        
        return z, attn_weights

    def decode(self, z, edge_index):
        z = self.gat3(z, edge_index)
        z = F.elu(z)
        z = self.dropout(z)

        z = self.gat3b(z, edge_index)
        z = F.elu(z)
        z = self.dropout(z)

        z = self.gat4(z, edge_index)
        x_rec = self.linear(z)
        return z, x_rec

    def forward(self, x, edge_index):
        z, attn_weights = self.encode(x, edge_index)
        _, x_rec = self.decode(z, edge_index)
        return z, x_rec, attn_weights

    def fit(self, data, epochs, learning_rate=0.008, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
            
        loader = NeighborLoader(
            data,
            input_nodes=None,
            num_neighbors=[15, 10, 5],
            batch_size=batch_size,
            shuffle=True
        )
    
        optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate, weight_decay=5e-4)
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=20, threshold=0.01, min_lr=0.0005)
    
        self.train()
        self.loss_history = []
        learning_rates = np.zeros(epochs + 1)
        tr_losses = np.zeros(epochs + 1)
    
        self.latent_spaces = []
        self.attention_weights = []
        self.reconstructed_spaces = []
    
        device = next(self.parameters()).device
    
        for epoch in tqdm(range(epochs + 1)):
            epoch_loss = 0
    
            for batch in loader:
                optimizer.zero_grad()
                batch = batch.to(device)
    
                z, x_rec, _ = self(batch.x, batch.edge_index)
                loss = F.mse_loss(x_rec[batch.batch], batch.x[batch.batch])
                loss.backward()
                optimizer.step()
    
                epoch_loss += loss.item()
    
            avg_loss = epoch_loss / len(loader)
            scheduler.step(avg_loss)
    
            self.loss_history.append(avg_loss)
            tr_losses[epoch] = avg_loss
            learning_rates[epoch] = optimizer.param_groups[0]["lr"]
    
            # Forward pass to get all latent spaces 
            self.eval()
            with torch.no_grad():
                full_data = data.to(device)
                z_full, x_rec_full, attn_weights_full = self(full_data.x, full_data.edge_index)
                self.latent_spaces.append(z_full.detach().cpu())
                self.reconstructed_spaces.append(x_rec_full.detach().cpu())
    
                # attn_weights_full is (edge_index, alpha)
                edge_index_full, alpha_full = attn_weights_full
                self.attention_weights.append((
                    edge_index_full.detach().cpu(),
                    alpha_full.detach().cpu()
                ))
            self.train()
    
            if epoch % 10 == 0:
                print(f"Epoch {epoch:>3} | Avg Loss: {avg_loss:.5f} | LR: {learning_rates[epoch]:.5f}")
    
        return tr_losses, learning_rates



    def get_latent_spaces(self):
        return self.latent_spaces

    def get_attention_weights(self):
        return self.attention_weights

    def get_rec_spaces(self):
        return self.reconstructed_spaces
