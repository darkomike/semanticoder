"""
Attention mechanism implementations for hierarchical code understanding.

This module provides various attention mechanisms specialized for code analysis:
- HierarchicalAttention: Multi-level attention (local, global, structural)
- LocalAttention: Sliding window attention for local context
- StructuralAttention: Graph-based attention for AST structures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import math


class HierarchicalAttention(nn.Module):
    """
    Hierarchical attention mechanism combining local, global, and structural attention.
    
    This attention mechanism operates at multiple levels:
    1. Local attention: Focus on nearby tokens within a window
    2. Global attention: Sparse attention to distant important tokens
    3. Structural attention: Attention based on AST relationships
    
    Args:
        hidden_size: Hidden dimension size
        num_heads: Number of attention heads
        local_window: Size of local attention window
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        local_window: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.local_window = local_window
        self.head_dim = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        # Local attention
        self.local_attention = LocalAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            window_size=local_window,
            dropout=dropout
        )
        
        # Global attention (sparse)
        self.global_attention = SparseGlobalAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            sparsity_ratio=0.1,
            dropout=dropout
        )
        
        # Attention fusion
        self.attention_fusion = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization and feedforward
        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size)
        
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of hierarchical attention.
        
        Args:
            hidden_states: Input hidden states [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary containing output hidden states and optionally attention weights
        """
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # 1. Local attention
        local_output = self.local_attention(hidden_states, attention_mask)
        
        # 2. Global attention
        global_output = self.global_attention(hidden_states, attention_mask)
        
        # 3. Fuse local and global attention
        # Use attention mechanism to combine local and global information
        combined_input = torch.stack([local_output, global_output], dim=2)  # [batch, seq, 2, hidden]
        combined_input = combined_input.view(batch_size * seq_len, 2, hidden_size)
        
        fused_output, attention_weights = self.attention_fusion(
            combined_input[:, 0:1],  # Query: local attention
            combined_input,          # Key, Value: both local and global
            combined_input
        )
        
        fused_output = fused_output.view(batch_size, seq_len, hidden_size)
        
        # 4. Residual connection and layer norm
        output = self.layer_norm1(hidden_states + self.dropout(fused_output))
        
        # 5. Feedforward network
        ff_output = self.feedforward(output)
        output = self.layer_norm2(output + ff_output)
        
        result = {'hidden_states': output}
        
        if return_attention:
            result['attention_weights'] = {
                'local': getattr(self.local_attention, 'last_attention_weights', None),
                'global': getattr(self.global_attention, 'last_attention_weights', None),
                'fusion': attention_weights
            }
        
        return result


class LocalAttention(nn.Module):
    """
    Local sliding window attention mechanism.
    
    This attention focuses on tokens within a local window around each position,
    providing detailed understanding of nearby context.
    
    Args:
        hidden_size: Hidden dimension size
        num_heads: Number of attention heads
        window_size: Size of the attention window
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        window_size: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Query, Key, Value projections
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.last_attention_weights = None
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of local attention.
        
        Args:
            hidden_states: Input hidden states [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Output hidden states [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Project to Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Create local attention mask
        local_mask = self._create_local_mask(seq_len, self.window_size, device=hidden_states.device)
        
        if attention_mask is not None:
            # Combine with input attention mask
            extended_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # [batch, 1, 1, seq_len]
            extended_mask = extended_mask.expand(batch_size, self.num_heads, seq_len, seq_len)
            local_mask = local_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]
            local_mask = local_mask.expand(batch_size, self.num_heads, seq_len, seq_len)
            combined_mask = local_mask * extended_mask
        else:
            combined_mask = local_mask.unsqueeze(0).unsqueeze(0)
            combined_mask = combined_mask.expand(batch_size, self.num_heads, seq_len, seq_len)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply mask
        scores = scores.masked_fill(combined_mask == 0, float('-inf'))
        
        # Compute attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Store attention weights for visualization
        self.last_attention_weights = attention_weights.detach()
        
        # Apply attention to values
        output = torch.matmul(attention_weights, v)
        
        # Reshape and project output
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        output = self.o_proj(output)
        
        return output
    
    def _create_local_mask(self, seq_len: int, window_size: int, device: torch.device) -> torch.Tensor:
        """
        Create local attention mask.
        
        Args:
            seq_len: Sequence length
            window_size: Window size for local attention
            device: Device to create mask on
            
        Returns:
            Local attention mask [seq_len, seq_len]
        """
        mask = torch.zeros(seq_len, seq_len, device=device)
        
        for i in range(seq_len):
            start = max(0, i - window_size // 2)
            end = min(seq_len, i + window_size // 2 + 1)
            mask[i, start:end] = 1
        
        return mask


class SparseGlobalAttention(nn.Module):
    """
    Sparse global attention mechanism.
    
    This attention mechanism selects a sparse set of important tokens
    to attend to globally, reducing computational complexity while
    maintaining long-range dependencies.
    
    Args:
        hidden_size: Hidden dimension size
        num_heads: Number of attention heads
        sparsity_ratio: Ratio of tokens to select for global attention
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        sparsity_ratio: float = 0.1,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.sparsity_ratio = sparsity_ratio
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Projections
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        
        # Importance scoring for sparsity
        self.importance_scorer = nn.Linear(hidden_size, 1)
        
        self.dropout = nn.Dropout(dropout)
        self.last_attention_weights = None
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of sparse global attention.
        
        Args:
            hidden_states: Input hidden states [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Output hidden states [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Compute importance scores for each token
        importance_scores = self.importance_scorer(hidden_states).squeeze(-1)  # [batch, seq_len]
        
        if attention_mask is not None:
            importance_scores = importance_scores.masked_fill(~attention_mask.bool(), float('-inf'))
        
        # Select top-k important tokens
        num_global = max(1, int(seq_len * self.sparsity_ratio))
        top_scores, top_indices = torch.topk(importance_scores, num_global, dim=-1)
        
        # Create sparse attention mask
        sparse_mask = torch.zeros_like(importance_scores, dtype=torch.bool)
        sparse_mask.scatter_(1, top_indices, True)
        
        # Project to Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Create global attention mask
        global_mask = sparse_mask.unsqueeze(1).unsqueeze(1)  # [batch, 1, 1, seq_len]
        global_mask = global_mask.expand(batch_size, self.num_heads, seq_len, seq_len)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply sparse mask
        scores = scores.masked_fill(~global_mask, float('-inf'))
        
        # Compute attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Store attention weights
        self.last_attention_weights = attention_weights.detach()
        
        # Apply attention to values
        output = torch.matmul(attention_weights, v)
        
        # Reshape and project output
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        output = self.o_proj(output)
        
        return output


class StructuralAttention(nn.Module):
    """
    Graph-based attention mechanism for AST structures.
    
    This attention mechanism uses the structural relationships in the AST
    to guide attention weights, allowing the model to understand code
    structure more effectively.
    
    Args:
        hidden_size: Hidden dimension size
        num_heads: Number of attention heads
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Graph attention projections
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        
        # Edge type embeddings
        self.edge_embedding = nn.Embedding(10, hidden_size)  # 10 edge types
        
        # Position encoding for graph
        self.graph_position_encoding = nn.Parameter(torch.randn(1000, hidden_size))
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(
        self,
        node_embeddings: torch.Tensor,
        edges: Optional[torch.Tensor] = None,
        edge_types: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of structural attention.
        
        Args:
            node_embeddings: AST node embeddings [batch_size, num_nodes, hidden_size]
            edges: Edge connections [batch_size, num_edges, 2]
            edge_types: Edge type IDs [batch_size, num_edges]
            
        Returns:
            Updated node embeddings [batch_size, num_nodes, hidden_size]
        """
        batch_size, num_nodes, hidden_size = node_embeddings.shape
        
        # Add position encoding
        if num_nodes <= self.graph_position_encoding.size(0):
            pos_encoding = self.graph_position_encoding[:num_nodes].unsqueeze(0)
            node_embeddings = node_embeddings + pos_encoding
        
        # Project to Q, K, V
        q = self.q_proj(node_embeddings)
        k = self.k_proj(node_embeddings)
        v = self.v_proj(node_embeddings)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Create structural attention mask based on edges
        if edges is not None:
            structural_mask = self._create_structural_mask(
                edges, num_nodes, device=node_embeddings.device
            )
            structural_mask = structural_mask.unsqueeze(0).unsqueeze(0)
            structural_mask = structural_mask.expand(batch_size, self.num_heads, num_nodes, num_nodes)
            
            # Apply structural bias
            scores = scores + structural_mask
        
        # Compute attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        output = torch.matmul(attention_weights, v)
        
        # Reshape and project output
        output = output.transpose(1, 2).contiguous().view(batch_size, num_nodes, hidden_size)
        output = self.o_proj(output)
        
        # Residual connection and layer norm
        output = self.layer_norm(node_embeddings + output)
        
        return output
    
    def _create_structural_mask(
        self,
        edges: torch.Tensor,
        num_nodes: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Create structural attention mask based on AST edges.
        
        Args:
            edges: Edge connections [batch_size, num_edges, 2]
            num_nodes: Number of nodes
            device: Device to create mask on
            
        Returns:
            Structural mask [num_nodes, num_nodes]
        """
        # Initialize with self-attention
        mask = torch.eye(num_nodes, device=device)
        
        # Add edges (bidirectional)
        if edges.size(0) > 0:
            batch_size, num_edges, _ = edges.shape
            for batch_idx in range(batch_size):
                for edge_idx in range(num_edges):
                    src, dst = edges[batch_idx, edge_idx]
                    if 0 <= src < num_nodes and 0 <= dst < num_nodes:
                        mask[src, dst] = 1
                        mask[dst, src] = 1  # Bidirectional
        
        # Convert to attention bias (log probabilities)
        return torch.log(mask + 1e-9)
