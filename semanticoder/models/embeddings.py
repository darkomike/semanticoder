"""
Embedding layers for different modalities in code representation.

This module provides specialized embedding layers for:
- AST nodes and structure
- Type information
- Positional encoding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class ASTEmbedding(nn.Module):
    """
    Embedding layer for AST nodes and structural information.
    
    This layer embeds AST node types and their structural relationships,
    creating representations that capture the hierarchical nature of code.
    
    Args:
        vocab_size: Size of AST node type vocabulary
        embedding_size: Dimension of node embeddings
        hidden_size: Hidden dimension for output
        max_depth: Maximum depth for depth encoding
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 256,
        hidden_size: int = 512,
        max_depth: int = 50
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.max_depth = max_depth
        
        # Node type embeddings
        self.node_embeddings = nn.Embedding(vocab_size, embedding_size)
        
        # Depth embeddings for hierarchical structure
        self.depth_embeddings = nn.Embedding(max_depth, embedding_size)
        
        # Parent-child relationship embeddings
        self.relation_embeddings = nn.Embedding(10, embedding_size)  # 10 relation types
        
        # Projection to hidden size
        self.projection = nn.Linear(embedding_size * 3, hidden_size)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
    def forward(
        self,
        node_types: torch.Tensor,
        edges: Optional[torch.Tensor] = None,
        depths: Optional[torch.Tensor] = None,
        relations: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of AST embedding.
        
        Args:
            node_types: AST node type IDs [batch_size, num_nodes]
            edges: Edge connections [batch_size, num_edges, 2]
            depths: Node depths in AST [batch_size, num_nodes]
            relations: Relation types [batch_size, num_edges]
            
        Returns:
            AST embeddings [batch_size, num_nodes, hidden_size]
        """
        batch_size, num_nodes = node_types.shape
        device = node_types.device
        
        # Node type embeddings
        node_emb = self.node_embeddings(node_types)  # [batch, num_nodes, emb_size]
        
        # Depth embeddings
        if depths is None:
            depths = torch.zeros_like(node_types)
        depth_emb = self.depth_embeddings(depths.clamp(0, self.max_depth - 1))
        
        # Relation embeddings (aggregate for each node)
        if edges is not None and relations is not None:
            relation_emb = self._aggregate_relations(
                edges, relations, num_nodes, device
            )
        else:
            relation_emb = torch.zeros(
                batch_size, num_nodes, self.embedding_size,
                device=device, dtype=node_emb.dtype
            )
        
        # Combine embeddings
        combined = torch.cat([node_emb, depth_emb, relation_emb], dim=-1)
        
        # Project to hidden size
        output = self.projection(combined)
        output = self.layer_norm(output)
        output = self.dropout(output)
        
        return output
    
    def _aggregate_relations(
        self,
        edges: torch.Tensor,
        relations: torch.Tensor,
        num_nodes: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Aggregate relation embeddings for each node.
        
        Args:
            edges: Edge connections [batch_size, num_edges, 2]
            relations: Relation types [batch_size, num_edges]
            num_nodes: Number of nodes
            device: Device
            
        Returns:
            Aggregated relation embeddings [batch_size, num_nodes, embedding_size]
        """
        batch_size, num_edges, _ = edges.shape
        
        # Get relation embeddings
        rel_emb = self.relation_embeddings(relations)  # [batch, num_edges, emb_size]
        
        # Initialize output
        output = torch.zeros(
            batch_size, num_nodes, self.embedding_size,
            device=device, dtype=rel_emb.dtype
        )
        
        # Aggregate relations for each node
        for batch_idx in range(batch_size):
            for edge_idx in range(num_edges):
                src, dst = edges[batch_idx, edge_idx]
                if 0 <= src < num_nodes:
                    output[batch_idx, src] += rel_emb[batch_idx, edge_idx]
                if 0 <= dst < num_nodes:
                    output[batch_idx, dst] += rel_emb[batch_idx, edge_idx]
        
        return output


class TypeEmbedding(nn.Module):
    """
    Embedding layer for type information.
    
    This layer embeds type annotations and inferred types,
    providing semantic type information for the model.
    
    Args:
        vocab_size: Size of type vocabulary
        embedding_size: Dimension of type embeddings
        hidden_size: Hidden dimension for output
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 128,
        hidden_size: int = 512
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        
        # Type embeddings
        self.type_embeddings = nn.Embedding(vocab_size, embedding_size)
        
        # Type hierarchy embeddings (for inheritance)
        self.hierarchy_embeddings = nn.Embedding(vocab_size, embedding_size)
        
        # Primitive vs. complex type embeddings
        self.category_embeddings = nn.Embedding(5, embedding_size)  # primitive, object, function, array, union
        
        # Projection to hidden size
        self.projection = nn.Linear(embedding_size * 3, hidden_size)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
    def forward(
        self,
        type_ids: torch.Tensor,
        hierarchy_ids: Optional[torch.Tensor] = None,
        categories: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of type embedding.
        
        Args:
            type_ids: Type IDs [batch_size, seq_len]
            hierarchy_ids: Type hierarchy IDs [batch_size, seq_len]
            categories: Type categories [batch_size, seq_len]
            
        Returns:
            Type embeddings [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len = type_ids.shape
        device = type_ids.device
        
        # Type embeddings
        type_emb = self.type_embeddings(type_ids)
        
        # Hierarchy embeddings
        if hierarchy_ids is None:
            hierarchy_ids = torch.zeros_like(type_ids)
        hierarchy_emb = self.hierarchy_embeddings(hierarchy_ids)
        
        # Category embeddings
        if categories is None:
            categories = torch.zeros_like(type_ids)
        category_emb = self.category_embeddings(categories)
        
        # Combine embeddings
        combined = torch.cat([type_emb, hierarchy_emb, category_emb], dim=-1)
        
        # Project to hidden size
        output = self.projection(combined)
        output = self.layer_norm(output)
        output = self.dropout(output)
        
        return output


class PositionalEmbedding(nn.Module):
    """
    Positional embedding layer with support for both absolute and relative positions.
    
    This layer provides positional information for sequences, supporting
    both standard sinusoidal embeddings and learned position embeddings.
    
    Args:
        max_length: Maximum sequence length
        hidden_size: Hidden dimension
        embedding_type: Type of positional embedding ('sinusoidal' or 'learned')
    """
    
    def __init__(
        self,
        max_length: int = 512,
        hidden_size: int = 512,
        embedding_type: str = "sinusoidal"
    ):
        super().__init__()
        self.max_length = max_length
        self.hidden_size = hidden_size
        self.embedding_type = embedding_type
        
        if embedding_type == "learned":
            self.position_embeddings = nn.Embedding(max_length, hidden_size)
        elif embedding_type == "sinusoidal":
            self.register_buffer(
                "position_embeddings",
                self._create_sinusoidal_embeddings(max_length, hidden_size)
            )
        else:
            raise ValueError(f"Unknown embedding type: {embedding_type}")
        
        # Relative position embeddings for local context
        self.relative_position_embeddings = nn.Embedding(
            2 * max_length - 1, hidden_size
        )
        
        self.dropout = nn.Dropout(0.1)
        
    def forward(
        self,
        position_ids: torch.Tensor,
        use_relative: bool = False
    ) -> torch.Tensor:
        """
        Forward pass of positional embedding.
        
        Args:
            position_ids: Position IDs [batch_size, seq_len]
            use_relative: Whether to use relative positional embeddings
            
        Returns:
            Positional embeddings [batch_size, seq_len, hidden_size]
        """
        if self.embedding_type == "learned":
            pos_emb = self.position_embeddings(position_ids)
        else:
            # Sinusoidal embeddings
            batch_size, seq_len = position_ids.shape
            pos_emb = self.position_embeddings[position_ids]
        
        if use_relative:
            # Add relative position information
            relative_pos = self._compute_relative_positions(position_ids)
            relative_emb = self.relative_position_embeddings(relative_pos)
            pos_emb = pos_emb + relative_emb
        
        return self.dropout(pos_emb)
    
    def _create_sinusoidal_embeddings(
        self,
        max_length: int,
        hidden_size: int
    ) -> torch.Tensor:
        """
        Create sinusoidal positional embeddings.
        
        Args:
            max_length: Maximum sequence length
            hidden_size: Hidden dimension
            
        Returns:
            Sinusoidal embeddings [max_length, hidden_size]
        """
        position = torch.arange(max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_size, 2, dtype=torch.float) *
            -(math.log(10000.0) / hidden_size)
        )
        
        embeddings = torch.zeros(max_length, hidden_size)
        embeddings[:, 0::2] = torch.sin(position * div_term)
        embeddings[:, 1::2] = torch.cos(position * div_term)
        
        return embeddings
    
    def _compute_relative_positions(self, position_ids: torch.Tensor) -> torch.Tensor:
        """
        Compute relative positions between tokens.
        
        Args:
            position_ids: Position IDs [batch_size, seq_len]
            
        Returns:
            Relative position IDs [batch_size, seq_len]
        """
        batch_size, seq_len = position_ids.shape
        
        # Compute relative distances (simplified version)
        relative_positions = torch.zeros_like(position_ids)
        
        for i in range(seq_len):
            if i > 0:
                relative_positions[:, i] = position_ids[:, i] - position_ids[:, i-1]
        
        # Clip to valid range
        relative_positions = torch.clamp(
            relative_positions + self.max_length - 1,
            0, 2 * self.max_length - 2
        )
        
        return relative_positions


class ScopeEmbedding(nn.Module):
    """
    Embedding layer for variable scope information.
    
    This layer embeds scope information to help the model understand
    variable visibility and lifetime in the code.
    
    Args:
        max_scopes: Maximum number of nested scopes
        hidden_size: Hidden dimension
    """
    
    def __init__(self, max_scopes: int = 20, hidden_size: int = 512):
        super().__init__()
        self.max_scopes = max_scopes
        self.hidden_size = hidden_size
        
        # Scope level embeddings
        self.scope_embeddings = nn.Embedding(max_scopes, hidden_size)
        
        # Scope type embeddings (function, block, class, etc.)
        self.scope_type_embeddings = nn.Embedding(10, hidden_size)
        
        # Combination layer
        self.combination = nn.Linear(hidden_size * 2, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(
        self,
        scope_levels: torch.Tensor,
        scope_types: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of scope embedding.
        
        Args:
            scope_levels: Scope nesting levels [batch_size, seq_len]
            scope_types: Scope types [batch_size, seq_len]
            
        Returns:
            Scope embeddings [batch_size, seq_len, hidden_size]
        """
        # Clamp scope levels to valid range
        scope_levels = torch.clamp(scope_levels, 0, self.max_scopes - 1)
        
        # Scope level embeddings
        level_emb = self.scope_embeddings(scope_levels)
        
        # Scope type embeddings
        if scope_types is None:
            scope_types = torch.zeros_like(scope_levels)
        type_emb = self.scope_type_embeddings(scope_types)
        
        # Combine embeddings
        combined = torch.cat([level_emb, type_emb], dim=-1)
        output = self.combination(combined)
        output = self.layer_norm(output)
        
        return output
