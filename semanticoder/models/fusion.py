"""
Multi-modal fusion mechanisms for combining different code representations.

This module provides fusion strategies for combining:
- Code token embeddings
- AST structural embeddings  
- Type information embeddings
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional
import math


class MultiModalFusion(nn.Module):
    """
    Multi-modal fusion layer for combining different code representations.
    
    This layer implements various fusion strategies to combine embeddings
    from different modalities (code, AST, type) into a unified representation.
    
    Args:
        hidden_size: Hidden dimension size
        method: Fusion method ('attention', 'concat', 'gated', 'weighted')
        num_modalities: Number of input modalities
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        hidden_size: int,
        method: str = "attention",
        num_modalities: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.method = method
        self.num_modalities = num_modalities
        
        if method == "attention":
            self.fusion = AttentionFusion(hidden_size, num_modalities, dropout)
        elif method == "concat":
            self.fusion = ConcatenationFusion(hidden_size, num_modalities, dropout)
        elif method == "gated":
            self.fusion = GatedFusion(hidden_size, num_modalities, dropout)
        elif method == "weighted":
            self.fusion = WeightedFusion(hidden_size, num_modalities, dropout)
        else:
            raise ValueError(f"Unknown fusion method: {method}")
    
    def forward(
        self,
        modalities: List[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of multi-modal fusion.
        
        Args:
            modalities: List of modality embeddings [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Fused embeddings [batch_size, seq_len, hidden_size]
        """
        return self.fusion(modalities, attention_mask)


class AttentionFusion(nn.Module):
    """
    Attention-based fusion mechanism.
    
    Uses cross-attention to dynamically weight and combine
    different modalities based on their relevance.
    """
    
    def __init__(self, hidden_size: int, num_modalities: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_modalities = num_modalities
        
        # Cross-attention for each modality pair
        self.cross_attentions = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
            for _ in range(num_modalities)
        ])
        
        # Final fusion attention
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Output projection
        self.output_projection = nn.Linear(hidden_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        modalities: List[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of attention fusion.
        
        Args:
            modalities: List of modality embeddings
            attention_mask: Attention mask
            
        Returns:
            Fused embeddings
        """
        if len(modalities) == 0:
            raise ValueError("At least one modality is required")
        
        if len(modalities) == 1:
            return modalities[0]
        
        # Pad modalities to same length if needed
        modalities = self._pad_modalities(modalities)
        
        # Cross-attention between modalities
        attended_modalities = []
        for i, modality in enumerate(modalities):
            # Use other modalities as context
            context = torch.cat([m for j, m in enumerate(modalities) if j != i], dim=1)
            
            attended, _ = self.cross_attentions[i](
                query=modality,
                key=context,
                value=context,
                key_padding_mask=None if attention_mask is None else ~attention_mask.bool()
            )
            attended_modalities.append(attended)
        
        # Stack and apply final fusion attention
        stacked = torch.stack(attended_modalities, dim=2)  # [batch, seq, num_mod, hidden]
        batch_size, seq_len, num_mod, hidden_size = stacked.shape
        
        # Reshape for attention
        reshaped = stacked.view(batch_size * seq_len, num_mod, hidden_size)
        
        # Apply fusion attention
        fused, _ = self.fusion_attention(
            reshaped[:, 0:1],  # Query: first modality
            reshaped,          # Key, Value: all modalities
            reshaped
        )
        
        # Reshape back
        fused = fused.view(batch_size, seq_len, hidden_size)
        
        # Output projection
        output = self.output_projection(fused)
        output = self.layer_norm(output)
        output = self.dropout(output)
        
        return output
    
    def _pad_modalities(self, modalities: List[torch.Tensor]) -> List[torch.Tensor]:
        """Pad modalities to the same sequence length."""
        max_len = max(m.size(1) for m in modalities)
        padded = []
        
        for modality in modalities:
            if modality.size(1) < max_len:
                padding = torch.zeros(
                    modality.size(0), max_len - modality.size(1), modality.size(2),
                    device=modality.device, dtype=modality.dtype
                )
                padded.append(torch.cat([modality, padding], dim=1))
            else:
                padded.append(modality)
        
        return padded


class ConcatenationFusion(nn.Module):
    """
    Concatenation-based fusion mechanism.
    
    Simply concatenates all modalities and applies a projection layer.
    """
    
    def __init__(self, hidden_size: int, num_modalities: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_modalities = num_modalities
        
        # Projection from concatenated size to hidden size
        self.projection = nn.Linear(hidden_size * num_modalities, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        modalities: List[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of concatenation fusion.
        
        Args:
            modalities: List of modality embeddings
            attention_mask: Attention mask (unused)
            
        Returns:
            Fused embeddings
        """
        if len(modalities) == 0:
            raise ValueError("At least one modality is required")
        
        if len(modalities) == 1:
            return modalities[0]
        
        # Pad modalities to same length
        modalities = self._pad_modalities(modalities)
        
        # Concatenate along feature dimension
        concatenated = torch.cat(modalities, dim=-1)
        
        # Project to original hidden size
        output = self.projection(concatenated)
        output = self.layer_norm(output)
        output = self.dropout(output)
        
        return output
    
    def _pad_modalities(self, modalities: List[torch.Tensor]) -> List[torch.Tensor]:
        """Pad modalities to the same sequence length."""
        max_len = max(m.size(1) for m in modalities)
        padded = []
        
        for modality in modalities:
            if modality.size(1) < max_len:
                padding = torch.zeros(
                    modality.size(0), max_len - modality.size(1), modality.size(2),
                    device=modality.device, dtype=modality.dtype
                )
                padded.append(torch.cat([modality, padding], dim=1))
            else:
                padded.append(modality)
        
        return padded


class GatedFusion(nn.Module):
    """
    Gated fusion mechanism.
    
    Uses gating mechanisms to dynamically control the contribution
    of each modality to the final representation.
    """
    
    def __init__(self, hidden_size: int, num_modalities: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_modalities = num_modalities
        
        # Gating networks for each modality
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, hidden_size),
                nn.Sigmoid()
            )
            for _ in range(num_modalities)
        ])
        
        # Global gate for modality selection
        self.global_gate = nn.Sequential(
            nn.Linear(hidden_size * num_modalities, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, num_modalities),
            nn.Softmax(dim=-1)
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        modalities: List[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of gated fusion.
        
        Args:
            modalities: List of modality embeddings
            attention_mask: Attention mask (unused)
            
        Returns:
            Fused embeddings
        """
        if len(modalities) == 0:
            raise ValueError("At least one modality is required")
        
        if len(modalities) == 1:
            return modalities[0]
        
        # Pad modalities to same length
        modalities = self._pad_modalities(modalities)
        
        # Apply individual gates
        gated_modalities = []
        for i, modality in enumerate(modalities):
            gate = self.gates[i](modality)
            gated = modality * gate
            gated_modalities.append(gated)
        
        # Apply global gate
        concatenated = torch.cat(gated_modalities, dim=-1)
        global_weights = self.global_gate(concatenated).unsqueeze(-1)  # [batch, seq, num_mod, 1]
        
        # Weighted combination
        stacked = torch.stack(gated_modalities, dim=2)  # [batch, seq, num_mod, hidden]
        weighted = stacked * global_weights
        output = torch.sum(weighted, dim=2)  # [batch, seq, hidden]
        
        # Layer norm and dropout
        output = self.layer_norm(output)
        output = self.dropout(output)
        
        return output
    
    def _pad_modalities(self, modalities: List[torch.Tensor]) -> List[torch.Tensor]:
        """Pad modalities to the same sequence length."""
        max_len = max(m.size(1) for m in modalities)
        padded = []
        
        for modality in modalities:
            if modality.size(1) < max_len:
                padding = torch.zeros(
                    modality.size(0), max_len - modality.size(1), modality.size(2),
                    device=modality.device, dtype=modality.dtype
                )
                padded.append(torch.cat([modality, padding], dim=1))
            else:
                padded.append(modality)
        
        return padded


class WeightedFusion(nn.Module):
    """
    Learnable weighted fusion mechanism.
    
    Learns fixed weights for combining different modalities.
    """
    
    def __init__(self, hidden_size: int, num_modalities: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_modalities = num_modalities
        
        # Learnable weights for each modality
        self.modality_weights = nn.Parameter(torch.ones(num_modalities) / num_modalities)
        
        # Optional projection layers for each modality
        self.projections = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size)
            for _ in range(num_modalities)
        ])
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        modalities: List[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of weighted fusion.
        
        Args:
            modalities: List of modality embeddings
            attention_mask: Attention mask (unused)
            
        Returns:
            Fused embeddings
        """
        if len(modalities) == 0:
            raise ValueError("At least one modality is required")
        
        if len(modalities) == 1:
            return modalities[0]
        
        # Pad modalities to same length
        modalities = self._pad_modalities(modalities)
        
        # Apply projections
        projected = []
        for i, modality in enumerate(modalities):
            projected.append(self.projections[i](modality))
        
        # Apply learned weights
        weights = F.softmax(self.modality_weights[:len(modalities)], dim=0)
        
        # Weighted combination
        output = torch.zeros_like(projected[0])
        for i, modality in enumerate(projected):
            output += weights[i] * modality
        
        # Layer norm and dropout
        output = self.layer_norm(output)
        output = self.dropout(output)
        
        return output
    
    def _pad_modalities(self, modalities: List[torch.Tensor]) -> List[torch.Tensor]:
        """Pad modalities to the same sequence length."""
        max_len = max(m.size(1) for m in modalities)
        padded = []
        
        for modality in modalities:
            if modality.size(1) < max_len:
                padding = torch.zeros(
                    modality.size(0), max_len - modality.size(1), modality.size(2),
                    device=modality.device, dtype=modality.dtype
                )
                padded.append(torch.cat([modality, padding], dim=1))
            else:
                padded.append(modality)
        
        return padded


class AdaptiveFusion(nn.Module):
    """
    Adaptive fusion mechanism that selects fusion strategy dynamically.
    
    This fusion layer can adaptively choose between different fusion
    strategies based on the input characteristics.
    """
    
    def __init__(self, hidden_size: int, num_modalities: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_modalities = num_modalities
        
        # Different fusion strategies
        self.attention_fusion = AttentionFusion(hidden_size, num_modalities, dropout)
        self.gated_fusion = GatedFusion(hidden_size, num_modalities, dropout)
        self.weighted_fusion = WeightedFusion(hidden_size, num_modalities, dropout)
        
        # Strategy selection network
        self.strategy_selector = nn.Sequential(
            nn.Linear(hidden_size * num_modalities, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 3),  # 3 strategies
            nn.Softmax(dim=-1)
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(
        self,
        modalities: List[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of adaptive fusion.
        
        Args:
            modalities: List of modality embeddings
            attention_mask: Attention mask
            
        Returns:
            Fused embeddings
        """
        if len(modalities) == 0:
            raise ValueError("At least one modality is required")
        
        if len(modalities) == 1:
            return modalities[0]
        
        # Pad modalities to same length
        modalities = self._pad_modalities(modalities)
        
        # Compute strategy selection weights
        concatenated = torch.cat(modalities, dim=-1)
        pooled = torch.mean(concatenated, dim=1)  # [batch, hidden*num_mod]
        strategy_weights = self.strategy_selector(pooled)  # [batch, 3]
        
        # Apply different fusion strategies
        attention_output = self.attention_fusion(modalities, attention_mask)
        gated_output = self.gated_fusion(modalities, attention_mask)
        weighted_output = self.weighted_fusion(modalities, attention_mask)
        
        # Combine outputs based on strategy weights
        outputs = torch.stack([attention_output, gated_output, weighted_output], dim=2)
        strategy_weights = strategy_weights.unsqueeze(1).unsqueeze(-1)  # [batch, 1, 3, 1]
        
        output = torch.sum(outputs * strategy_weights, dim=2)
        output = self.layer_norm(output)
        
        return output
    
    def _pad_modalities(self, modalities: List[torch.Tensor]) -> List[torch.Tensor]:
        """Pad modalities to the same sequence length."""
        max_len = max(m.size(1) for m in modalities)
        padded = []
        
        for modality in modalities:
            if modality.size(1) < max_len:
                padding = torch.zeros(
                    modality.size(0), max_len - modality.size(1), modality.size(2),
                    device=modality.device, dtype=modality.dtype
                )
                padded.append(torch.cat([modality, padding], dim=1))
            else:
                padded.append(modality)
        
        return padded
