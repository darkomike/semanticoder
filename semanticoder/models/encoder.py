"""
Multi-modal encoder for combining code, AST, and type information.

This module implements the core encoder that fuses different modalities
of code representation into a unified semantic embedding space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
import math

from ..config import ModelConfig
from .attention import HierarchicalAttention, LocalAttention, StructuralAttention
from .embeddings import ASTEmbedding, TypeEmbedding, PositionalEmbedding
from .fusion import MultiModalFusion


class MultiModalEncoder(nn.Module):
    """
    Multi-modal encoder that combines code tokens, AST structure, and type information.
    
    This encoder implements a hybrid transformer-AST architecture that processes
    multiple representations of code simultaneously and fuses them using attention
    mechanisms.
    
    Args:
        base_model: Pre-trained transformer model (e.g., CodeT5+)
        config: Model configuration
    """
    
    def __init__(self, base_model: nn.Module, config: ModelConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.encoder_hidden_size
        
        # Base transformer encoder
        self.base_model = base_model
        self.base_hidden_size = base_model.config.hidden_size
        
        # Projection layer to match dimensions
        if self.base_hidden_size != self.hidden_size:
            self.projection = nn.Linear(self.base_hidden_size, self.hidden_size)
        else:
            self.projection = nn.Identity()
        
        # Multi-modal embeddings
        self.ast_embedding = ASTEmbedding(
            vocab_size=1000,  # AST node types
            embedding_size=config.ast_embedding_size,
            hidden_size=self.hidden_size
        )
        
        self.type_embedding = TypeEmbedding(
            vocab_size=500,  # Type vocabulary
            embedding_size=config.type_embedding_size, 
            hidden_size=self.hidden_size
        )
        
        self.positional_embedding = PositionalEmbedding(
            max_length=config.max_length,
            hidden_size=self.hidden_size
        )
        
        # Multi-modal fusion
        self.fusion = MultiModalFusion(
            hidden_size=self.hidden_size,
            method=config.fusion_method,
            num_modalities=3  # code, AST, type
        )
        
        # Hierarchical attention layers
        self.attention_layers = nn.ModuleList([
            HierarchicalAttention(
                hidden_size=self.hidden_size,
                num_heads=config.encoder_attention_heads,
                local_window=config.local_attention_window,
                dropout=config.dropout_rate
            )
            for _ in range(config.encoder_layers)
        ])
        
        # Structural attention for AST
        self.structural_attention = StructuralAttention(
            hidden_size=self.hidden_size,
            num_heads=config.structural_attention_heads,
            dropout=config.dropout_rate
        )
        
        # Layer normalization and dropout
        self.layer_norm = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout_rate)
        
        # Output projection
        self.output_projection = nn.Linear(self.hidden_size, self.hidden_size)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ast_nodes: Optional[torch.Tensor] = None,
        ast_edges: Optional[torch.Tensor] = None,
        type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the multi-modal encoder.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            ast_nodes: AST node types [batch_size, num_nodes]
            ast_edges: AST edge connections [batch_size, num_edges, 2]
            type_ids: Type information [batch_size, seq_len]
            position_ids: Position IDs [batch_size, seq_len]
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary containing encoded representations and optionally attention weights
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # 1. Code token encoding using base model
        base_outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            output_attentions=return_attention
        )
        
        code_embeddings = base_outputs.last_hidden_state  # [batch_size, seq_len, base_hidden_size]
        code_embeddings = self.projection(code_embeddings)  # [batch_size, seq_len, hidden_size]
        
        # 2. AST structure encoding
        ast_embeddings = None
        if ast_nodes is not None:
            ast_embeddings = self.ast_embedding(ast_nodes, ast_edges)  # [batch_size, num_nodes, hidden_size]
            
            # Apply structural attention to AST
            ast_embeddings = self.structural_attention(
                ast_embeddings,
                edges=ast_edges
            )
        
        # 3. Type information encoding
        type_embeddings = None
        if type_ids is not None:
            type_embeddings = self.type_embedding(type_ids)  # [batch_size, seq_len, hidden_size]
        
        # 4. Positional encoding
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        
        pos_embeddings = self.positional_embedding(position_ids)  # [batch_size, seq_len, hidden_size]
        
        # 5. Multi-modal fusion
        modalities = [code_embeddings + pos_embeddings]
        
        if type_embeddings is not None:
            modalities.append(type_embeddings)
        
        if ast_embeddings is not None:
            # Align AST embeddings with sequence length
            if ast_embeddings.size(1) != seq_len:
                # Use adaptive pooling or padding to match sequence length
                ast_embeddings = self._align_ast_embeddings(ast_embeddings, seq_len)
            modalities.append(ast_embeddings)
        
        # Fuse modalities
        fused_embeddings = self.fusion(modalities, attention_mask)  # [batch_size, seq_len, hidden_size]
        
        # 6. Apply hierarchical attention layers
        hidden_states = fused_embeddings
        all_attention_weights = []
        
        for layer in self.attention_layers:
            layer_outputs = layer(
                hidden_states,
                attention_mask=attention_mask,
                return_attention=return_attention
            )
            hidden_states = layer_outputs['hidden_states']
            
            if return_attention:
                all_attention_weights.append(layer_outputs['attention_weights'])
        
        # 7. Final processing
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)
        output_embeddings = self.output_projection(hidden_states)
        
        # Prepare outputs
        outputs = {
            'last_hidden_state': output_embeddings,
            'hidden_states': hidden_states,
            'code_embeddings': code_embeddings,
        }
        
        if ast_embeddings is not None:
            outputs['ast_embeddings'] = ast_embeddings
        
        if type_embeddings is not None:
            outputs['type_embeddings'] = type_embeddings
        
        if return_attention:
            outputs['attention_weights'] = all_attention_weights
            if hasattr(base_outputs, 'attentions'):
                outputs['base_attention_weights'] = base_outputs.attentions
        
        return outputs
    
    def _align_ast_embeddings(self, ast_embeddings: torch.Tensor, target_length: int) -> torch.Tensor:
        """
        Align AST embeddings with target sequence length.
        
        Args:
            ast_embeddings: AST embeddings [batch_size, num_nodes, hidden_size]
            target_length: Target sequence length
            
        Returns:
            Aligned embeddings [batch_size, target_length, hidden_size]
        """
        batch_size, num_nodes, hidden_size = ast_embeddings.shape
        
        if num_nodes == target_length:
            return ast_embeddings
        elif num_nodes < target_length:
            # Pad with zeros
            padding = torch.zeros(
                batch_size, target_length - num_nodes, hidden_size,
                device=ast_embeddings.device, dtype=ast_embeddings.dtype
            )
            return torch.cat([ast_embeddings, padding], dim=1)
        else:
            # Use adaptive average pooling
            ast_embeddings = ast_embeddings.transpose(1, 2)  # [batch_size, hidden_size, num_nodes]
            pooled = F.adaptive_avg_pool1d(ast_embeddings, target_length)
            return pooled.transpose(1, 2)  # [batch_size, target_length, hidden_size]
    
    def get_attention_weights(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Get attention weights for visualization and analysis.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            **kwargs: Additional arguments
            
        Returns:
            Dictionary of attention weights from different layers
        """
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_attention=True,
                **kwargs
            )
        
        return {
            'hierarchical_attention': outputs.get('attention_weights', []),
            'base_attention': outputs.get('base_attention_weights', []),
            'structural_attention': getattr(self.structural_attention, 'last_attention_weights', None)
        }
    
    def encode_code_only(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode only code tokens without AST or type information.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            
        Returns:
            Code embeddings
        """
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            ast_nodes=None,
            type_ids=None
        )
        return outputs['last_hidden_state']
    
    def get_contextual_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_positions: List[int],
        **kwargs
    ) -> torch.Tensor:
        """
        Get contextual embeddings for specific token positions.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            target_positions: List of positions to extract embeddings for
            **kwargs: Additional arguments
            
        Returns:
            Contextual embeddings for target positions
        """
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        
        hidden_states = outputs['last_hidden_state']  # [batch_size, seq_len, hidden_size]
        
        # Extract embeddings for target positions
        batch_size = hidden_states.size(0)
        target_embeddings = []
        
        for batch_idx in range(batch_size):
            batch_embeddings = []
            for pos in target_positions:
                if pos < hidden_states.size(1):
                    batch_embeddings.append(hidden_states[batch_idx, pos])
                else:
                    # Pad with zeros if position is out of bounds
                    batch_embeddings.append(torch.zeros_like(hidden_states[batch_idx, 0]))
            target_embeddings.append(torch.stack(batch_embeddings))
        
        return torch.stack(target_embeddings)  # [batch_size, num_positions, hidden_size]


class CodeContextEncoder(nn.Module):
    """
    Specialized encoder for extracting code context around mutation targets.
    
    This encoder focuses on understanding the local and global context
    around potential mutation locations.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.encoder_hidden_size
        
        # Local context encoder
        self.local_encoder = LocalAttention(
            hidden_size=self.hidden_size,
            num_heads=config.encoder_attention_heads,
            window_size=config.local_attention_window,
            dropout=config.dropout_rate
        )
        
        # Global context encoder
        self.global_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.hidden_size,
                nhead=config.encoder_attention_heads,
                dim_feedforward=config.intermediate_size,
                dropout=config.dropout_rate,
                batch_first=True
            ),
            num_layers=2
        )
        
        # Context fusion
        self.context_fusion = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=config.encoder_attention_heads,
            dropout=config.dropout_rate,
            batch_first=True
        )
        
        # Output projection
        self.output_projection = nn.Linear(self.hidden_size, self.hidden_size)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        
    def forward(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        target_positions: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode context around target positions.
        
        Args:
            embeddings: Input embeddings [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]
            target_positions: Target positions [batch_size, num_targets]
            
        Returns:
            Context-aware embeddings [batch_size, num_targets, hidden_size]
        """
        # Local context encoding
        local_context = self.local_encoder(embeddings, attention_mask)
        
        # Global context encoding
        global_context = self.global_encoder(embeddings, src_key_padding_mask=~attention_mask.bool())
        
        # Extract target position embeddings
        batch_size, num_targets = target_positions.shape
        target_embeddings = []
        
        for batch_idx in range(batch_size):
            batch_targets = []
            for target_idx in range(num_targets):
                pos = target_positions[batch_idx, target_idx].item()
                if pos >= 0 and pos < embeddings.size(1):
                    local_emb = local_context[batch_idx, pos]
                    global_emb = global_context[batch_idx, pos]
                    batch_targets.append(torch.stack([local_emb, global_emb]))
                else:
                    # Padding for invalid positions
                    zero_emb = torch.zeros_like(local_context[batch_idx, 0])
                    batch_targets.append(torch.stack([zero_emb, zero_emb]))
            target_embeddings.append(torch.stack(batch_targets))
        
        target_embeddings = torch.stack(target_embeddings)  # [batch_size, num_targets, 2, hidden_size]
        
        # Fuse local and global context
        local_global = target_embeddings.view(batch_size * num_targets, 2, self.hidden_size)
        fused_context, _ = self.context_fusion(
            local_global[:, 0:1],  # Query: local context
            local_global,          # Key, Value: both local and global
            local_global
        )
        
        fused_context = fused_context.view(batch_size, num_targets, self.hidden_size)
        
        # Output projection
        output = self.output_projection(fused_context)
        output = self.layer_norm(output)
        
        return output
