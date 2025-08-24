"""
Neural model implementations for SemantiCoder framework.

This module contains all neural network components including:
- MultiModalEncoder: Combines code, AST, and type information
- SemanticConstraintLayer: Ensures semantic consistency
- MutationGenerator: Neural model for generating mutations
- HierarchicalAttention: Multi-level attention mechanisms
"""

from .encoder import MultiModalEncoder
from .constraint import SemanticConstraintLayer
from .generator import MutationGenerator
from .attention import HierarchicalAttention, LocalAttention, StructuralAttention
from .embeddings import ASTEmbedding, TypeEmbedding, PositionalEmbedding
from .fusion import MultiModalFusion, AttentionFusion, GatedFusion

__all__ = [
    "MultiModalEncoder",
    "SemanticConstraintLayer", 
    "MutationGenerator",
    "HierarchicalAttention",
    "LocalAttention",
    "StructuralAttention",
    "ASTEmbedding",
    "TypeEmbedding",
    "PositionalEmbedding",
    "MultiModalFusion",
    "AttentionFusion",
    "GatedFusion",
]
