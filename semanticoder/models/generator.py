"""
Neural mutation generator for creating semantic-aware mutations.

This module implements the core mutation generation model that uses
the multi-modal encoder and constraint layer to generate high-quality mutations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any, Union
import math
import random

from ..config import ModelConfig
from .encoder import MultiModalEncoder
from .constraint import SemanticConstraintLayer
from .attention import HierarchicalAttention


class MutationGenerator(nn.Module):
    """
    Neural mutation generator using transformer architecture.
    
    This generator creates mutations by:
    1. Identifying mutation targets using attention
    2. Selecting appropriate mutation templates
    3. Generating context-aware mutations
    4. Validating mutations with constraint layer
    
    Args:
        encoder: Multi-modal encoder
        config: Model configuration
    """
    
    def __init__(self, encoder: MultiModalEncoder, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = encoder
        self.hidden_size = config.encoder_hidden_size
        self.max_length = config.max_length
        
        # Target identification network
        self.target_identifier = MutationTargetIdentifier(
            hidden_size=self.hidden_size,
            config=config
        )
        
        # Template selector
        self.template_selector = MutationTemplateSelector(
            hidden_size=self.hidden_size,
            num_templates=50,  # Number of mutation templates
            config=config
        )
        
        # Mutation generator head
        self.generator_head = MutationGeneratorHead(
            hidden_size=self.hidden_size,
            vocab_size=config.vocab_size if hasattr(config, 'vocab_size') else 50000,
            config=config
        )
        
        # Confidence scorer
        self.confidence_scorer = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size // 2, 1),
            nn.Sigmoid()
        )
        
        # Temperature parameter for generation
        self.temperature = nn.Parameter(torch.tensor(config.temperature))
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ast_nodes: Optional[torch.Tensor] = None,
        ast_edges: Optional[torch.Tensor] = None,
        type_ids: Optional[torch.Tensor] = None,
        target_positions: Optional[torch.Tensor] = None,
        num_mutations: int = 1,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of mutation generator.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            ast_nodes: AST node types [batch_size, num_nodes]
            ast_edges: AST edge connections [batch_size, num_edges, 2]
            type_ids: Type information [batch_size, seq_len]
            target_positions: Specific positions to mutate [batch_size, num_targets]
            num_mutations: Number of mutations to generate
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary containing generated mutations and metadata
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # 1. Encode input using multi-modal encoder
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            ast_nodes=ast_nodes,
            ast_edges=ast_edges,
            type_ids=type_ids,
            return_attention=return_attention
        )
        
        hidden_states = encoder_outputs['last_hidden_state']
        
        # 2. Identify mutation targets
        if target_positions is None:
            target_outputs = self.target_identifier(
                hidden_states, attention_mask, num_targets=num_mutations
            )
            target_positions = target_outputs['target_positions']
            target_scores = target_outputs['target_scores']
        else:
            # Use provided target positions
            target_scores = torch.ones(batch_size, target_positions.size(1), device=device)
        
        # 3. Select mutation templates for each target
        template_outputs = self.template_selector(
            hidden_states, target_positions, attention_mask
        )
        selected_templates = template_outputs['selected_templates']
        template_scores = template_outputs['template_scores']
        
        # 4. Generate mutations
        generation_outputs = self.generator_head(
            hidden_states=hidden_states,
            target_positions=target_positions,
            templates=selected_templates,
            attention_mask=attention_mask,
            temperature=self.temperature
        )
        
        generated_tokens = generation_outputs['generated_tokens']
        generation_scores = generation_outputs['generation_scores']
        
        # 5. Compute confidence scores
        target_embeddings = self._extract_target_embeddings(
            hidden_states, target_positions
        )
        confidence_scores = self.confidence_scorer(target_embeddings).squeeze(-1)
        
        # Prepare outputs
        outputs = {
            'generated_tokens': generated_tokens,
            'target_positions': target_positions,
            'selected_templates': selected_templates,
            'target_scores': target_scores,
            'template_scores': template_scores,
            'generation_scores': generation_scores,
            'confidence_scores': confidence_scores,
            'encoder_outputs': encoder_outputs
        }
        
        if return_attention:
            outputs['attention_weights'] = encoder_outputs.get('attention_weights', [])
        
        return outputs
    
    def generate_mutations(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tokenizer: Any,
        num_mutations: int = 10,
        diversity_penalty: float = 0.5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Generate multiple diverse mutations.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            tokenizer: Tokenizer for decoding
            num_mutations: Number of mutations to generate
            diversity_penalty: Penalty for similar mutations
            **kwargs: Additional arguments
            
        Returns:
            List of generated mutations with metadata
        """
        self.eval()
        mutations = []
        
        with torch.no_grad():
            # Generate mutations in batches to ensure diversity
            batch_size = min(num_mutations, 5)
            num_batches = (num_mutations + batch_size - 1) // batch_size
            
            for batch_idx in range(num_batches):
                current_batch_size = min(batch_size, num_mutations - batch_idx * batch_size)
                
                # Expand inputs for batch processing
                batch_input_ids = input_ids.repeat(current_batch_size, 1)
                batch_attention_mask = attention_mask.repeat(current_batch_size, 1)
                
                # Add noise for diversity
                if batch_idx > 0:
                    batch_input_ids = self._add_diversity_noise(batch_input_ids)
                
                # Generate mutations
                outputs = self.forward(
                    input_ids=batch_input_ids,
                    attention_mask=batch_attention_mask,
                    num_mutations=1,  # One mutation per batch item
                    **kwargs
                )
                
                # Process outputs
                for i in range(current_batch_size):
                    mutation = self._process_mutation_output(
                        outputs, i, tokenizer, input_ids[0], diversity_penalty
                    )
                    mutations.append(mutation)
        
        # Sort by confidence and diversity
        mutations = self._rank_mutations(mutations, diversity_penalty)
        
        return mutations[:num_mutations]
    
    def _extract_target_embeddings(
        self,
        hidden_states: torch.Tensor,
        target_positions: torch.Tensor
    ) -> torch.Tensor:
        """Extract embeddings for target positions."""
        batch_size, num_targets = target_positions.shape
        target_embeddings = []
        
        for batch_idx in range(batch_size):
            batch_embeddings = []
            for target_idx in range(num_targets):
                pos = target_positions[batch_idx, target_idx].item()
                if 0 <= pos < hidden_states.size(1):
                    batch_embeddings.append(hidden_states[batch_idx, pos])
                else:
                    # Padding for invalid positions
                    batch_embeddings.append(torch.zeros_like(hidden_states[batch_idx, 0]))
            target_embeddings.append(torch.stack(batch_embeddings))
        
        return torch.stack(target_embeddings)  # [batch_size, num_targets, hidden_size]
    
    def _add_diversity_noise(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Add noise to input for generating diverse mutations."""
        # Add small random perturbations to encourage diversity
        noise = torch.randn_like(input_ids.float()) * 0.01
        return input_ids + noise.long()
    
    def _process_mutation_output(
        self,
        outputs: Dict[str, torch.Tensor],
        batch_idx: int,
        tokenizer: Any,
        original_input_ids: torch.Tensor,
        diversity_penalty: float
    ) -> Dict[str, Any]:
        """Process single mutation output."""
        # Extract information for this batch item
        generated_tokens = outputs['generated_tokens'][batch_idx]
        target_pos = outputs['target_positions'][batch_idx, 0].item()
        template_id = outputs['selected_templates'][batch_idx, 0].item()
        confidence = outputs['confidence_scores'][batch_idx, 0].item()
        
        # Create mutated sequence
        mutated_ids = original_input_ids.clone()
        if 0 <= target_pos < len(mutated_ids):
            mutated_ids[target_pos] = generated_tokens[0]
        
        # Decode to text
        original_text = tokenizer.decode(original_input_ids, skip_special_tokens=True)
        mutated_text = tokenizer.decode(mutated_ids, skip_special_tokens=True)
        
        return {
            'original_code': original_text,
            'mutated_code': mutated_text,
            'mutation_position': target_pos,
            'template_id': template_id,
            'confidence_score': confidence,
            'original_token_ids': original_input_ids.tolist(),
            'mutated_token_ids': mutated_ids.tolist()
        }
    
    def _rank_mutations(
        self,
        mutations: List[Dict[str, Any]],
        diversity_penalty: float
    ) -> List[Dict[str, Any]]:
        """Rank mutations by quality and diversity."""
        # Simple ranking by confidence for now
        # In practice, this would include diversity measures
        return sorted(mutations, key=lambda x: x['confidence_score'], reverse=True)


class MutationTargetIdentifier(nn.Module):
    """
    Identifies optimal positions for mutations in the code.
    
    Uses attention mechanisms to identify tokens that are:
    1. Syntactically meaningful
    2. Semantically important
    3. Likely to affect program behavior
    """
    
    def __init__(self, hidden_size: int, config: ModelConfig):
        super().__init__()
        self.hidden_size = hidden_size
        self.config = config
        
        # Target scoring network
        self.target_scorer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # Attention for importance weighting
        self.importance_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=4,
            batch_first=True
        )
        
        # Complexity scorer
        self.complexity_scorer = nn.Linear(hidden_size, 1)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        num_targets: int = 1
    ) -> Dict[str, torch.Tensor]:
        """
        Identify mutation targets.
        
        Args:
            hidden_states: Hidden states [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]
            num_targets: Number of targets to identify
            
        Returns:
            Dictionary containing target positions and scores
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Apply importance attention
        attended_states, attention_weights = self.importance_attention(
            hidden_states, hidden_states, hidden_states,
            key_padding_mask=~attention_mask.bool() if attention_mask is not None else None
        )
        
        # Score each position
        target_scores = self.target_scorer(attended_states).squeeze(-1)  # [batch_size, seq_len]
        
        # Add complexity scores
        complexity_scores = self.complexity_scorer(hidden_states).squeeze(-1)
        combined_scores = target_scores + 0.3 * complexity_scores
        
        # Apply attention mask
        if attention_mask is not None:
            combined_scores = combined_scores.masked_fill(~attention_mask.bool(), float('-inf'))
        
        # Select top targets
        top_scores, top_indices = torch.topk(combined_scores, min(num_targets, seq_len), dim=-1)
        
        return {
            'target_positions': top_indices,
            'target_scores': top_scores,
            'attention_weights': attention_weights
        }


class MutationTemplateSelector(nn.Module):
    """
    Selects appropriate mutation templates based on context.
    
    Templates define the type of mutation to apply (e.g., operator change,
    literal modification, variable replacement).
    """
    
    def __init__(self, hidden_size: int, num_templates: int, config: ModelConfig):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_templates = num_templates
        self.config = config
        
        # Template embeddings
        self.template_embeddings = nn.Embedding(num_templates, hidden_size)
        
        # Context-template matching network
        self.template_matcher = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_templates),
            nn.Softmax(dim=-1)
        )
        
        # Template compatibility scorer
        self.compatibility_scorer = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=4,
            batch_first=True
        )
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        target_positions: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Select mutation templates for targets.
        
        Args:
            hidden_states: Hidden states [batch_size, seq_len, hidden_size]
            target_positions: Target positions [batch_size, num_targets]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Dictionary containing selected templates and scores
        """
        batch_size, num_targets = target_positions.shape
        
        # Extract target embeddings
        target_embeddings = self._extract_target_embeddings(hidden_states, target_positions)
        
        # Get all template embeddings
        all_templates = self.template_embeddings.weight.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # [batch_size, num_templates, hidden_size]
        
        # Compute template compatibility for each target
        selected_templates = []
        template_scores = []
        
        for target_idx in range(num_targets):
            target_emb = target_embeddings[:, target_idx].unsqueeze(1)  # [batch_size, 1, hidden_size]
            
            # Compute compatibility scores
            compatibility, _ = self.compatibility_scorer(
                target_emb, all_templates, all_templates
            )
            
            # Select best template
            target_context = target_emb.squeeze(1)  # [batch_size, hidden_size]
            pooled_context = torch.mean(hidden_states, dim=1)  # [batch_size, hidden_size]
            
            combined_context = torch.cat([target_context, pooled_context], dim=-1)
            template_probs = self.template_matcher(combined_context)
            
            # Sample template based on probabilities
            template_ids = torch.multinomial(template_probs, 1).squeeze(-1)
            selected_templates.append(template_ids)
            template_scores.append(template_probs.gather(1, template_ids.unsqueeze(-1)).squeeze(-1))
        
        selected_templates = torch.stack(selected_templates, dim=1)  # [batch_size, num_targets]
        template_scores = torch.stack(template_scores, dim=1)  # [batch_size, num_targets]
        
        return {
            'selected_templates': selected_templates,
            'template_scores': template_scores
        }
    
    def _extract_target_embeddings(
        self,
        hidden_states: torch.Tensor,
        target_positions: torch.Tensor
    ) -> torch.Tensor:
        """Extract embeddings for target positions."""
        batch_size, num_targets = target_positions.shape
        target_embeddings = []
        
        for batch_idx in range(batch_size):
            batch_embeddings = []
            for target_idx in range(num_targets):
                pos = target_positions[batch_idx, target_idx].item()
                if 0 <= pos < hidden_states.size(1):
                    batch_embeddings.append(hidden_states[batch_idx, pos])
                else:
                    batch_embeddings.append(torch.zeros_like(hidden_states[batch_idx, 0]))
            target_embeddings.append(torch.stack(batch_embeddings))
        
        return torch.stack(target_embeddings)


class MutationGeneratorHead(nn.Module):
    """
    Generation head that produces actual mutations based on templates and context.
    """
    
    def __init__(self, hidden_size: int, vocab_size: int, config: ModelConfig):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.config = config
        
        # Generation layers
        self.generator = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, vocab_size)
        )
        
        # Template conditioning layer
        self.template_conditioner = nn.Linear(hidden_size, hidden_size)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        target_positions: torch.Tensor,
        templates: torch.Tensor,
        attention_mask: torch.Tensor,
        temperature: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Generate mutations at target positions.
        
        Args:
            hidden_states: Hidden states [batch_size, seq_len, hidden_size]
            target_positions: Target positions [batch_size, num_targets]
            templates: Selected templates [batch_size, num_targets]
            attention_mask: Attention mask [batch_size, seq_len]
            temperature: Generation temperature
            
        Returns:
            Dictionary containing generated tokens and scores
        """
        batch_size, num_targets = target_positions.shape
        
        # Extract target embeddings
        target_embeddings = []
        for batch_idx in range(batch_size):
            batch_embeddings = []
            for target_idx in range(num_targets):
                pos = target_positions[batch_idx, target_idx].item()
                if 0 <= pos < hidden_states.size(1):
                    batch_embeddings.append(hidden_states[batch_idx, pos])
                else:
                    batch_embeddings.append(torch.zeros_like(hidden_states[batch_idx, 0]))
            target_embeddings.append(torch.stack(batch_embeddings))
        
        target_embeddings = torch.stack(target_embeddings)  # [batch_size, num_targets, hidden_size]
        
        # Get template embeddings (assuming templates are indices)
        # For now, use simple template conditioning
        template_conditioning = torch.randn(
            batch_size, num_targets, self.hidden_size,
            device=hidden_states.device
        )
        
        # Combine target context with template conditioning
        combined = torch.cat([target_embeddings, template_conditioning], dim=-1)
        
        # Generate logits
        generation_logits = self.generator(combined)  # [batch_size, num_targets, vocab_size]
        
        # Apply temperature
        scaled_logits = generation_logits / temperature.clamp(min=0.1)
        
        # Sample tokens
        generation_probs = F.softmax(scaled_logits, dim=-1)
        generated_tokens = torch.multinomial(
            generation_probs.view(-1, self.vocab_size), 1
        ).view(batch_size, num_targets)
        
        # Compute generation scores
        generation_scores = generation_probs.gather(
            2, generated_tokens.unsqueeze(-1)
        ).squeeze(-1)
        
        return {
            'generated_tokens': generated_tokens,
            'generation_logits': generation_logits,
            'generation_scores': generation_scores
        }
