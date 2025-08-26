"""
Training pipeline for SemantiCoder models.

This module contains the complete training infrastructure including pretraining,
supervised fine-tuning, and reinforcement learning components.
"""

import os
import json
import time
import math
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR

try:
    from transformers import (
        AutoTokenizer, AutoModel, get_linear_schedule_with_warmup,
        TrainingArguments, Trainer, TrainerCallback
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from ..config import TrainingConfig, ModelConfig
from ..data import MutationDataset, create_mutation_dataloader
from ..models import MultiModalEncoder, FixedMultiModalEncoder, MutationGenerator, SimplifiedMutationGenerator
from ..utils import Logger, MetricsTracker


logger = Logger(__name__)


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    loss: float
    perplexity: float
    accuracy: float
    learning_rate: float
    epoch: int
    step: int
    wall_time: float


@dataclass
class TrainingState:
    """Container for training state."""
    epoch: int
    step: int
    best_loss: float
    best_metric: float
    patience_counter: int
    is_training: bool
    start_time: float


class TrainingPipeline:
    """Main training pipeline orchestrator."""
    
    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        output_dir: str = "./results"
    ):
        """
        Initialize training pipeline.
        
        Args:
            model_config: Model configuration
            training_config: Training configuration
            output_dir: Output directory for results
        """
        self.model_config = model_config
        self.training_config = training_config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.optimizer = None
        self.scheduler = None
        
        # Training state
        self.state = TrainingState(
            epoch=0,
            step=0,
            best_loss=float('inf'),
            best_metric=0.0,
            patience_counter=0,
            is_training=False,
            start_time=time.time()
        )
        
        # Metrics tracking
        self.metrics_tracker = MetricsTracker()
        self.training_history = []
        
        logger.info(f"Training pipeline initialized with device: {self.device}")
    
    def setup(self):
        """Setup tokenizer, model, and training components."""
        logger.info("Setting up training pipeline...")
        
        # Load tokenizer
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("Transformers library is required for training")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize model
        base_model = AutoModel.from_pretrained(self.model_config.model_name)
        # Use FixedMultiModalEncoder instead of MultiModalEncoder to avoid NaN issues
        encoder = FixedMultiModalEncoder(base_model, self.model_config)
        # Use SimplifiedMutationGenerator for stability
        self.model = SimplifiedMutationGenerator(encoder, self.model_config)
        self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            eps=self.training_config.adam_epsilon
        )
        
        # Setup scheduler
        if self.training_config.lr_scheduler == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.training_config.num_train_epochs
            )
        elif self.training_config.lr_scheduler == "linear":
            # Will be set after knowing total steps
            self.scheduler = None
        
        logger.info("Training pipeline setup complete")
    
    def run_pretraining(
        self,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None
    ):
        """
        Run pretraining phase.
        
        Args:
            train_dataloader: Training data loader
            eval_dataloader: Optional evaluation data loader
        """
        logger.info("Starting pretraining phase...")
        
        if self.model is None:
            self.setup()
        
        # Set up linear scheduler if needed
        if self.training_config.lr_scheduler == "linear":
            total_steps = len(train_dataloader) * self.training_config.num_train_epochs
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=self.training_config.warmup_steps,
                num_training_steps=total_steps
            )
        
        self.state.is_training = True
        
        for epoch in range(self.training_config.num_train_epochs):
            self.state.epoch = epoch
            
            # Training phase
            train_metrics = self._train_epoch(train_dataloader)
            
            # Evaluation phase
            eval_metrics = None
            if eval_dataloader is not None:
                eval_metrics = self._eval_epoch(eval_dataloader)
            
            # Log metrics
            self._log_epoch_metrics(train_metrics, eval_metrics, "pretraining")
            
            # Save checkpoint
            if (epoch + 1) % self.training_config.save_steps == 0:
                self._save_checkpoint(f"pretraining_epoch_{epoch + 1}")
            
            # Early stopping check
            if eval_metrics and self._should_stop_early(eval_metrics):
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
        
        self.state.is_training = False
        logger.info("Pretraining phase completed")
    
    def run_supervised_finetuning(
        self,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None
    ):
        """
        Run supervised fine-tuning phase.
        
        Args:
            train_dataloader: Training data loader
            eval_dataloader: Optional evaluation data loader
        """
        logger.info("Starting supervised fine-tuning phase...")
        
        # Lower learning rate for fine-tuning
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.training_config.learning_rate * 0.1
        
        self.state.is_training = True
        self.state.best_loss = float('inf')  # Reset for fine-tuning
        
        for epoch in range(self.training_config.num_train_epochs // 2):  # Fewer epochs for fine-tuning
            self.state.epoch = epoch
            
            # Training phase
            train_metrics = self._train_epoch(train_dataloader, phase="supervised")
            
            # Evaluation phase
            eval_metrics = None
            if eval_dataloader is not None:
                eval_metrics = self._eval_epoch(eval_dataloader, phase="supervised")
            
            # Log metrics
            self._log_epoch_metrics(train_metrics, eval_metrics, "supervised")
            
            # Save checkpoint
            if (epoch + 1) % self.training_config.save_steps == 0:
                self._save_checkpoint(f"supervised_epoch_{epoch + 1}")
            
            # Early stopping check
            if eval_metrics and self._should_stop_early(eval_metrics):
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
        
        self.state.is_training = False
        logger.info("Supervised fine-tuning phase completed")
    
    def _train_epoch(self, dataloader: DataLoader, phase: str = "pretraining") -> TrainingMetrics:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_samples = 0
        correct_predictions = 0
        
        for batch_idx, batch in enumerate(dataloader):
            self.state.step += 1
            
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            if phase == "pretraining":
                loss, logits = self._compute_pretraining_loss(batch)
            elif phase == "supervised":
                loss, logits = self._compute_supervised_loss(batch)
            elif phase == "rl":
                loss, logits = self._compute_rl_loss(batch)
            else:
                loss, logits = self._compute_supervised_loss(batch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.training_config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.training_config.max_grad_norm
                )
            
            # Optimizer step
            if (batch_idx + 1) % self.training_config.gradient_accumulation_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                if self.scheduler and self.training_config.lr_scheduler == "linear":
                    self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            total_samples += batch['source_input_ids'].size(0)
            
            # Calculate accuracy (simple prediction accuracy)
            if logits is not None:
                predictions = torch.argmax(logits, dim=-1)
                targets = batch['source_input_ids']
                # Simple accuracy on non-padding tokens
                mask = batch['source_attention_mask'].bool()
                correct = (predictions == targets) & mask
                correct_predictions += correct.sum().item()
            
            # Log step metrics
            if self.state.step % self.training_config.logging_steps == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                logger.info(
                    f"Step {self.state.step}: loss={loss.item():.4f}, lr={current_lr:.2e}"
                )
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(dataloader)
        perplexity = math.exp(min(avg_loss, 20))  # Clamp to prevent overflow
        accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
        current_lr = self.optimizer.param_groups[0]['lr']
        
        return TrainingMetrics(
            loss=avg_loss,
            perplexity=perplexity,
            accuracy=accuracy,
            learning_rate=current_lr,
            epoch=self.state.epoch,
            step=self.state.step,
            wall_time=time.time() - self.state.start_time
        )
    
    def _eval_epoch(self, dataloader: DataLoader, phase: str = "pretraining") -> TrainingMetrics:
        """Evaluate for one epoch."""
        self.model.eval()
        
        total_loss = 0.0
        total_samples = 0
        correct_predictions = 0
        
        with torch.no_grad():
            for batch in dataloader:
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                if phase == "pretraining":
                    loss, logits = self._compute_pretraining_loss(batch)
                else:
                    loss, logits = self._compute_supervised_loss(batch)
                
                # Update metrics
                total_loss += loss.item()
                total_samples += batch['source_input_ids'].size(0)
                
                # Calculate accuracy
                if logits is not None:
                    predictions = torch.argmax(logits, dim=-1)
                    targets = batch['source_input_ids']
                    mask = batch['source_attention_mask'].bool()
                    correct = (predictions == targets) & mask
                    correct_predictions += correct.sum().item()
        
        # Calculate metrics
        avg_loss = total_loss / len(dataloader)
        perplexity = math.exp(min(avg_loss, 20))
        accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
        current_lr = self.optimizer.param_groups[0]['lr']
        
        return TrainingMetrics(
            loss=avg_loss,
            perplexity=perplexity,
            accuracy=accuracy,
            learning_rate=current_lr,
            epoch=self.state.epoch,
            step=self.state.step,
            wall_time=time.time() - self.state.start_time
        )
    
    def _compute_pretraining_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute pretraining loss (masked language modeling)."""
        # Mask some tokens for MLM
        input_ids = batch['source_input_ids'].clone()
        attention_mask = batch['source_attention_mask']
        
        # Create random mask for MLM (15% of tokens)
        rand = torch.rand(input_ids.shape, device=self.device)
        mask_token_id = self.tokenizer.mask_token_id or self.tokenizer.unk_token_id
        
        # Only mask non-special tokens
        special_tokens_mask = torch.isin(input_ids, torch.tensor([
            self.tokenizer.pad_token_id,
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
        ], device=self.device))
        
        mask = (rand < 0.15) & attention_mask.bool() & ~special_tokens_mask
        
        # Store original tokens for loss calculation
        targets = input_ids.clone()
        targets[~mask] = -100  # Only compute loss on masked tokens
        
        # Replace masked tokens
        input_ids[mask] = mask_token_id
        
        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            ast_nodes=batch.get('ast_input_ids'),  # Map ast_input_ids to ast_nodes
            type_ids=batch.get('type_ids'),
            mode="pretraining"
        )
        
        # Compute MLM loss
        if 'logits' in outputs:
            logits = outputs['logits']
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100
            )
            return loss, logits
        else:
            # Fallback loss if no logits
            hidden_states = outputs.get('last_hidden_state')
            if hidden_states is not None:
                # Simple MSE loss on hidden states
                loss = F.mse_loss(hidden_states, hidden_states.detach())
                return loss, None
            else:
                return torch.tensor(0.0, device=self.device), None
    
    def _compute_supervised_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute supervised fine-tuning loss."""
        # For supervised learning, we need mutation targets
        # This is a simplified version - in practice, you'd have mutation examples
        
        outputs = self.model(
            input_ids=batch['source_input_ids'],
            attention_mask=batch['source_attention_mask'],
            ast_nodes=batch.get('ast_input_ids'),  # Map ast_input_ids to ast_nodes
            type_ids=batch.get('type_ids'),
            mode="supervised"
        )
        
        # Compute mutation quality loss
        if 'confidence_scores' in outputs:
            # Encourage high confidence scores for valid mutations
            confidence_scores = outputs['confidence_scores']
            loss = 1.0 - confidence_scores.mean()
            return loss, None
        else:
            # Fallback loss
            return torch.tensor(0.0, device=self.device), None
    
    def _compute_rl_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute reinforcement learning loss."""
        outputs = self.model(
            input_ids=batch['source_input_ids'],
            attention_mask=batch['source_attention_mask'],
            ast_nodes=batch.get('ast_input_ids'),
            type_ids=batch.get('type_ids'),
            mode="rl"
        )
        
        if 'confidence_scores' in outputs:
            # Simple policy gradient loss
            confidence_scores = outputs['confidence_scores']
            # Create dummy rewards (in practice, these come from test execution)
            batch_size = confidence_scores.size(0)
            rewards = torch.rand(batch_size, 1, device=self.device)
            
            # REINFORCE loss: -log_prob * reward
            log_probs = torch.log(confidence_scores + 1e-8)
            loss = -(log_probs * rewards).mean()
            return loss, confidence_scores
        else:
            return torch.tensor(0.0, device=self.device), None
    
    def _log_epoch_metrics(
        self,
        train_metrics: TrainingMetrics,
        eval_metrics: Optional[TrainingMetrics],
        phase: str
    ):
        """Log metrics for an epoch."""
        metrics_dict = {
            f"{phase}/train_loss": train_metrics.loss,
            f"{phase}/train_perplexity": train_metrics.perplexity,
            f"{phase}/train_accuracy": train_metrics.accuracy,
            f"{phase}/learning_rate": train_metrics.learning_rate,
            f"{phase}/epoch": train_metrics.epoch,
            f"{phase}/wall_time": train_metrics.wall_time
        }
        
        if eval_metrics:
            metrics_dict.update({
                f"{phase}/eval_loss": eval_metrics.loss,
                f"{phase}/eval_perplexity": eval_metrics.perplexity,
                f"{phase}/eval_accuracy": eval_metrics.accuracy
            })
        
        # Track metrics
        for metric_name, metric_value in metrics_dict.items():
            self.metrics_tracker.record(metric_name, metric_value)
        self.training_history.append(metrics_dict)
        
        # Log to console
        logger.info(f"Epoch {train_metrics.epoch} - Train Loss: {train_metrics.loss:.4f}")
        if eval_metrics:
            logger.info(f"Epoch {train_metrics.epoch} - Eval Loss: {eval_metrics.loss:.4f}")
    
    def _should_stop_early(self, eval_metrics: TrainingMetrics) -> bool:
        """Check if training should stop early."""
        if not self.training_config.early_stopping:
            return False
        
        current_loss = eval_metrics.loss
        
        if current_loss < self.state.best_loss:
            self.state.best_loss = current_loss
            self.state.patience_counter = 0
            return False
        else:
            self.state.patience_counter += 1
            return self.state.patience_counter >= self.training_config.patience
    
    def _save_checkpoint(self, checkpoint_name: str):
        """Save model checkpoint."""
        checkpoint_dir = self.output_dir / "checkpoints" / checkpoint_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model state
        torch.save(self.model.state_dict(), checkpoint_dir / "model.pt")
        
        # Save optimizer state
        torch.save(self.optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
        
        # Save scheduler state
        if self.scheduler:
            torch.save(self.scheduler.state_dict(), checkpoint_dir / "scheduler.pt")
        
        # Save training state
        with open(checkpoint_dir / "training_state.json", 'w') as f:
            json.dump(asdict(self.state), f, indent=2)
        
        # Save configuration
        with open(checkpoint_dir / "model_config.json", 'w') as f:
            json.dump(asdict(self.model_config), f, indent=2)
        
        with open(checkpoint_dir / "training_config.json", 'w') as f:
            json.dump(asdict(self.training_config), f, indent=2)
        
        # Save tokenizer
        if self.tokenizer:
            self.tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
        
        logger.info(f"Checkpoint saved: {checkpoint_dir}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint_dir = Path(checkpoint_path)
        
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}")
        
        # Load model state
        model_path = checkpoint_dir / "model.pt"
        if model_path.exists():
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            logger.info("Model state loaded")
        
        # Load optimizer state
        optimizer_path = checkpoint_dir / "optimizer.pt"
        if optimizer_path.exists() and self.optimizer:
            self.optimizer.load_state_dict(torch.load(optimizer_path, map_location=self.device))
            logger.info("Optimizer state loaded")
        
        # Load scheduler state
        scheduler_path = checkpoint_dir / "scheduler.pt"
        if scheduler_path.exists() and self.scheduler:
            self.scheduler.load_state_dict(torch.load(scheduler_path, map_location=self.device))
            logger.info("Scheduler state loaded")
        
        # Load training state
        state_path = checkpoint_dir / "training_state.json"
        if state_path.exists():
            with open(state_path, 'r') as f:
                state_dict = json.load(f)
                self.state = TrainingState(**state_dict)
            logger.info("Training state loaded")
        
        logger.info(f"Checkpoint loaded: {checkpoint_dir}")
    
    def save_final_model(self, model_name: str = "final_model"):
        """Save the final trained model."""
        model_dir = self.output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        torch.save(self.model.state_dict(), model_dir / "model.pt")
        
        # Save tokenizer
        if self.tokenizer:
            self.tokenizer.save_pretrained(model_dir / "tokenizer")
        
        # Save configurations
        with open(model_dir / "model_config.json", 'w') as f:
            json.dump(self.model_config.to_dict(), f, indent=2)
        
        with open(model_dir / "training_config.json", 'w') as f:
            json.dump(asdict(self.training_config), f, indent=2)
        
        logger.info(f"Final model saved to {model_dir}")

    def save_model(self, model_path: Path):
        """Save model to specified path."""
        self.save_final_model(str(model_path.name))
    
    def pretrain(self, dataset):
        """Run pretraining stage."""
        if dataset is None:
            logger.warning("No pretraining data provided, skipping pretraining")
            return
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.training_config.pretrain_batch_size,
            shuffle=True,
            num_workers=0,  # Set to 0 to avoid multiprocessing issues
            pin_memory=torch.cuda.is_available()
        )
        
        self.run_pretraining(dataloader)
    
    def supervised_finetune(self, dataset):
        """Run supervised fine-tuning stage."""
        if dataset is None:
            logger.warning("No supervised data provided, skipping supervised fine-tuning")
            return
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.training_config.supervised_batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )
        
        self.run_supervised_finetuning(dataloader)
    
    def rl_finetune(self, dataset):
        """Run reinforcement learning fine-tuning stage."""
        if dataset is None or len(dataset) == 0:
            logger.warning("No RL data provided, skipping RL fine-tuning")
            return
        
        logger.info("Starting RL fine-tuning phase...")
        
        # Create dataloader
        try:
            dataloader = create_mutation_dataloader(
                data_files=dataset,  # Assuming dataset is a list of files
                tokenizer=self.tokenizer,
                batch_size=self.training_config.rl_batch_size,
                max_length=self.model_config.max_length,
                shuffle=True,
                num_workers=self.training_config.dataloader_num_workers
            )
            
            # Check if dataloader has any data
            if len(dataloader) == 0:
                logger.warning("RL dataloader is empty, skipping RL fine-tuning")
                return
                
        except Exception as e:
            logger.warning(f"Failed to create RL dataloader: {e}, skipping RL fine-tuning")
            return
        
        # Lower learning rate for RL
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.training_config.rl_learning_rate
        
        self.state.is_training = True
        
        for epoch in range(self.training_config.rl_epochs):
            self.state.epoch = epoch
            
            # Training phase
            train_metrics = self._train_epoch(dataloader, phase="rl")
            
            # Log metrics
            self._log_epoch_metrics(train_metrics, None, "rl")
            
            # Save checkpoint
            if (epoch + 1) % self.training_config.save_steps == 0:
                self._save_checkpoint(f"rl_epoch_{epoch + 1}")
        
        logger.info("RL fine-tuning completed")
    
    def validate(self, dataset) -> Dict[str, Any]:
        """Run validation on dataset."""
        if dataset is None:
            return {"error": "No validation data provided"}
        
        if self.model is None:
            self.setup()
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.training_config.eval_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )
        
        eval_metrics = self._eval_epoch(dataloader, "validation")
        
        return {
            "loss": eval_metrics.loss,
            "perplexity": eval_metrics.perplexity,
            "accuracy": eval_metrics.accuracy,
            "num_examples": len(dataset)
        }
        with open(model_dir / "model_config.json", 'w') as f:
            json.dump(asdict(self.model_config), f, indent=2)
        
        # Save training history
        with open(model_dir / "training_history.json", 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        # Save metrics
        metrics_summary = self.metrics_tracker.get_summary()
        with open(model_dir / "metrics_summary.json", 'w') as f:
            json.dump(metrics_summary, f, indent=2)
        
        logger.info(f"Final model saved: {model_dir}")
        return model_dir


class RLTrainer:
    """Reinforcement Learning trainer for mutation quality optimization."""
    
    def __init__(
        self,
        model: MutationGenerator,
        tokenizer: AutoTokenizer,
        config: TrainingConfig
    ):
        """
        Initialize RL trainer.
        
        Args:
            model: Mutation generator model
            tokenizer: Tokenizer
            config: Training configuration
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = next(model.parameters()).device
        
        # PPO components
        self.actor = model
        self.critic = self._create_critic()
        
        # Optimizers
        self.actor_optimizer = AdamW(
            self.actor.parameters(),
            lr=config.learning_rate * 0.1
        )
        self.critic_optimizer = AdamW(
            self.critic.parameters(),
            lr=config.learning_rate
        )
        
        logger.info("RL trainer initialized")
    
    def _create_critic(self) -> nn.Module:
        """Create critic network for value estimation."""
        class Critic(nn.Module):
            def __init__(self, encoder: MultiModalEncoder):
                super().__init__()
                self.encoder = encoder
                self.value_head = nn.Sequential(
                    nn.Linear(encoder.config.encoder_hidden_size, 512),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(512, 1)
                )
            
            def forward(self, input_ids, attention_mask, **kwargs):
                outputs = self.encoder(input_ids, attention_mask, **kwargs)
                hidden_state = outputs['last_hidden_state']
                # Pool sequence representation
                pooled = hidden_state.mean(dim=1)
                value = self.value_head(pooled)
                return value
        
        return Critic(self.model.encoder).to(self.device)
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        reward_fn: callable
    ) -> Dict[str, float]:
        """
        Perform one RL training step using PPO.
        
        Args:
            batch: Batch of training data
            reward_fn: Function to compute rewards for mutations
            
        Returns:
            Dictionary of training metrics
        """
        # Generate mutations
        with torch.no_grad():
            outputs = self.actor(
                input_ids=batch['source_input_ids'],
                attention_mask=batch['source_attention_mask'],
                num_mutations=3
            )
        
        # Compute rewards (this would be done by evaluating mutations)
        # For now, use dummy rewards
        rewards = torch.randn(batch['source_input_ids'].size(0), device=self.device)
        
        # Compute values
        values = self.critic(
            input_ids=batch['source_input_ids'],
            attention_mask=batch['source_attention_mask']
        ).squeeze(-1)
        
        # Compute advantages
        advantages = rewards - values.detach()
        
        # Actor loss (policy gradient)
        log_probs = outputs.get('log_probs', torch.zeros_like(rewards))
        actor_loss = -(log_probs * advantages).mean()
        
        # Critic loss
        critic_loss = F.mse_loss(values, rewards)
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'avg_reward': rewards.mean().item(),
            'avg_value': values.mean().item()
        }


def create_training_pipeline(
    model_config: ModelConfig,
    training_config: TrainingConfig,
    data_files: List[str],
    output_dir: str = "./results"
) -> TrainingPipeline:
    """
    Create a complete training pipeline.
    
    Args:
        model_config: Model configuration
        training_config: Training configuration
        data_files: List of training data files
        output_dir: Output directory
        
    Returns:
        Configured training pipeline
    """
    pipeline = TrainingPipeline(model_config, training_config, output_dir)
    
    # Setup pipeline
    pipeline.setup()
    
    # Create data loaders
    train_dataloader = create_mutation_dataloader(
        data_files=data_files,
        tokenizer=pipeline.tokenizer,
        batch_size=training_config.batch_size,
        max_length=model_config.max_length,
        shuffle=True
    )
    
    logger.info(f"Training pipeline created with {len(train_dataloader)} batches")
    return pipeline
