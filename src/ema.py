import torch


class EMA:
    """
    Exponential Moving Average (EMA) for model parameters.

    - DDP-safe (works with model.module)
    - AMP-safe (uses torch.no_grad)
    - checkpoint-friendly (shadow is a plain dict of tensors)
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay

        # shadow copy of parameters (EMA weights)
        self.shadow = {}

        # backup for apply/restore
        self.original = {}

        # initialize EMA weights
        self._init_shadow(model)

    def _init_shadow(self, model):
        """Initialize shadow weights from model parameters."""
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def update(self, model):
        """
        Update EMA weights:
        shadow = decay * shadow + (1 - decay) * param
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                if name not in self.shadow:
                    self.shadow[name] = param.detach().clone()
                else:
                    self.shadow[name].mul_(self.decay)
                    self.shadow[name].add_(param.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_shadow(self, model):
        """
        Copy EMA weights into the model (for evaluation).
        """
        self.original = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.original[name] = param.detach().clone()
                param.data.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model):
        """
        Restore original training weights after EMA evaluation.
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.original[name])

    def state_dict(self):
        """Return EMA weights for checkpointing."""
        return self.shadow

    def load_state_dict(self, state_dict):
        """Load EMA weights from checkpoint."""
        self.shadow = {k: v.clone() for k, v in state_dict.items()}
