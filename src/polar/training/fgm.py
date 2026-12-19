"""The source notebooks' one-step perturbation of word embeddings."""

import torch


class FGM:
    def __init__(self, model):
        self.model = model
        self.backup = {}

    @torch.no_grad()
    def attack(self, epsilon=1.0, emb_name="word_embeddings"):
        if self.backup:
            raise RuntimeError("Restore the previous FGM attack before attacking again")
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad and emb_name in name:
                self.backup[name] = parameter.detach().clone()
                if parameter.grad is not None:
                    norm = torch.norm(parameter.grad)
                    if norm != 0 and not torch.isnan(norm):
                        parameter.add_(epsilon * parameter.grad / norm)

    @torch.no_grad()
    def restore(self, emb_name="word_embeddings"):
        for name, parameter in self.model.named_parameters():
            if name in self.backup:
                parameter.copy_(self.backup[name])
        self.backup.clear()
