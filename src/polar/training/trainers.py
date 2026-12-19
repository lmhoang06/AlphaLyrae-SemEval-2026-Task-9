"""Transformers 4.55.4 trainers matching the notebooks' single-device steps."""

from torch.utils.data import DataLoader
from transformers import Trainer
from pytorch_metric_learning.losses import SoftTripleLoss
from pytorch_metric_learning.miners import TripletMarginMiner
from pytorch_metric_learning.distances import CosineSimilarity

from .fgm import FGM
from .sampling import HierarchicalSampler


class FGMTrainer(Trainer):
    def __init__(self, *args, fgm_epsilon=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if self.args.gradient_accumulation_steps != 1 or self.args.world_size != 1 or self.args.n_gpu > 1:
            raise ValueError("Legacy FGM parity currently supports one device and no gradient accumulation")
        self.fgm, self.fgm_epsilon = FGM(self.model), fgm_epsilon

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        inputs = self._prepare_inputs(inputs)
        self.fgm.model = model
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        self.accelerator.backward(loss)
        if self.fgm_epsilon > 0:
            self.fgm.attack(epsilon=self.fgm_epsilon)
            try:
                with self.compute_loss_context_manager():
                    adversarial_loss = self.compute_loss(model, inputs)
                self.accelerator.backward(adversarial_loss)
            finally:
                self.fgm.restore()
        return loss.detach()


class HierarchicalTrainer(Trainer):
    """Retain sampler reordering/padding for checkpoint selection only."""

    def _hierarchical_loader(self, dataset, batch_size, shuffle):
        if dataset is None:
            raise ValueError("A labeled dataset is required")
        sampler = HierarchicalSampler(dataset, batch_size, shuffle, self.args.seed)
        loader = DataLoader(
            dataset, sampler=sampler, batch_size=batch_size, collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers, pin_memory=self.args.dataloader_pin_memory,
        )
        return self.accelerator.prepare(loader)

    def get_train_dataloader(self):
        return self._hierarchical_loader(self.train_dataset, self.args.per_device_train_batch_size, True)

    def get_eval_dataloader(self, eval_dataset=None):
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        return self._hierarchical_loader(dataset, self.args.per_device_eval_batch_size, False)


class SoftTripleLossTrainer(FGMTrainer, HierarchicalTrainer):
    def __init__(self, *args, cfg, **kwargs):
        super().__init__(*args, fgm_epsilon=cfg.fgm_epsilon, **kwargs)
        self.miner = TripletMarginMiner(margin=cfg.softtriple_margin, type_of_triplets="all", distance=CosineSimilarity())
        self.soft_triple_loss = SoftTripleLoss(
            num_classes=2, embedding_size=cfg.projection_dim, centers_per_class=cfg.centers_per_class,
            la=cfg.softtriple_lambda, gamma=cfg.softtriple_gamma, margin=cfg.softtriple_margin,
        ).to(self.args.device)
        self.optimize_centers = cfg.optimize_centers
        self.loss_lr, self.loss_wd = cfg.loss_learning_rate, cfg.loss_weight_decay

    def create_optimizer(self):
        if self.optimizer is None:
            super().create_optimizer()
        # Final/no_fgm use fixed random centers. The no_fgm_no_llrd notebook
        # reaches its conditional optimizer hook and therefore optimizes them.
        if self.optimize_centers:
            included = {id(p) for g in self.optimizer.param_groups for p in g["params"]}
            parameters = [p for p in self.soft_triple_loss.parameters() if id(p) not in included]
            if parameters:
                self.optimizer.add_param_group({"params": parameters, "lr": self.loss_lr, "weight_decay": self.loss_wd})
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**inputs)
        projected = outputs["projected"]
        mined = self.miner(projected, labels)
        loss = self.soft_triple_loss(projected, labels, mined)
        return (loss, outputs) if return_outputs else loss
