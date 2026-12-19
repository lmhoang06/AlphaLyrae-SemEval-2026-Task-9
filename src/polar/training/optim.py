"""Notebook LLRD groups, with explicit auditing of excluded pooler parameters."""

import torch


def get_optimizer_grouped_parameters(model, learning_rate, weight_decay, layer_decay=0.95):
    no_decay = ("bias", "LayerNorm.weight")
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    groups = []

    def add(parameters, rate):
        parameters = list(parameters)
        for excluded in (False, True):
            values = [p for n, p in parameters if any(item in n for item in no_decay) == excluded]
            groups.append({"params": values, "weight_decay": 0.0 if excluded else weight_decay, "lr": rate})

    add(((n, p) for n, p in named if not n.startswith("encoder")), learning_rate)
    rate = learning_rate
    for layer in range(model.config.num_hidden_layers - 1, -1, -1):
        prefix = f"encoder.encoder.layer.{layer}."
        parameters = [(n, p) for n, p in named if n.startswith(prefix)]
        if parameters:
            add(parameters, rate)
        rate *= layer_decay
    add(((n, p) for n, p in named if n.startswith("encoder.embeddings.")), rate)
    # The source does not include encoder.pooler.* (unused by the CLS heads).
    return groups


def optimizer_audit(model, optimizer, loss_module=None):
    included = {id(p) for group in optimizer.param_groups for p in group["params"]}
    flattened = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if len(flattened) != len(set(flattened)):
        raise ValueError("A parameter appears in more than one optimizer group")
    missing = [name for name, p in model.named_parameters() if p.requires_grad and id(p) not in included]
    unexpected = [name for name in missing if not name.startswith("encoder.pooler.")]
    if unexpected:
        raise ValueError(f"Optimizer excludes active model parameters: {unexpected}")
    return {
        "excluded_model_parameters": missing,
        "loss_parameters": [] if loss_module is None else [
            {"name": name, "optimized": id(p) in included, "device": str(p.device)}
            for name, p in loss_module.named_parameters()
        ],
        "groups": [{"lr": float(g["lr"]), "weight_decay": float(g["weight_decay"]),
                    "tensors": len(g["params"])} for g in optimizer.param_groups],
    }


def llrd_optimizer(model, cfg):
    return torch.optim.AdamW(get_optimizer_grouped_parameters(
        model, cfg.learning_rate, cfg.weight_decay, cfg.layer_decay,
    ))
