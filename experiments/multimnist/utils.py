import torch
import numpy as np
import random

def get_device():
    """Return cuda if available else cpu."""
    return "cuda" if torch.cuda.is_available() else "cpu"

def compute_accuracy(preds, labels):
    """
    preds: dict with keys 'digit1','digit2' (logits)
    labels: dict with keys 'digit1','digit2' (tensors on same device)
    Returns tuple (acc1, acc2) as floats in [0,1].
    """
    with torch.no_grad():
        p1 = preds["digit1"].argmax(dim=1)
        p2 = preds["digit2"].argmax(dim=1)
        a1 = (p1 == labels["digit1"]).float().mean().item()
        a2 = (p2 == labels["digit2"]).float().mean().item()
    return a1, a2

def set_seed(seed):
    """for reproducibility
    :param seed:
    :return:
    """
    np.random.seed(seed)
    random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True