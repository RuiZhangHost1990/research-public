"""State dictionaries for the TVT baseline. Never load whole pickled models."""
from dataclasses import asdict


def save_checkpoint(path, model, config, year, arm, seed, epochs):
    import torch

    torch.save({
        "year": year, "arm": arm, "seed": seed, "epochs": epochs,
        "config": asdict(config), "torch": str(torch.__version__),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }, path)


def load_checkpoint(path, model, config, year, arm, seed, epochs):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"year": year, "arm": arm, "seed": seed, "epochs": epochs, "config": asdict(config)}
    for key, value in expected.items():
        if payload[key] != value:
            raise ValueError(f"Unexpected checkpoint {key} in {path}")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval()
