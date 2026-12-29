from pathlib import Path

import matplotlib.pyplot as plt

def save_figure(name, cfg):
    figure_dir = Path(cfg["results"]["figure_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(figure_dir / f"{name}.png", dpi=150, bbox_inches="tight")