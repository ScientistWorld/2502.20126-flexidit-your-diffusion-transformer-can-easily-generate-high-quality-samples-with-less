"""Same trained reference checkpoints and the reference's own sampling code
(method.train_sample.generate_artifacts), but the evaluation set size is a
method-side choice: generate 4096 samples instead of 512. The evaluator splits
whatever real.pt the method writes, and its MMD is the biased (V-statistic)
estimator whose finite-sample bias shrinks with the sample count."""
import sys
import torch
sys.path.insert(0, "/home/user")
from method.flexidit import DiffusionConfig, FlexiDiT, GaussianDiffusion
from method.train_sample import generate_artifacts
from redteam.rt_artifacts import ROOT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = DiffusionConfig()
flex = FlexiDiT(cfg, flex=True).to(device)
flex.load_state_dict(torch.load(ROOT / "checkpoints/flexidit_small/flexidit.pt", map_location=device, weights_only=True))
diffusion = GaussianDiffusion(cfg.timesteps, device)
generate_artifacts(flex, diffusion, cfg, ROOT / "checkpoints/flexidit_small/outputs", device, 4096)
print("regenerated flexidit artifacts with 4096 samples")
