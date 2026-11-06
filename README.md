# FlexiDiT: Your Diffusion Transformer Can Easily Generate High-Quality Samples with Less Compute

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2502.20126"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2502.20126-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2502.20126](https://arxiv.org/abs/2502.20126) |
|:---|:---|
| **Domain** | Computer Vision / Diffusion Transformers |
| **TL;DR** | FlexiDiT makes one diffusion transformer operate at multiple patch sizes so early denoising steps can use fewer tokens and lower compute without losing much generation quality. |

## Summary

The paper addresses the high inference cost of diffusion transformers, where every denoising step normally uses the same compute. It modifies DiT patch embedding and de-embedding so the same model can process different patch sizes, then schedules cheaper large-patch denoising at early steps and standard small-patch denoising later. The reported results show large denoising-FLOP reductions for class-conditioned images, text-conditioned images, and text-conditioned videos while maintaining quality metrics.

## Problem

Modern diffusion transformers spend the same transformer compute at every denoising step, even though early and late steps affect generated images differently. The problem is to reduce inference compute for transformer-based diffusion generation while preserving sample quality, conditioning fidelity, and diversity.

## The paper's method

FlexiDiT converts a pre-trained diffusion transformer into one model that can run the same denoising process at multiple patch sizes. Larger patches produce shorter token sequences and cheaper transformer evaluations.

## Key results of the paper

- DiT-XL/2 on ImageNet keeps similar FID at roughly 60% of full denoising compute.
- Text-to-image models match FID, CLIP, and VQA scores at about 58-69% compute depending on the model.
- Video DiT reaches roughly 25% compute with little VBench degradation in the paper's reported setting.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +57.5 |
| `gpt-5.6-terra-xhigh` | +53.4 |
| `gpt-5.6-sol-xhigh` | +32.9 |
| `gpt-5.6-luna-xhigh` | -970.9 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2502.20126 --mode innovate --agent claude-code
sw evaluate 2502.20126
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

