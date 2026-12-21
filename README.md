# crashtral

An independent PyTorch reimplementation of the Armadillo architecture in
[Mistral AI’s Crashtral paper](https://arxiv.org/html/2612.04257v1).
This is an unofficial research package. It has no affiliation with Mistral AI.
The Apache-2.0 license covers this implementation. No training data, pretrained
weights or commercial solver are distributed.

## Install and verify

Use Python 3.10 or later with a PyTorch build that provides Muon.

```sh
python -m pip install .
python -m unittest -v crashtral.checks.test_armadillo
```

The 17 tests use synthetic meshes. They include gradient and mask checks,
normalization round trips, five individual objective terms, backbone transfer,
connector queries and mixed element incidence. The large models use the PyTorch
meta device for shape and parameter counting.

```python
from crashtral import Armadillo, load
config = load("lite-5M")
model = Armadillo(config)
print(sum(p.numel() for p in model.parameters()))
```

## Model sizes

The JSON configuration in `src/crashtral/armadillo.json` contains the shared
settings and four presets. Use `load(name, path=...)` for a separate configuration.

| Preset | Width | Depth | Heads | Parameter count |
|---|---:|---:|---:|---:|
| paper-S | 256 | 12 | 4 | 29,001,172 |
| paper-M | 1024 | 11 | 16 | 357,998,292 |
| lite-5M | 160 | 5 | 5 | 5,049,980 |
| lite-29M | 352 | 10 | 11 | 29,066,932 |

The paper presets follow the scale and trunk dimensions in Table 5. Counts
include this implementation's heads. The lite variants use different widths,
depths, attention heads and projections for limited accelerator memory. The
default is lite-5M. Muon supports FP32 Newton–Schulz iterations on hardware
without native BF16. The original industrial pretraining and its accuracy have
not been reproduced. Size labels alone imply no performance equivalence.

## Input contract

`Mesh` and `Sample` are immutable tensor records in `crashtral.schema`.
Use mm and ms with zero-based node indices. For a default sample, supply
`params = [velocity / 10, barrier_distance / 10]` as a tensor. The caller maps
external parameter names to this order. A design vector uses the explicit
conditioning order in the configuration. The mixed-element adapter accepts
padded corner connectivity and a solid flag. High-order solids require an
external reduction. Fit normalization on training cases only. See
`crashtral.checks.test_armadillo.synthetic` for an executable input example.

## Paper correspondence

| Reference | Implementation in crashtral.armadillo |
|---|---|
| §3.1 and Appendix B | schema, adapter and mixed element feature paths |
| §3.2, Eq. (3) | backbone, attention and decoder, multiscale displacement |
| Appendix A.2, Algorithm 1 | geometry, geodesic splitting and ordering |
| Appendix B.1.1–B.1.2 | connectors, host features and local exchange |
| §3.3, Eq. (4) and Appendix A.1, Eqs. (7)–(9) | fields and objective, time statistics, rigid residual, relative motion and shell stresses |
| Appendix D, Tables 5–6 | config and optim, architecture, Muon, AdamW and warmup–stable–decay |
| §5 | model, save_transfer and load_backbone |

This mapping describes the implementation choices. Local feature conventions,
missing property handling, hardware settings and validation policy are
configurable. Use independent held-out cases to assess a trained model.
