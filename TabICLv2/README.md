# TabICLv2 pretrained classifier

This directory contains the original TabICLv2 classifier checkpoint named in the manuscript's *Experimental Setup*. It is distributed independently of the TVT baseline. The checkpoint does not contain tunnel-specific training examples. To use the classifier for a task, supply labeled context examples and query features.

| Property | Value |
| --- | --- |
| File | [tabicl-classifier-v2-20260212.ckpt](tabicl-classifier-v2-20260212.ckpt) |
| Upstream | [jingang/TabICL on Hugging Face](https://huggingface.co/jingang/TabICL/blob/main/tabicl-classifier-v2-20260212.ckpt) |
| File size | 110,368,038 bytes |
| SHA-256 | `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` |
| Python implementation | [soda-inria/tabicl](https://github.com/soda-inria/tabicl) |
| License | BSD 3-Clause |

The file is stored using Git LFS in Git checkouts. If the local file is a short text pointer, run `git lfs pull` in the repository. If necessary, retrieve the exact file from the upstream link and place it in this directory. Run `python -B TVT/run.py check` from the project root to verify its SHA-256 digest.

## Offline loading example

Use a separate Python 3.11 environment for the tabular classifier. The example uses PyTorch 2.5.1 on CPU and TabICL 2.2.0.

```sh
conda create -n tunnel-tabicl python=3.11 pip -y
conda activate tunnel-tabicl
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install tabicl==2.2.0 numpy==1.26.4 scikit-learn==1.6.1 einops==0.8.1
```

Run the example from the project root, one level above this directory. It uses synthetic inputs to check that the supplied model loads locally and returns a valid distribution over four classes. It does not reproduce the paper's tunnel forecasts.

```python
from pathlib import Path
import numpy as np
from tabicl import TabICLClassifier

path = Path("TabICLv2/tabicl-classifier-v2-20260212.ckpt")
model = TabICLClassifier(
    model_path=str(path.resolve()),
    checkpoint_version=path.name,
    allow_auto_download=False,
    device="cpu",
    n_estimators=1,
    n_jobs=1,
    random_state=42,
)
rng = np.random.default_rng(42)
X = rng.normal(size=(44, 6))
y = np.tile([1, 2, 3, 4], 10)
model.fit(X[:40], y)
p = model.predict_proba(X[40:])
assert p.shape == (4, 4) and np.allclose(p.sum(axis=1), 1)
print(model.classes_, p.shape)
```

## Attribution

For the original model and its development, see [TabICL](https://arxiv.org/abs/2502.05564) and [TabICLv2](https://arxiv.org/abs/2602.11139). The notice below applies to the upstream TabICL material.

## License notice

BSD 3-Clause License

Copyright (c) 2025, Soda team @ Inria

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
