# Third-party notices

`src/polar/losses.py` adapts `AsymmetricLossOptimized` from [Alibaba-MIIL/ASL](https://github.com/Alibaba-MIIL/ASL/blob/main/src/loss_functions/losses.py), already present in the legacy notebooks. The refactor keeps the per-label exponents and reduction options, uses nonpersistent buffers for device movement, and scopes gradient disabling. The upstream [MIT license](https://github.com/Alibaba-MIIL/ASL/blob/main/LICENSE) follows.

```text
MIT License

Copyright (c) 2020 Alibaba-MIIL

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

PyTorch, Transformers, pytorch-metric-learning, iterative-stratification, FAISS, and other installed dependencies retain their own licenses. Their implementations are imported rather than vendored.

The [POLAR public dataset](https://github.com/Polar-SemEval/data-public) is distributed by its authors under CC BY 4.0. The [ERNIE model](https://huggingface.co/nghuyong/ernie-3.0-xbase-zh) and [ACL paper](https://aclanthology.org/2026.semeval-1.72/) remain subject to their own terms. The repository MIT license does not relicense those materials.
