# Attribution and licensing

## IRN software

The original *Iso-Riemannian Newton’s Method* source code, executable notebook cells, and replay programs are licensed under the GNU General Public License, version 3 (GPL-3.0-only). See [LICENSE](LICENSE). Upstream material retains the terms of its original grant.

## Iso-Riem-Opt software

IRN uses and adapts [Iso-Riem-Opt](https://github.com/Weber-GeoML/Iso-Riem-Opt) by Willem Diepeveen and Melanie Weber at commit `1aea1b16f28932610761cf62adf0012aa65b3427`. The [pinned upstream GPLv3 text](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/LICENSE) is identical to the accompanying license text. Cite [Iso-Riemannian Optimization on Learned Data Manifolds](https://arxiv.org/abs/2510.21033v3) and [Manifold Learning with Normalizing Flows](https://arxiv.org/abs/2505.08087v3) for the upstream geometry. Cite the IRN manuscript for the IRN experiments and solvers.

### Dated notices for modified upstream material

**Notice date: 2026-12-11.** This is the date of this notice.

- In [compatibility.py](src/geometry/mnist/denoising/compatibility.py), IRN adapts `TanhActivation.forward` from [`src/nn/module/activation/tanh.py`](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/src/nn/module/activation/tanh.py). The replacement preserves the original forward values, uses a multiplication recurrence for differentiation, and is installed on the cloned chart model.
- In [setup.py](src/geometry/mnist/denoising/setup.py), IRN adapts the MNIST split, noise, barycentre, and tangent-space PCA workflow from [`mnist_additive_nflow_least_squares.ipynb`](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/mnist_additive_nflow_least_squares.ipynb), [`src/manifolds/isometrized_euclidean/__init__.py`](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/src/manifolds/isometrized_euclidean/__init__.py), and [`src/dimension_reduction/principal_geodesic_analysis/image/l2_tangent_space_pca.py`](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/src/dimension_reduction/principal_geodesic_analysis/image/l2_tangent_space_pca.py). IRN adds the rank-20 affine chart construction.

The Banana and River experiments use the [Banana](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/src/diffeomorphisms/vector/r2/banana.py) and [River](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/src/diffeomorphisms/vector/r2/river.py) mathematical examples from Iso-Riem-Opt in IRN’s NumPy implementations.

The MNIST notebook fetches the pinned checkout into the reader’s local cache and uses its [flow implementation](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/src/diffeomorphisms/image/nflow/mnist28.py) and [`models/mnist_28x28/model.pth`](https://github.com/Weber-GeoML/Iso-Riem-Opt/blob/1aea1b16f28932610761cf62adf0012aa65b3427/models/mnist_28x28/model.pth). The checkpoint SHA-256 is `c932c6159bf59c09e44bc60718d04581312fce9d39b4ca140ec42ffe2e949871`. The checkpoint and raw data are external inputs. The model uses the separately installed [nflows library](https://github.com/bayesiains/nflows/blob/master/LICENSE.md).

## MNIST source and research assets

Yann LeCun, Corinna Cortes, and Christopher J. C. Burges. *The MNIST Database of Handwritten Digits*. [Original dataset homepage](http://yann.lecun.com/exdb/mnist/)

The notebook verifies the training and test image and label IDX files under `data/MNIST/raw/` in the pinned Iso-Riem-Opt checkout. The digit-bearing figures, 15 native 8-bit replay rasters, and [all-case report](paper_figures/mnist_descent_refinement/All%2030%20Cases/) include MNIST digits, noisy variants, and solver reconstructions. Keras documents CC BY-SA 3.0 for its MNIST distribution. The terms for the exact pinned IDX files remain unverified here. [Keras dataset notice](https://keras.io/api/datasets/mnist/)

The IRN team authorizes public sharing of its own contributions to the bundled rank-20 chart, figures, full 30-case PDF, and saved replay records. These research assets are outside the software license grant. Third-party material retains its applicable terms. The chart consists of the CPU float32 basis `B`, latent center `y0`, and accompanying metadata. It was fit on the first 128 clean images of the seed-31 validation split using the pretrained upstream flow.
