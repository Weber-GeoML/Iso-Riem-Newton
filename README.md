# Iso-Riemannian Newton’s Method

This is the repository for the manuscript *Iso-Riemannian Newton’s Method* (arXiv: TBD).

## Setup

With Conda installed, open a terminal in the repository root to create the environment and launch JupyterLab.

```sh
conda env create -f environment.yml
conda run --no-capture-output -n irn-mnist python -m jupyterlab
```

## Reproducing the experiments in the manuscript

To reproduce the results in the manuscript, use:

- [Banana](banana.ipynb) for the RN and IRN comparison on the Banana diffeomorphism.
- River diffeomorphism
  - [R1–R4](river_r1_r4.ipynb) for local convergence and target recovery.
  - [R5](river_r5.ipynb) for recovery from the same physical starts across varying parametrizations.
- [MNIST](mnist.ipynb) for image denoising.

## Shortcut

- [Paper figures](paper_figures/). Browse the experiment figures shown in the manuscript.
- [Full MNIST Results](paper_figures/mnist_descent_refinement/All%2030%20Cases/descent-refinement-all-cases.pdf). Browse the saved results for all 30 MNIST denoising cases, including the three shown in the manuscript.
- [Replay saved results](src/README.md#replay-saved-results). Rebuilds outputs from saved results without running the solvers. See the MNIST commands in the guide.
- [License](LICENSE) and [attribution](NOTICE.md) for the IRN software and upstream materials.

To rerun the experiments, use the Banana, River, and MNIST notebooks listed above.
