## SUGAR
### Probabilistic spatial mapping between heterogeneous single-cell RNA sequencing and spatial transcriptomics datasets

Spatial mapping links single-cell transcriptomes to tissue context, yet existing methods generally assume closely matched cellular composition and tissue coverage between datasets. In practice, when single-cell RNA sequencing (scRNA-seq) and spatial transcriptomics (ST) datasets differ in profiling technology, tissue coverage, or developmental stage, enforcing full correspondence distorts cross-modal alignment. Here, we develop SUGAR, a probabilistic framework for spatial mapping between heterogeneous scRNA-seq and ST datasets. SUGAR combines graph representation learning with unbalanced optimal transport, relaxing marginal constraints to tolerate unmatched populations while embedding spatial neighborhood and transcriptional structure directly into the alignment. The resulting transport matrix supports single-cell spatial positioning, label transfer, and spot deconvolution. Across semi-simulated and real human and mouse datasets, including cross-region, anatomically mismatched, and cross-stage scenarios, SUGAR outperforms state-of-the-art methods, reducing inappropriate spatial assignments and reconstructing tissue-scale organization, local cellular neighborhoods, and spatial patterns of cell-type distributions and gene expression. Overall, SUGAR extends bidirectional spatial mapping beyond closely matched settings, facilitating broader reuse of scRNA-seq and ST datasets.<img width="432" height="319" alt="image" src="https://github.com/user-attachments/assets/a42e9fe4-b151-4c4f-ad2f-5c066c4c3ce1" />


![SUGAR](SUGAR.png)

## Installation

### Create a SUGAR environment
SUGAR requires Python 3.8 or later. We recommend creating a dedicated Conda environment:
```bash
conda create -n sugar-env python=3.8
conda activate sugar-env
```

### Install PyTorch
Install a PyTorch version compatible with the CUDA version installed on your system. The appropriate command can be obtained from the [official PyTorch website](https://pytorch.org/get-started/locally/).
For example:
```bash
python -m pip install torch torchvision torchaudio
```

### Install other dependencies
After entering the SUGAR directory, install the remaining dependencies:
```bash
python -m pip install -r requirements.txt
```

### Install SUGAR
Clone the repository and install SUGAR:
```bash
git clone https://github.com/WangSixuan31/SUGAR.git
cd SUGAR
python -m pip install -r requirements.txt
python -m pip install -e .
```
Alternatively, SUGAR can be installed using:
```bash
python setup.py build
python setup.py install
```

### Install the Jupyter kernel
```bash
conda install ipykernel
python -m ipykernel install --user \
    --name sugar-env \
    --display-name "Python (sugar-env)"
```



