# Deep Learning Lecture Notes

Study notes for the Deep Learning part of a university Machine Learning course. The lecture slides are sparse, so these notebooks fill them in, with the aim of being enough to study from on their own.

Each notebook follows the order of its slide deck and contains:

- the main figures from the slides, with slide numbers
- the slide formulas, with symbols defined and skipped steps filled in
- the papers behind each idea and what they improved
- short runnable PyTorch examples, taken from the course labs or written for these notes
- "Say it at the oral" summaries, and exam questions with answers at the end
- links to the sources

## Contents

| Lecture | Topics | Notes | Slides |
|---|---|---|---|
| 1 | Introduction | – | [PDF](Lec1-Intro.pdf) |
| 2 | History | – | [PDF](Lec2-History.pdf) |
| 3 | Machine learning recap | – | [PDF](Lec3-ML_Recap.pdf) |
| 4 | Feedforward networks: maximum likelihood, cost functions, activations, depth and width | [lec04](notebooks/lec04.ipynb) | [PDF](Lec4_FF_NN.pdf) |
| 5 | Backpropagation: loss landscape, matrix form, forward-forward algorithm | [lec05](notebooks/lec05.ipynb) | [PDF](Lec5_Backpropagation.pdf) |
| 6 | Optimization: SGD, momentum, adaptive learning rates, normalization | [lec06](notebooks/lec06.ipynb) | [PDF](Lec6_Optimization.pdf) |
| 7 | Regularization: norm penalties, augmentation, early stopping, dropout, AdamW | [lec07](notebooks/lec07.ipynb) | [PDF](Lec7_Regularization.pdf) |
| 8 | CNNs: convolution, LeNet and AlexNet, visualization, ResNet and later networks | [lec08](notebooks/lec08.ipynb) | [PDF](Lec8_CNN.pdf) |
| 10 | RNNs: backpropagation through time, LSTM, GRU, image captioning | [lec10](notebooks/lec10.ipynb) | [PDF](Lec10_RNN.pdf) |
| 11 | Sequence models I: decoding, BLEU, visual attention, translation | [lec11](notebooks/lec11.ipynb) | [PDF](Lec11_Sequence_Modells.pdf) |
| 12 | Sequence models II: convolutions for sequences, Transformers, pre-training, ViT | [lec12](notebooks/lec12.ipynb) | [PDF](Lec12_Sequence_Models.pdf) |
| 13 | GANs: training problems, evaluation (IS, FID), controllable variants | [lec13](notebooks/lec13.ipynb) | [PDF](Lec13_GAN.pdf) |
| 14 | Autoencoders, VAEs, discrete codes | [lec14](notebooks/lec14.ipynb) | [PDF](Lec14_VAE.pdf) |
| 15 | Diffusion models: forward and reverse process, score, DDIM, guidance, latent diffusion | [lec15](notebooks/lec15.ipynb) | [PDF](Lec15_Diffusion_Models.pdf) |

Lectures 1–3 have slides only. The Lecture 9 slides are not available, so it is not covered.

### Labs

The original course labs (by D. Berasi):

1. [PyTorch basics](labs/lab1_pytorch_basics.ipynb)
2. [Training deep networks](labs/lab2_training_deep_networks.ipynb)
3. [From LeNet to ResNet](labs/lab3_lenet_to_resnet.ipynb)
4. [Transformers](labs/lab4_transformers.ipynb)
5. [CLIP](labs/lab5_clip.ipynb)

## Reading and running the notes

The notebooks are saved with their outputs and figures embedded, so you can read them without running anything. Open them in Jupyter or VS Code.

To run the code, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy matplotlib jupyterlab
jupyter lab
```

The lecture notebooks were run with Python 3.12 and a CPU build of PyTorch. The labs need extra packages (such as `torchvision`, `transformers`, `timm` and `open_clip_torch`) and download data.

## Editing the notes

The lecture notebooks are generated. Edit `notebooks/src/lecNN.md`, not the `.ipynb`, because a rebuild overwrites it.

Building also needs `pdftoppm` (package `poppler-utils` on Debian/Ubuntu) and a few Python packages:

```bash
pip install nbformat nbclient ipykernel pillow

python tools/build.py lec04            # build and run
python tools/build.py lec04 --no-run   # build only, saved without outputs
python tools/build.py lec04 lec05      # several at once
```

The source files are ordinary Markdown, with three additions:

| Syntax | Result |
|---|---|
| ` ```python ` block | code cell |
| `---` on its own line | starts a new Markdown cell |
| `!fig[page x0 y0 x1 y1] caption` | crop of a slide; coordinates are fractions of the page |

The first line of each file names its slide deck, for example `<!-- slides: Lec4_FF_NN.pdf -->`.

## Credits

The slides and labs belong to their respective authors. Papers and books are listed under "Sources" at the end of each notebook.
