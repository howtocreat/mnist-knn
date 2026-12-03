# MNIST handwritten digit recognition

A Python implementation of k-nearest neighbors (KNN) for recognizing handwritten digits. It includes a single-image predictor and the original experiment comparing the custom classifier with scikit-learn on MNIST.

## Try it on Windows

1. Download the Windows x64 ZIP from the [v1.0.0 release](https://github.com/howtocreat/mnist-knn/releases/tag/v1.0.0).
2. Extract the entire archive and double-click `MNIST-KNN.exe`.
3. The bundled sample should show **Predicted digit: 7**. Select **Open an image** to try your own PNG or JPEG.

The portable app works offline and includes the Python runtime, the classifier, and the MNIST training arrays.

## Setup

Use Python 3.13. From the repository root in PowerShell, create a virtual environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Recognize one image

```powershell
.\.venv\Scripts\python.exe predict.py "examples/digit-7.png"
```

The example prints `Predicted digit: 7`. Replace the path with your own PNG or JPEG. Use a tightly cropped, high-contrast image of **one handwritten digit**. The program detects light or dark ink, crops the foreground, and centers it on a 28 × 28 canvas before classification. The classifier always chooses one of 0–9 for an image that passes preprocessing, so its output on unrelated images or strings of digits is unreliable.

Run `.\.venv\Scripts\python.exe demo.py` for the same desktop demo from source.

## Reproduce the experiment

```powershell
.\.venv\Scripts\python.exe RN.py --quick
.\.venv\Scripts\python.exe RN.py --k 1 3 5 7 9 30000 59999
```

The first command compares both implementations on the smaller coursework subset. The second uses the full bundled data and can take much longer. Add `--plot` to display the custom classifier's confusion matrices.

The [coursework report](docs/report.pdf) recorded a peak custom KNN accuracy of **97.17% at k = 3**. [Original plots](docs/plots/) show the sample images and confusion matrices from that experiment. Timings depend on the machine.

## Data and attribution

The bundled arrays preserve the pixel values and labels of the MNIST PNG files in the original coursework archive, including its smaller benchmark subset. The main split contains 60,000 training images and 9,999 test images. See [data provenance and licensing](data/README.md).

## Licensing

The Python source and coursework materials are available for inspection and reference. All rights in the original materials are reserved to their respective rights holders. Reuse, modification, or redistribution beyond rights provided by applicable law or GitHub's Terms of Service requires permission from the applicable rights holder. [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#5-license-grant-to-other-users)

The bundled MNIST arrays and the example digit image follow their existing CC BY-SA 3.0 terms. [Data provenance and attribution](data/README.md)

## Build the Windows demo

From the repository root, using the environment set up above, run the following commands on Windows x64.

```powershell
.\.venv\Scripts\python.exe -m pip install "pyinstaller==6.15.0"
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --onedir --windowed --name MNIST-KNN --add-data "data/mnist.npz:data" --add-data "data/README.md:data" --add-data "examples/digit-7.png:examples" demo.py
```

The executable in `dist/MNIST-KNN` needs its `_internal` folder. Include the dataset attribution and third-party license notices when distributing a build.

## Changelog

- **v1.0.0 · 2026-12-03.** First portable Windows release. The extracted executable opened the desktop demo and its packaged classifier identified the sample as 7. The source CLI and the quick custom KNN versus scikit-learn benchmark also ran successfully.
