# PSKL: Continuous-Time Domain Generalization

This repository is a preliminary release associated with the PSKL project.

To protect the ongoing work before publication, only the main entry point and benchmark datasets are currently provided. The remaining implementation files, environment files, and complete reproducibility materials will be released after the associated paper is published.

## Data

The benchmark datasets are tracked using Git Large File Storage (Git LFS).

To download the complete dataset files, run:

```bash
git lfs install
git lfs pull
```

## Usage

The main entry point is:

```bash
python main.py --dataset Twitter --cuda 1
```

Replace `Twitter` with the desired dataset name and `1` with the GPU index.

Supported dataset names are:

```text
Moons, MNIST, Twitter, YearBook, Cyclone, House
```

The complete implementation and detailed experimental instructions will be released after publication.

## License

This project is released under the MIT License.
