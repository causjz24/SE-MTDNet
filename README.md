# SE-MTDNet

This is the repository for "A data- and knowledge-driven cropland parcel recognition method based on Segment Anything Model (SAM)".

[Project](https://github.com/causjz24/SE-MTDNet.git)

## Using the code:

The code is stable while using Python 3.7.0, CUDA >=11.0

- Clone this repository:
```bash
git clone https://github.com/causjz24/SE-MTDNet.git
cd SE-MTDNet
```

To install all the dependencies using conda or pip:

```
PyTorch
TensorboardX
OpenCV
numpy
tqdm
```

## Data Format

Make sure to put the files as the following structure:

```
imgs
└── <train>
    ├── image
    |   ├── 0.tif
    │   ├── ...
    └── mask
    |   ├── 0.tif
    |   ├── ...
    └── contour
    |   ├── 0.tif
    |   ├── ...
    └── dist_contour
    |   ├── 0.tif
    └── ├── ...
```

For test datasets, the same structure as the above.


## Pretrained weight

VGG16: download from [vgg16convs.mat](https://drive.google.com/file/d/1idlA55pLM4EPxWQUvuL0kRj1SHfF32ct/view?usp=drive_link)


## Training and testing

1. Train the model.
```
python train.py
```
2. Evaluate.
```
python evaluation.py
```
