# Car Parts Segmentation - RF-DETR Seg Small

Instance segmentation of 19 exterior car parts. Fine-tuned from the COCO-pretrained RF-DETR Seg Small at 384x384.

## Usage

Download `car-parts-rfdetr-seg-small.pth` from the [v1.0 release](https://github.com/azbeu/car-parts-rfdetr-seg-small/releases/tag/v1.0) into the working folder. The model is also on [Hugging Face](https://huggingface.co/azizziy/car-parts-rfdetr-seg-small).

```bash
pip install "rfdetr==1.14.0"
```

```python
from PIL import Image
from rfdetr import RFDETR

model = RFDETR.from_checkpoint("car-parts-rfdetr-seg-small.pth")

found = model.predict(Image.open("car.jpg").convert("RGB"), threshold=0.35)
for class_id, score, mask in zip(found.class_id, found.confidence, found.mask):
    print(model.class_names[class_id], round(float(score), 3), int(mask.sum()))
```

## Results

Held-out test split: 100 images, 1,565 annotated parts.

| | mAP 50:95 | mAP 50 |
|---|---|---|
| Box | 0.691 | 0.904 |
| Mask | 0.615 | 0.871 |

| Class | Box AP 50:95 | Precision | Recall |
|---|---|---|---|
| windshield | 0.930 | 0.969 | 0.984 |
| front_door | 0.853 | 0.976 | 0.932 |
| back_windshield | 0.840 | 0.844 | 0.931 |
| hood | 0.829 | 0.931 | 0.931 |
| back_door | 0.827 | 0.942 | 0.956 |
| wheel | 0.819 | 0.988 | 0.994 |
| front_bumper | 0.763 | 0.956 | 0.878 |
| back_bumper | 0.744 | 0.974 | 0.776 |
| fender | 0.715 | 0.929 | 0.848 |
| headlight | 0.696 | 0.923 | 0.783 |
| rocker_panel | 0.681 | 0.837 | 0.889 |
| side_window | 0.623 | 0.869 | 0.881 |
| grille | 0.621 | 0.793 | 0.764 |
| quarter_panel | 0.586 | 0.857 | 0.750 |
| tail_light | 0.547 | 0.746 | 0.627 |
| trunk | 0.547 | 0.620 | 0.660 |
| mirror | 0.533 | 0.967 | 0.889 |
| roof | 0.488 | 0.844 | 0.813 |
| license_plate | 0.480 | 0.677 | 0.719 |

## Training data

The car parts portion (998 images) of the [Car Parts and Car Damages dataset](https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/) by Humans in the Loop, released under CC0 1.0, obtained through its [Hugging Face copy](https://huggingface.co/datasets/DrBimmer/car-parts-and-damage-dataset). Random split: 799 train, 99 validation, 100 test. Front and back windows are merged into `side_window`, front and back wheels into `wheel`. No other data was used for fine-tuning.

## Limitations

- The training set is small, and the test images come from the same dataset, so expect lower accuracy on other photos.
- The split was random and near-duplicate images were not checked for, so the scores may be optimistic.
- The model does not tell left from right and does not detect damage.
- Accuracy on heavily damaged cars and close-ups was not measured.

## License

Apache 2.0. Base model: [RF-DETR](https://github.com/roboflow/rf-detr) by Roboflow, Apache 2.0.
