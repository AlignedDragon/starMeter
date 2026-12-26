# starMeter [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E?style=for-the-badge)](https://huggingface.co/kalandarX/starMeter-model)
Image analysis software to automatically estimate dimensions of synthesized nanostars.


## Task


 Nanoparticles functionalized as surface enhancers for Raman spectroscopy have emerged as a promising technology for imaging, sensing, and catalysis. In particular, gold nanostars have grown appealing for their resonant mode tunability and intense scattered electric fields at the tips of the spikes upon interaction with impinging radiation. To achieve controllable results, it is important to understand the factors affecting the final result of particle synthesis. However doing all the measurements manually is quite time-consuming, which partially hampers the speed of progress in this field. Automatization of this process could greatly enhance synthesis protocols. 

## Target


 Develop a Computer Vision algorithm and a Deep Learning model to segment and quantitatively analyze individual nanostars - measure length and width of branches, dimensions of cores, interparticle distances (clustering),  and adjacent branch angles. 

## Input


 The provided input is TEM (Transmission Electron Microscopy) images (4096 x 4096) in grayscale. The image format is TIF.


## Use
```
pip install -r requirements.txt
./starmeter.sh IMAGES OUT
```
writes the outlines (`stars.json`), one row per branch with its length in nm (`branches.csv`), pictures with the measured branches (`overlays/`) and a project for the annotator below (`annotator.json`). It takes about 20 s per image on a CPU.

The final models are in `models/final` (not in git; see its README):

| Folder | What it is |
|---|---|
| `detector` | SAM 3 adapted with LoRA (rank 64); the default |
| `clicker` | outlines a star from clicks, for the annotator |
| `mask2former` | smaller and about four times faster; less precise outlines: `./starmeter.sh IMAGES OUT models/final/mask2former` |

## Results

As of December 2026, on the 41 held-out images (outlines sharpened with [augment/sharpen_masks.py](augment/sharpen_masks.py)):

| | Mask AP | Stars found | Precision |
|---|---|---|---|
| SAM 3 adapted, mean of 3 runs | 0.638 | 91% | 83% |
| Mask2Former, mean of 3 runs | 0.606 | 92% | 80% |

- Branch lengths are straight lines from the core's edge to the tip. The model finds about 82% of the labelled branches; their lengths differ by 1 nm (3%) in the median. They have not been compared with hand measurements.
- 13 of the 41 held-out images show part of a field that is also in a training image (the split was random): 11, 43, 59, 77, 85, 154, 192, 240, 286, 314, 358, 393 and 396. On the other 28, the APs are 0.687 and 0.666. Split by field next time.
- Training on composite images first ([augment/compose.py](augment/compose.py)) gave no gain over three runs.

## Train
Labels are COCO files. `utils/resplit_dataset.py` makes them from the VIA project of the data set, and `augment/sharpen_masks.py` moves the hand-drawn outlines to the visible edge. The final models were trained in two stages:
```
# SAM 3
python src/sam3_train.py --coco train.json --images-dir IMAGES --lora-rank 64 --decay --epochs 5 --out stage1
python src/sam3_train.py --coco train.json --images-dir IMAGES --lora-rank 64 --decay --epochs 10 --model stage1 --out detector
# Mask2Former
python src/m2f_train.py --coco train.json --images-dir IMAGES --epochs 40 --out stage1
python src/m2f_train.py --coco train.json --images-dir IMAGES --epochs 10 --decay --model stage1 --out mask2former
# compare
python src/m2f_eval.py --ckpt detector mask2former --coco valid.json --images-dir IMAGES --out scores.json
```

## Code

| | |
|---|---|
| `starmeter.sh` | images in, outlines and branch lengths out |
| `src/` | models, training, scoring, branch measurement (`branches.py`), scale bar |
| `utils/` | branch table, conversion to and from the annotator's format |
| `augment/` | sharper labels (`sharpen_masks.py`), composite images (`pick_examples.py`, then `compose.py`) |
| `annotator/` | correct outlines in the browser |

Older approaches (Detectron2, two-stage SAM, mask denoising, Kaggle notebooks) are in the git history, up to commit `fd24cfb`.

### Example nanostar TEM image:
![image](https://github.com/user-attachments/assets/abfb9a6e-3293-495d-8901-b9cdcb377a72)

### Ground truth:
![Screenshot from 2024-10-28 11-41-04](https://github.com/user-attachments/assets/5e0b07fb-7e07-4cb5-8b8e-ad9bb7d70a69)

### Model prediction:
![r](https://github.com/user-attachments/assets/edbd1924-e27f-43c5-8f4d-e9953090f262)


### Final result obtainable after processing:
![image](https://github.com/user-attachments/assets/eb791378-036b-4e09-a0f3-34ce915e98c7)

## Annotator
`annotator/` is the dataset's VIA annotator with click correction, for desktop, iPad and Android.

1. Encode new images before annotating (a GPU helps; about 20 s per image on CPU), so that the tablet only runs the small decoder. Images already encoded are skipped:
   ```
   python annotator/encode.py --ckpt models/final/clicker --images-dir new_images --out new_encoded
   ```
   `clicker` already contains the decoder and the browser runtime. For another detector, make a new one with `--ckpt DETECTOR --save-clicker DIR` (needs `pip install onnx`) and add the files `ort.wasm.min.js`, `ort-wasm-simd-threaded.mjs` and `ort-wasm-simd-threaded.wasm` of the npm package `onnxruntime-web` in `DIR/ort/`.
2. Start it on a laptop (needs only Python) and open the printed address; leave out `--lan` if no tablet is used:
   ```
   python annotator/serve.py --project new_annotations.json --images new_images --encoded new_encoded --lan
   ```

Tap a star to open it, fix it, press **Done**. A star without an outline can simply be tapped; **New star** starts one on top of another.

| | Mouse | Touch |
|---|---|---|
| Add a missing part | left click | **+ Add**, tap |
| Remove a wrong part | right click | **− Remove**, tap |
| Fix by hand | **Paint** / **Erase** | **Paint** / **Erase** |
| Zoom / move | wheel / drag | pinch / drag |

**Hide masks** (or `H`) hides every mask, **Lengths** shows branch lengths, measured straight from the core's edge to the tip (in nm if the scale bar could be read, else in image pixels; doubtful ones are orange with a "?"), and **All tools** brings back VIA's own icons.
The project file is created if it does not exist; to start from predicted masks, make it with `utils/predictions_to_via.py`.
Changes are saved into the project file straight away, and a backup is made at every start. Two devices can work on the same images: each saves only the stars it changed, but sees the other's after a reload. Changes to attributes or the image list are not saved to the server's file.
Use `--lan` only on a network you trust: the traffic is not encrypted.

`src/branches.py` measures the arms of a mask; `utils/branch_length.py` writes them to a CSV, with the reason in the column `doubtful` (`cut` by the image border, `bent`, `short`, or an unclear `base`).
