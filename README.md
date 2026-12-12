# AgroScan

A Gradio web app that classifies a crop leaf photo into one of 38 plant and condition
classes, shows sustainable treatment suggestions, and answers follow-up questions through
an LLM. It began as an Artificial Intelligence course project.

**This is not a diagnostic tool.** Confirm any result with a local agricultural expert
before treating a crop.

## How it works

1. `core/vision.py` decodes the upload (JPEG, PNG or WebP, up to 16 MB and 50 megapixels),
   applies EXIF rotation and converts it to RGB.
2. A colour and edge filter rejects blank, colourless or very blurry images.
3. A CNN (five convolution blocks, about 7.8 million parameters) scores the 38 classes from
   a 128 x 128 RGB image with pixel values from 0 to 255.
4. A top score below 0.70 is reported as **uncertain**, with the three closest matches and
   no treatment advice.
5. Otherwise the entry for that class in `data/treatments.json` is shown.
6. The optional assistant sends your question, recent chat history and the current
   diagnosis text to Groq. Images are never sent.

## Setup

Requires Python 3.10 to 3.13 and [Git LFS](https://git-lfs.com) (the model is 94 MB).

```bash
git lfs install
git clone https://github.com/saad-waseem7/AgroScan.git
cd AgroScan
git lfs pull

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # optional, only for the assistant
python app.py
```

Open the address printed in the terminal (by default http://127.0.0.1:7860).

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | For the assistant | Key from https://console.groq.com/keys |
| `GROQ_MODEL` | No | Overrides the default `openai/gpt-oss-20b` |

Without a key, classification still works. Without the model file, the app starts and
explains the problem when you press Analyze.

## Measured behaviour

The saved training history (`models/training_hist.json`) ends at **95.08% validation
accuracy** and 97.07% training accuracy after 10 epochs.

A classifier-only check on 1,520 PlantVillage colour images (40 per class), before the
app's image-quality gate:

| Measure | Result |
| --- | --- |
| Classifier accuracy, before the image gate | 95.3% |
| Same images with nearest-neighbour resizing | 82.6% |
| Images scoring at least 0.70, before the image gate | 90.3% |
| Accuracy on those images, before the image gate | 98.4% |
| Images rejected by the leaf filter | 0.8% |

Weakest classes in that sample: Tomato late blight (70%) and Tomato target spot (75%).

**Read these figures narrowly.** The model was trained on a dataset derived from
PlantVillage, so many sampled images were probably seen in training. This is a consistency
check, not a held-out test. These classifier figures include images the app would reject
before inference. The evaluation script also reports accuracy and score coverage on the
subset accepted by the leaf filter. The filter thresholds were chosen using this sample.

Reproduce it with any folder that has one subfolder per class:

```bash
python scripts/evaluate.py path/to/PlantVillage-Dataset/raw/color --per-class 40
```

The sample used the raw colour images from
https://github.com/spMohanty/PlantVillage-Dataset. The script picks files with a seeded
random generator, so a full copy of the dataset gives a different 1,520 images.

## Limitations

- **Field photos will do much worse.** Training images show single leaves on plain
  backgrounds. [Mohanty et al. (2016)](https://doi.org/10.3389/fpls.2016.01419) found that
  accuracy of PlantVillage-trained models fell to about 31% on images taken under other
  conditions. This model has not been tested on field photos.
- **It cannot say "none of these".** Unsupported crops, other diseases, pests and nutrient
  problems are forced into one of the 38 classes, sometimes with a very high score.
- **The leaf filter is not a leaf detector.** It accepted 6 of 20 non-leaf sample images
  from `skimage.data` (`astronaut`, `chelsea`, `coffee`, `immunohistochemistry`, `retina`,
  `logo`), which include a portrait, a cat and a cup of coffee.
- **Scores are not calibrated.** The 0.70 cutoff is a user-interface heuristic, not a
  validated confidence threshold. It does not establish that a result is correct, and
  confident wrong answers remain possible.
- **Training is not reproducible.** The training code, data split and per-class test
  metrics are not in this repository. The
  [Kaggle dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
  is augmented, so copies of one photo may appear in both training and validation, which
  would inflate the validation figure. This has not been checked.
- **Treatment text has not been reviewed by an agronomist.** It includes copper and sulfur
  products, which are not "chemical-free" and can damage some plants.
- **Local use only.** There is no authentication or rate limiting. Do not publish it (for
  example with `share=True`) using your own API key.

The reports in `docs/` are historical coursework and were not updated. Several of their
per-epoch and per-class figures are estimates or differ from
`models/training_hist.json`. Do not cite them as measured results.

## Project layout

```text
app.py               Gradio interface
core/vision.py       Decoding, validation, leaf filter, preprocessing
core/inference.py    Model loading and classification
core/treatments.py   Treatment data validation
core/chat.py         Groq client
data/                Treatment suggestions
models/              Model and training history (Git LFS)
scripts/evaluate.py  Evaluation on a labelled image folder
tests/               Test suite
```

## Development

```bash
pip install -r requirements-dev.txt
pytest                      # one test needs the real model and skips without it
ruff check . && ruff format --check .
mypy app.py core scripts
```
