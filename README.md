# Classifying Painting Styles in WikiArt Images

**Author:** Christian Mogollon · CSCI 490-B9 Deep Learning, NIU, Fall 2026

**AI tool use:** Used OpenCode with DeepSeek for help writing and debugging the Level 0 and Level 1 scripts, colab, and github.

## 1. Task

The task is to build an image-classification model that identifies the artistic style of a painting.
Input would be a resized, digital image of a painting. The output would be one of five styles: Realism, Impressionism, Cubism, Abstract Expressionism, or Expressionism.
Example: *Houses at Murnau* by Wassily Kandinsky (1909) → `Expressionism` (see [samples.md](samples.md)).

## 2. Motivation

This model could be used in an app or website where somebody submits a painting recieves a predicted style.
It could help students explore different art styles or even organize a digital art collection.
The hard part could be identifying a painting with multiple art styles. Another challenge would be making sure the model learns the
characteristics of each style rather than memorizing individual artists.

## 3. Data

The data is `Artificio/WikiArt_Full` on Hugging Face: 103,250 paintings in 27 styles, stored as 256×256 images (3.25 GB), with title, artist, date and style for each painting. The dataset card lists no license; the images come from WikiArt.org, whose terms allow non-commercial research use, which covers this course project.

I use 1,000 images from each of five styles (5,000 total), picking them round-robin across artists so one painter cannot dominate a style. The split is artist-disjoint: every painting by an artist is in exactly one split, so related samples stay together and the model cannot memorise an artist seen during training. It is about 70/15/15 and every style has at least 17 different artists in validation and 18 in test; no artist appears in more than one split (all of this is in `results/data_check_wikiart.json`).

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Abstract_Expressionism | 700 | 150 | 150 |
| Cubism | 700 | 150 | 150 |
| Expressionism | 700 | 151 | 149 |
| Impressionism | 699 | 151 | 150 |
| Realism | 700 | 150 | 150 |
| **total** | 3499 | 752 | 749 |

| Class | Train artists | Validation artists | Test artists |
|---|---:|---:|---:|
| Abstract_Expressionism | 91 | 17 | 18 |
| Cubism | 110 | 21 | 20 |
| Expressionism | 200 | 41 | 42 |
| Impressionism | 176 | 38 | 38 |
| Realism | 151 | 29 | 31 |

Three examples of each class are in [samples.md](samples.md). The sample images are committed, small resized copies, because `data/wikiart_selected/` is gitignored.

## 4. Method

**Level 0 result** (from `results/level0_wikiart_val.json` and `results/level0_wikiart_test.json`):

| Model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Level 0: logistic regression on 8×8×8 RGB color histograms | 0.332 | 0.342 |

Macro-F1 is 0.327 on validation and 0.329 on test.

**Plan for the next levels.** For each, the number you expect:

| Level | Model | Expected accuracy on validation |
|---|---|---:|
| 1 | patch MLP trained from scratch | 0.55 |
| 2 | pretrained Vision Transformer, fine-tuned | 0.75 |
| 3 | see question below | – |

**Level 3 question:**

Can the model identify the style of an artist it has never seen, and how much does the evaluation split hide that? I will investigate how the evaluation method affects measured performance by comparing two splits:
- an **artist-disjoint split**, where every validation and test artist is absent from training (the main split used above), and
- a **random image-level split**, where different paintings by the same artist may appear in training, validation and test.

The difference between the two accuracies measures how much the model leans on artists it has already seen. If the random split scores much higher, part of that "style" accuracy is really artist recognition, and only the artist-disjoint number shows whether the model can classify the style of a new painter. I will only use the random split to measure this gap after the settings are fixed on validation; it will not be used to tune the model.

## 5. Evaluation

I score every model on validation with accuracy, macro-F1 and the confusion matrix in style-name order, and evaluate the test split once after the settings are final. Success means clearly beating chance (0.20) and the Level 0 baseline, with macro-F1 close to accuracy and every style predicted at least sometimes.

## 6. Plan

| Week | What I will do |
|---|---|
| 11/2 – 11/8 | Work on project topic |
| 11/9 – 11/15 | Finish project proposal, level0 and README |
| 11/16 – 11/22 | Train a from-scratch neural model (patch MLP) using the resized painting images (progress report 11/19: Level 1) |
| 11/23 – 11/29 | Begin work on Colab |
| 11/30 – 12/3 | Fine-tune a pretrained Vision Transformer and prepare presentation (presentation: Level 2) |

## 7. Progress report (Level 1)

<!-- Fill in for the progress report. See docs/project_part2_progress_report.pdf. -->


**What I built.**

Input was a 64×64 RGB painting with a random  64×64 crop from a 72×72 resize during training.
The model was 8×8 patches (64 tokens), linear embedding to 128 dimensions, learned position embedding, 2 MLP-Mixer blocks (dense patch mixing and channel mixing), mean pooling, linear classifier to 5 styles; 331,397 parameters.
Training was cross-entropy with label smoothing 0.1, AdamW (lr 1e-3, weight decay 1e-3), batch 64, at most 40 epochs, early stopping with patience 8 on validation macro-F1.
Chosen on validation: dropout 0.0, lr 1e-3, weight decay 1e-3.
Tried on validation (seed 0): patch 4/8/16; depth 1/2/3; embedding 128/192; dropout 0/0.2/0.4; lr 1e-3/5e-4/3e-4; weight decay 1e-3/1e-2.

**How it compares.** 

| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Level 0: color histogram + logistic regression | 0.332 | 0.327 | 0.342 | 0.329 |
| Level 1: patch MLP, seeds 0–2 (mean ± std) | 0.436 ± 0.006 | 0.431 ± 0.005 | 0.458 ± 0.008 | 0.454 ± 0.010 |

- Expected validation accuracy: 0.55.
- Figure: `figures/level1_mlp_seed0_loss.png` (seed 0; best epoch 32, validation loss lowest at epoch 16).
- Per-class test results: see the confusion matrices in `results/level1_mlp_seed{0,1,2}_test.json`.

Level 0: val 0.332 accuracy / 0.327 macro-F1; test 0.342 / 0.329.
Level 1: val 0.436 ± 0.006 / 0.431 ± 0.005; test 0.458 ± 0.008 / 0.454 ± 0.010.

It beats level 0 by about +0.10 val and +0.12 test accuracy and chance by about +0.26.
Missed validation accuracy by 0.11.
Test recall is Abstract 0.398, Cubism 0.522, Expressionism 0.306, Impressionism 0.578, Realism 0.484. Expressionism is the failure case
likely due to it being spread across other classes. 
Early stopping chose epoch 32 by macro-F1, but validation loss was lowest at epoch 16 and rose afterward while train loss kept falling.


**What works, what does not.** <the validation tuning values are in `results/level1_mlp_tune_*_val.json`>

What worked: patch-based dense mixing clearly beat a flat MLP over all pixels
What didn't work: dropout 0.4, lr 3e-4 or 5e-4, patch sizes 4 and 16, 3 mixer blocks, and embed 192 were all equal or worse on validation than the chosen setting.
Not enough: the model overfits after ~epoch 16, and Expressionism recall stays around 0.2–0.3 even though training accuracy improves.
Stable: three seeds vary by only ~0.006 val accuracy, so the result is not a lucky seed.

**What I will change.** 

Level 2: fine-tune a pretrained vision transformer . MLP has no convolutional or attention inductive bias and only ~3,500 training images
Level 3: I will keep the artist-disjoint vs random-image-split comparison, but make it more concrete using what Level 1 showed.

**Level 2 note.** I fine-tuned timm's `vit_tiny_patch16_224` (ImageNet-pretrained, 5,525,381 parameters, 12 transformer blocks) for 12 epochs with dropout 0.2, drop-path 0.1 and lr 1e-4, after choosing the setting on validation. Validation accuracy is 0.662 ± 0.004 (macro-F1 0.664 ± 0.004) and test accuracy is 0.702 ± 0.016 (macro-F1 0.702 ± 0.017), against 0.436/0.458 validation/test accuracy for Level 1. Test was evaluated once per seed. Files are `results/level2_vit_seed{0,1,2}_{val,test}.json`, the summary is `results/level2_vit_summary.json`, and the figure is `figures/level2_vit_seed0_loss.png`.

## Results

| Level | Model | Validation accuracy | Test accuracy | Results file |
|---|---|---:|---:|---|
| 0 | logistic regression on 8×8×8 color histograms | 0.332 | 0.342 | `results/level0_wikiart_val.json`, `results/level0_wikiart_test.json` |
| 1 | patch MLP (8×8 patches, 128-d, 2 mixer blocks) | 0.436 ± 0.006 | 0.458 ± 0.008 | `results/level1_mlp_seed{0,1,2}_val.json`, `results/level1_mlp_seed{0,1,2}_test.json`; summary in `results/level1_mlp_summary.json` |
| 2 | pretrained ViT-Tiny (12 blocks, 5,525,381 parameters), fine-tuned | 0.662 ± 0.004 | 0.702 ± 0.016 | `results/level2_vit_seed{0,1,2}_val.json`, `results/level2_vit_seed{0,1,2}_test.json`; summary in `results/level2_vit_summary.json` |

Level 1 macro-F1 is 0.431 ± 0.005 on validation and 0.454 ± 0.010 on test (mean ± standard deviation over seeds 0, 1 and 2).

Level 2 macro-F1 is 0.664 ± 0.004 on validation and 0.702 ± 0.017 on test (mean ± standard deviation over seeds 0, 1 and 2).

## How to run

```
pip install -r requirements.txt
python scripts/download_selected_styles.py  # downloads ~3.25 GB, builds the 5,000-image subset
python data_check.py                        # counts and artists per split
python scripts/make_samples.py              # samples.md and figures/samples/
python level0_wikiart.py                    # level 0 on validation
python level0_wikiart.py --test             # level 0 on test, once
python level1_mlp.py --dropout 0.0 --test --figure figures/level1_mlp_seed0_loss.png  # level 1, seed 0
python level1_mlp.py --seed 1 --dropout 0.0 --test   # level 1, seed 1
python level1_mlp.py --seed 2 --dropout 0.0 --test   # level 1, seed 2
python summarize_level1.py                  # mean ± std across the three seeds
python level2_vit.py --seed 0 --test --figure figures/level2_vit_seed0_loss.png  # level 2, seed 0
python level2_vit.py --seed 1 --test   # level 2, seed 1
python level2_vit.py --seed 2 --test   # level 2, seed 2
python summarize_level2.py                  # mean ± std across the three seeds
```

## Data source

WikiArt images from `Artificio/WikiArt_Full` on Hugging Face, subset to five styles by
`scripts/download_selected_styles.py`. The dataset card declares no license; images come from
WikiArt.org and may be used for non-commercial research. MustCite-Mini (a subset of the MustCite
corpus of AI/ML papers, https://mustcite.com) is still in `data/` for reference; see `data/README.md`.

## Public Solutions
1. mbellitti/wikiart-classifier

WikiArt classification project using VGG16 pretrained on ImageNet, followed by fully connected classification layers. Their project discusses style, genre, and artist classification and reports 49% accuracy for its style-classification task. They collected their own WikiArt dataset

What I will do different: Focus on five specific styles : Realism, Impressionism, Cubism, Abstract Expressionism, and Expressionism.
I will compare a color-histogram logistic regression baseline, a small MLP trained from scratch, and a pretrained Vision Transformer. Main evaluation keeps each artist entirely within one split, so the model is scored on artists it never saw during training.

2. YavuzMuratt/wikiart-classification-act

This project uses ResNet50 pretrained on ImageNet to classify WikiArt paintings by style. It freezes the feature-extraction layers and adds custom fully connected layers with dropout. The repository includes image-loading, training, and prediction scripts, and its README describes monitoring training and validation loss and accuracy.

What I will do different: Instead of centering on the project on one pretrained CNN, I will compare single handcrafted features,
small MLP, and pretrained vision transformer. I will report accuracy, macro-F1, per-class results, and confusion matrices.
I will preserve artist metadata and use it to construct artist-disjoint training, validation, and test sets.
Main focus is will concern generalizatoin to unseen artists, not whether a model can predict art styles.
