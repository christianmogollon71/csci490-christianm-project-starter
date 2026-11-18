# Project title

**Author:** Christian Mogollon · CSCI 490-B9 Deep Learning, NIU, Fall 2026

**AI tool use:** Used OpenCode with DeepSeek model for help writing level 0 file and github.

## 1. Task

The task is to build an image-classification model that identifies the artistic style of a painting.
Input would be a resized, digital image of a painting. The output would be one of five styles: Realism, Impressionism, Cubism, Abstract Expressionism, or Expressionism.

## 2. Motivation

This model could be used in an app or website where somebody submits a painting recieves a predicted style.
It could help students explore different art styles or even organize a digital art collection.
The hard part could be identifying a painting with multiple art styles. Another challenge would be making sure the model learns the
characteristics of each style rather than memorizing individual artists.

## 3. Data

The data comes from a WikiArt dataset on Hugging Face, which contains art work images labaled by style. 
I plan on using 1000 images from each art style, for a total of 5,000 images. I would split the data
70% training, 15% validation, and 15% testing. For level 3 experiment, I would also create an 
artist-disjoint split, keeping each artist's paintings in only one partition to test if the model
can recognize styles from unknown artists.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Abstract_Expressionism | 14 | 3 | 3 |
| Cubism | 14 | 3 | 3 |
| Expressionism | 14 | 3 | 3 |
| Impressionism | 14 | 3 | 3 |
| Realism | 14 | 3 | 3 |
| **total** | 70 | 15 | 15 |

Three examples of each class are in [samples.md](samples.md).
Data_check was written based on my own level0 work. I noticed it had multiple artists that were in the same style.
Going forward I will have to cap how art from the same artist can be in one style. 

## 4. Method

**Level 0 result** (from `results/level0_wikiart_val.json` and `results/level0_wikiart_test.json`):

| Model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Level 0: logistic regression on 32×32 pixels | 0.60 | 0.333 |

**Plan for the next levels.** For each, the number you expect:

| Level | Model | Expected accuracy on validation |
|---|---|---:|
| 1 | small CNN trained from scratch | 0.55 |
| 2 | pretrained Vision Transformer, fine-tuned | 0.75 |
| 3 | see question below | – |

**Level 3 question:**

My question is wether an art-style classifier generalizes to previously unseen artists, or does its 
performance depend on seeing other paintings by the same artists during training.
I will answer it by keeping a limit on how much art from one artist is allowed per style so that the
model does not only see mainly one artist. Later I will throw in art from a new artist and see if 
it can distinguish the proper style.

## 5. Evaluation

I score every model on validation with accuracy, macro-F1 and the confusion matrix in style-name order, and evaluate the test split once after the settings are final. Success means clearly beating chance (0.20) and the Level 0 baseline, with macro-F1 close to accuracy and every style predicted at least sometimes.

## 6. Plan

| Week | What I will do |
|---|---|
| 11/2 – 11/8 | Work on project topic |
| 11/9 – 11/15 | Finish project proposal, level0 and README |
| 11/16 – 11/22 | Train a small CNN using the resized painting images (progress report 11/19: Level 1) |
| 11/23 – 11/29 | Begin work on Colab |
| 11/30 – 12/3 | Fine-tune a pretrained Vision Transformer and prepare presentation (presentation: Level 2) |

## 7. Progress report (Level 1)

<!-- Fill in for the progress report. See docs/project_part2_progress_report.pdf. -->

**What I built.** <the model: input, layers, number of parameters, the settings you chose on validation and the values you tried>

**How it compares.** <against Level 0 and against the number you expected; look past the average (confusion matrix,
per-class recall, or which queries it gets right); include your figure from `figures/`>

**What works, what does not.** <what you tried and what happened, including what did not help>

**What I will change.** <your Level 2 model, and your Level 3 question, revised if Level 1 taught you something>

## Results

| Level | Model | Validation accuracy | Test accuracy | Results file |
|---|---|---:|---:|---|
| 0 | logistic regression on 32×32 pixels | 0.60 | 0.333 | `results/level0_wikiart_val.json`, `results/level0_wikiart_test.json` |

## How to run

```
pip install -r requirements.txt
python data_check.py           # data counts and samples.md
python level0_wikiart.py       # level 0 on validation
python level0_wikiart.py --test  # level 0 on test, once
```

## Data source

WikiArt images from the `huggan/wikiart` dataset on Hugging Face, subset to five styles by
`scripts/download_selected_styles.py`. MustCite-Mini (a subset of the MustCite corpus of AI/ML papers,
https://mustcite.com) is still in `data/` for reference; see `data/README.md`.

## Public Solutions
1. mbellitti/wikiart-classifier

WikiArt classification project using VGG16 pretrained on ImageNet, followed by fully connected classification layers. Their project discusses style, genre, and artist classification and reports 49% accuracy for its style-classification task. They collected their own WikiArt dataset

What I will do different: Focus on five specific styles : Realism, Impressionism, Cubism, Abstract Expressionism, and Expressionism.
I will compare a color-histogram logistic regression baseline, a small CNN trained from scratch, and a pretrained Vision Transformer.Main evaluation will keep one artist entirely within a split. Lastly I will will investigate how performance changes between artist-disjoint and random image-level splits, if your professor permits the random-split comparison.

2. YavuzMuratt/wikiart-classification-act

This project uses ResNet50 pretrained on ImageNet to classify WikiArt paintings by style. It freezes the feature-extraction layers and adds custom fully connected layers with dropout. The repository includes image-loading, training, and prediction scripts, and its README describes monitoring training and validation loss and accuracy.

What I will do different: Instead of centering on the project on one pretrained CNN, I will compare single handcrafted features,
small CNN, and pretrained vision transformer. I will report accuracy, macro-F1, per-class results, and confusion matrices.
I will preserve artist metadata and use it to construct artist-disjoint training, validation, and test sets.
Main focus is will concern generalizatoin to unseen artists, not whether a model can predict art styles.
