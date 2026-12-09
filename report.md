# FER-2013 with custom TensorFlow/Keras components: Final Report

All numbers come from [`results/tables.md`](results/tables.md), which `python evaluate.py` gens
## 1. Design choices

**Data.** I used the Kaggle FER-2013 folder version and kept the official train (28,709) and test (7,178) partitions. Validation is a stratified 10% of train, which gives train/val/test sizes of 25,838 / 2,871 / 7,178. Per-class counts are printed at the start of every run. The classes are very imbalanced: *disgust* has 392 training images, while *happy* has 6,493. The `tf.data` pipeline scales pixels to [0,1] and then caches, shuffles, batches and prefetches. Standardization with the training-set mean and std is the model's first layer, so an exported model takes raw [0,1] pixels. Augmentation is applied to training batches only: RandomFlip(horizontal), RandomRotation(±18°), RandomZoom(10%) and RandomContrast(0.2). For the transfer model, images are converted with `grayscale_to_rgb` and resized to 224×224. `set_seed()` seeds Python, NumPy and TF and enables deterministic ops. Re-running the code reproduces the training curves to every printed digit.

**Custom components** (`components.py`, tested in `test_components.py`):

| Component | Notes |
|---|---|
| `Swish(learnable_beta)` | y = x·σ(βx); when learnable, β = exp(log β) keeps β positive without clipping |
| `HardSwish` | `@tf.custom_gradient` with a hand-written derivative (0 / (2x+3)/6 / 1); matches autodiff to 1e-6 |
| `ResidualConv` | y = x + α·Dropout(BN(Act(Conv(x)))), α = exp(log α) initialised to 0.5, He-normal init; tested under `mixed_float16` |
| `SqueezeExcite2D(r=16)` | GAP → Dense(max(C/r, 4)) → Act → Dense(C) → sigmoid gate |
| `LabelSmoothingCrossEntropy(ε)` | on logits via `log_softmax`; equals Keras' `label_smoothing`; finite loss and gradient at logits ±1e4 |
| `FocalLossMulticlass(γ, α)` | on logits via `log_softmax`, with 1−p computed as `−expm1(log p)`; γ = 0 reduces exactly to CE |
| `MacroF1`, `TopKAccuracy(k)` | streaming (accumulated confusion matrix / mean); match scikit-learn |

**Models.**
- *Baseline CNN* (0.66M params): 4 stages of [Conv-BN-ReLU ×2 → MaxPool → Dropout 0.1] with widths 24/48/96/192, then GAP → Dropout 0.3 → Dense(7).
- *CustomNet* (0.67M params): the same network, except the second conv of each stage is replaced by **ResidualConv + SE**, and the activation is configurable. The plain variant has the same depth and only 1% fewer parameters, so the layer ablation is fair.
- *Transfer*: MobileNetV2 (ImageNet) at 224×224×3 with a GAP → Dropout → Dense(7) head. It is trained for 3 epochs frozen, then 3 epochs fine-tuning the top 40 backbone layers with BatchNorm kept frozen.

**Training.** Every CNN run uses AdamW (lr 1e-3, weight decay 1e-4) with cosine decay to 1% of the initial rate, batch size 128 and 15 epochs. The kept checkpoint is the epoch with the best **validation macro-F1**, because macro-F1 is the metric that treats the rare classes fairly. The test set is never used for selection. The 15-epoch budget is set by the hardware (CPU only, ~2 min/epoch).

## 2. Results (test set, n = 7,178)

| Model | Params | Acc | Macro-F1 | Top-5 | ms/img* |
|---|---|---|---|---|---|
| Baseline CNN (no aug) | 0.66M | **0.633** | **0.599** | 0.986 | 1.6 |
| Augmented CNN | 0.66M | 0.607 | 0.540 | 0.986 | 1.6 |
| CustomNet (Swish + ResidualConv + SE, aug) | 0.67M | 0.623 | 0.569 | 0.986 | 1.9 |
| MobileNetV2 frozen → fine-tuned | 2.27M | 0.455 → 0.584 | 0.368 → 0.492 | 0.984 | 11.3 |

\*Keras, M1 CPU, batch 1, median of 200 runs.

**Ablations.** Each changes one factor. All use CustomNet with augmentation and CE unless stated otherwise.

| Activation | Val F1 | Test acc | Test F1 | | Loss | Test acc | Test F1 | | Layer | Params | Test acc | Test F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReLU | 0.535 | 0.607 | 0.545 | | CE | **0.623** | **0.569** | | with ResConv+SE | 669,541 | **0.623** | **0.569** |
| Swish | 0.561 | **0.623** | **0.569** | | LS (ε=0.1) | 0.622 | 0.553 | | without | 662,815 | 0.615 | 0.550 |
| HardSwish (custom grad) | **0.572** | 0.615 | 0.553 | | Focal (γ=2) | 0.615 | 0.562 | | | | | |

## 3. Takeaways

1. **Smooth activations help.** Swish beats ReLU by +1.6 accuracy and +2.4 F1 points on test. HardSwish gets the best validation F1 and +0.8 test F1 over ReLU. It is piecewise-linear and cheap on mobile hardware, so it is a good trade-off for on-device use.
2. **ResidualConv + SE helps at matched size:** +1.9 test F1 for +1% parameters. The residual path lets each stage refine its features instead of replacing them, and SE reweights channels towards the features that discriminate expressions.
3. **Augmentation hurt within the 15-epoch budget** (−6 F1 points on the plain CNN). Augmented runs end with training F1 only 1–2 points above validation F1 (0.55 vs 0.53 for the augmented CNN), while the non-augmented baseline reaches a 9-point gap (0.69 vs 0.60). The augmented models are therefore underfitting, not overfitting. Augmentation regularizes a model that has not yet fit the data, so it should pay off only with a longer schedule.
4. **The custom losses did not beat CE on macro-F1.** Label smoothing gave the best validation accuracy (0.624) but cut *disgust* F1 from 0.42 to 0.28, because softened targets matter most for the rarest class. Focal loss came within 0.01 F1 of CE. Neither fixes class imbalance on its own; focal loss with α set from inverse class frequencies is the obvious next step.
5. **Transfer learning was weakest on this budget.** Upscaling 48×48 grayscale faces to 224×224 RGB leaves ImageNet features little to work with until the backbone is fine-tuned. Fine-tuning lifted accuracy by 13 points in 3 epochs, but the model is 3.4× larger and 7× slower.

Caveat: these are single-seed runs. Differences under about 1 F1 point (e.g., HardSwish vs Swish on validation) are within run-to-run noise.

## 4. Error analysis

These observations come from the selected model's confusion matrix (`results/confusion_best.png`) and its most confident mistakes (`results/mistakes_best.png`):

- **Negative emotions get confused with each other.** The top confusions are disgust→angry (29.7% of disgust), fear→sad (23.2%), sad→neutral (20.9%), angry→sad (16.8%) and neutral→sad (16.1%).
- **Fear is the hardest class** (recall 0.36). It is also mistaken for surprise: both involve wide eyes and an open mouth.
- **Happy and surprise are easy** (F1 0.84 and 0.77), because smiles and open mouths are strong local cues.
- **Disgust** has high precision (0.68) but low recall (0.41), the typical pattern for a class with only 392 training images.
- **Many confident mistakes are label noise.** Most of the 24 most confident errors are clearly smiling faces labelled *fear*, *neutral* or *surprise*, and two images carry stock-photo watermarks. Human agreement on FER-2013 is only about 65%, so part of the remaining error is in the labels, not the model.

## 5. Recommendation and deployment

Selection by validation macro-F1 picks the **Baseline CNN** (0.601). I recommend shipping it as a **TFLite int8 dynamic-range model**:

| Format | Size | ms/img (1 CPU thread) | Test acc | Test F1 | Top-1 agreement with Keras |
|---|---|---|---|---|---|
| Keras fp32 (`.keras`, includes optimizer state) | 7.72 MB | 1.63 | 0.633 | 0.599 | — |
| **TFLite int8 dynamic-range** | **0.65 MB** | **0.51** | 0.631 | 0.598 | 99.0% |

Quantization costs 0.1 accuracy points and makes the file 12× smaller and the model 3× faster, which suits an on-device kiosk.

**Next steps:**
1. Train for 40–60 epochs. At that length augmentation and the CustomNet blocks should overtake the baseline, since both were still underfitting.
2. Use class-weighted focal loss for *disgust* and *fear*.
3. Run 3 seeds per configuration to put confidence intervals on the ablations.
4. Average predictions over horizontal flips at test time.
