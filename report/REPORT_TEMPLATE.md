# Assignment 2 Report - Semantic Segmentation

## 1) Dataset Selection and Preprocessing

### 1.1 Candidate dataset comparison and final choice

The assignment allowed two options:

- Oxford-IIIT Pet Dataset
- BUSI Breast Ultrasound Dataset

I selected **Oxford-IIIT Pet** for the following reasons:

1. The assignment requires a subset of at least 1000 images. Oxford-IIIT Pet satisfies this comfortably, while BUSI is typically much smaller in its standard public form.
2. Oxford provides pixel-level trimap masks and diverse object boundaries (fur, ears, tails), which makes it suitable for comparing overlap-based losses against boundary-aware losses.
3. The model comparison in this assignment depends on stable training behavior and fair metric comparison. Oxford gives enough variation and sample count for that purpose.

### 1.2 Dataset size and split policy

- Dataset used: Oxford-IIIT Pet
- Subset size used: 1000 images (fixed seeded subset)
- Seed: 42
- Train/Validation/Test split:
  - Train: 70%
  - Validation: 15%
  - Test: 15%

The same split policy was used for every model (A, B, C, D) to ensure fair comparison.

### 1.3 Preprocessing pipeline

The preprocessing was identical across all models except where the loss required extra label channels:

- Resize:
  - Images and masks resized to 128x128
  - Bilinear interpolation for images
  - Nearest-neighbor interpolation for masks
- Image normalization:
  - Pixel values scaled to [0, 1]
- Mask binarization:
  - Oxford trimap classes: 1 (pet), 2 (background), 3 (outline)
  - Foreground was defined as pet + outline (classes 1 and 3)
- No heavy augmentation was used so the observed differences are mainly due to losses, not augmentation strategy.

For the HD95-inspired model only, label packing included:
- binary mask
- foreground distance proxy map
- background distance proxy map

These additional channels were used directly by the boundary-aware loss.

## 2) Segmentation Architecture

### 2.1 Base model

All four models used the same **small U-Net** architecture to isolate the effect of the loss function.

### 2.2 Encoder-decoder structure

- Encoder:
  - ConvBlock(3->32)
  - ConvBlock(32->64)
  - ConvBlock(64->128)
  - Bottleneck ConvBlock(128->256)
  - Max pooling between levels
- Decoder:
  - Upsample + skip concat + ConvBlock(256+128->128)
  - Upsample + skip concat + ConvBlock(128+64->64)
  - Upsample + skip concat + ConvBlock(64+32->32)
- Output:
  - 1x1 convolution to produce a single-channel logit map
  - Sigmoid applied at evaluation time for probability masks

### 2.3 Why this architecture

This U-Net is compact enough to train in reasonable time on CPU while still preserving multi-scale features and skip-connected high-resolution details, which are important for segmentation boundaries and region overlap.

## 3) Loss Functions and Model Definitions

### 3.1 Model A: Dice loss

Dice loss optimizes direct overlap:

L_dice = 1 - ((2 * intersection + eps) / (sum(y_true) + sum(y_pred) + eps))

Expected behavior:
- strong region overlap optimization
- robust to foreground/background imbalance
- may be less sensitive to boundary localization than explicit boundary-aware losses

### 3.2 Model B: HD95-inspired differentiable loss

Model B used the assignment-defined formulation:

- pos_term = dt_fg * softplus(-logits)
- neg_term = dt_bg * softplus(logits)
- loss = mean(pos_term + neg_term)

Why this matters:
- approximates boundary-sensitive HD95 intuition
- remains differentiable and trainable end-to-end
- penalizes spatial errors according to boundary distance information

### 3.3 Model C: Tversky loss (custom loss choice)

I chose **Tversky loss** as Model C:

L_tversky = 1 - ((TP + eps) / (TP + alpha*FP + beta*FN + eps))

with:
- alpha = 0.7
- beta = 0.3

Why Model C is Tversky:
1. It generalizes Dice and allows explicit control over FP/FN trade-off.
2. In segmentation, different penalties for false positives and false negatives can improve practical mask quality.
3. It serves as a strong overlap-focused baseline that is still different from pure Dice, making the comparison meaningful.

### 3.4 Model D: Combined loss

Model D used the combined form:

L_combined = alpha * L1 + beta * L2

with:
- alpha = 0.5
- beta = 0.5

Selected losses:
- L1 = B_hd95_inspired
- L2 = C_tversky

Why these two were used:
1. They were selected from A-C by aggregate ranking over Dice, IoU, and HD95.
2. This pairing combines boundary-aware supervision (Model B) with overlap optimization and FP/FN balancing (Model C).
3. Equal weighting was chosen as a neutral starting point without over-prioritizing either component.

## 4) Quantitative Results (Dice, IoU, HD95)

Measured on the same test split:

- Model A (Dice): Dice 0.8330, IoU 0.7330, HD95 22.2421
- Model B (HD95-inspired): Dice 0.8484, IoU 0.7562, HD95 19.4012
- Model C (Tversky): Dice 0.8365, IoU 0.7372, HD95 19.4469
- Model D (Combined): Dice 0.8432, IoU 0.7437, HD95 19.8323

Best per metric:
- Best Dice: Model B
- Best IoU: Model B
- Best HD95 (lowest): Model B

## 5) Training Behavior and Convergence Analysis

Figures used:
- outputs/figures/loss_curves.png
- outputs/figures/dice_metric_tf_curves.png
- outputs/figures/iou_metric_tf_curves.png

Observed behavior:
1. All models converged without divergence or unstable collapse.
2. Dice and IoU trends generally improved over training, indicating successful learning for all four settings.
3. Model B and Model C converged to lower HD95 than Model A, consistent with their design.
4. Model D remained stable and competitive, but did not exceed Model B in final quantitative performance.

On early stopping:
- Early stopping was enabled to avoid under/overtraining imbalance between models and to restore best validation behavior.

## 6) Visual Comparison of Predictions

Qualitative figures:
- outputs/figures/qualitative_example_1.png
- outputs/figures/qualitative_example_2.png
- outputs/figures/qualitative_example_3.png

Each figure includes:
- input image
- ground-truth mask
- predicted masks for all four models

Coverage requirement:
- The assignment asks for at least 2-3 examples per model.
- Since each figure displays all models, each model appears in all three examples, satisfying the requirement.

Visual trends:
1. Model B typically provides cleaner boundaries than Model A.
2. Model C is close to Model B on edges but slightly behind in region overlap metrics.
3. Model D is visually strong but does not consistently beat Model B in sharpness/overlap on all samples.

## 7) Discussion (Required Points)

### 7.1 Which loss performed best overall

Model B (HD95-inspired) performed best overall because it achieved the top Dice and IoU while also giving the lowest HD95.

### 7.2 Best boundary accuracy

Model B had the lowest HD95 (19.4012), so it had the best boundary accuracy in this experiment.

### 7.3 Best region overlap

Model B had the highest Dice (0.8484) and IoU (0.7562), so it also led region overlap.

### 7.4 Training stability

All models were trainable and convergent. No model showed catastrophic instability. The boundary-aware and hybrid setups remained stable under the selected hyperparameters.

### 7.5 Trade-offs between overlap-based and boundary-aware losses

- Model A (Dice) gave good overlap but weaker HD95.
- Model B improved both overlap and boundary in this setup.
- Model C gave a balanced overlap approach with better boundary behavior than Dice, but still slightly behind Model B overall.

### 7.6 Did combined loss improve over individual losses?

Model D improved over Model A, but it did not outperform Model B in final metrics.

### 7.7 Was Model D selection/weighting justified?

Yes. Choosing B + C was justified by metric ranking and by complementary objectives (boundary sensitivity + overlap balancing). The chosen equal weights were reasonable and stable, even though they were not globally optimal versus Model B.

### 7.8 Do reported conclusions match actual numbers and figures?

Yes. The conclusions are directly consistent with:
- quantitative metrics in outputs/report_assets/metrics_comparison.csv
- curve figures in outputs/figures/*.png
- qualitative masks in outputs/figures/qualitative_example_*.png

## 8) Conclusion

This study shows that in this Oxford-IIIT Pet subset, the HD95-inspired boundary-aware loss produced the strongest overall segmentation quality. It improved both overlap and boundary metrics compared with pure Dice and also outperformed the tested combined-loss setup.

Practical takeaway:
- For this assignment setting, prioritizing boundary-aware supervision is effective.
- Combined losses remain useful, but their weights likely need additional tuning to beat the best individual boundary-aware loss.

## 9) Team Information

- Name: Kareem Ahmed Hashem
- ID: 52-0892
- Tutorial group: 9

## Final checklist confirmation

- Model A/B/C/D are fully explained.
- Model C selection and Model D combination rationale are justified.
- Discussion conclusions match generated numbers and visual evidence.

