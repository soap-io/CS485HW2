# CS485 HW2: Image Segmentation - Classical Methods vs SAM

## Project Overview

This project compares classical image segmentation methods with the modern Segment Anything Model (SAM) on three selected images. The goal is to understand the differences between traditional vision pipelines and large pretrained foundation models.

## Dataset

Three images have been selected and are located in the `CVHW2 images/` directory:

1. **flowers.jpg** - Simple image with clear foreground object
   - Ground truth mask: `flowersLabels.json`
   - Difficulty: Simple
   - Contains: Flowers with relatively clear background separation

2. **girrafe.jpg** - Challenging image with texture and background clutter
   - Ground truth mask: `girrafeLabels.json`
   - Difficulty: Challenging
   - Contains: Animal with complex background

3. **Lady.jpg** - Challenging image with complex boundaries and lighting
   - Ground truth mask: `LadyLabels.json`
   - Difficulty: Challenging
   - Contains: Portrait with varied lighting and boundary complexity

### Ground Truth Masks

The ground truth masks are provided as JSON files (labelImg format) containing polygon annotations. The code automatically converts these polygons to binary masks for evaluation.

## Methods Implemented

### Classical Segmentation Methods

1. **Otsu Thresholding**
   - Automatic threshold selection based on image histogram
   - Simple and computationally efficient
   - Works well for images with bimodal intensity distribution
   - Parameter: Gaussian blur kernel (5×5)

2. **GrabCut**
   - Interactive segmentation algorithm
   - Uses min-cut optimization with Gaussian mixture models
   - More sophisticated than Otsu, requires initialization
   - Automatically initializes with a bounding box around center region
   - Parameter: 5 iterations (configurable)

### Modern Foundation Model

**Segment Anything Model (SAM)**
- Pre-trained foundation model by Meta AI
- Trained on 11M masks across diverse objects and scenes
- Supports multiple prompt types: points, boxes, and text descriptions
- Vision transformer (ViT) backbone with prompt encoder
- This implementation uses: `vit_b` (base model) - balance of speed and accuracy

**SAM Prompt Variants Tested:**
- Point prompts: 3 points (center and two quadrant points)
- Box prompts: Bounding box around center 60% of image

## Evaluation Metrics

Two standard metrics are computed for all methods:

### Intersection over Union (IoU)
$$\text{IoU} = \frac{\text{Intersection}}{\text{Union}} = \frac{|P \cap G|}{|P \cup G|}$$

Where:
- P = Predicted mask
- G = Ground truth mask
- Range: [0, 1], higher is better

### Dice Score (F1 Score)
$$\text{Dice} = \frac{2 \times |P \cap G|}{|P| + |G|}$$

Where:
- P = Predicted mask
- G = Ground truth mask
- Range: [0, 1], higher is better
- Emphasizes true positives more than IoU

## Project Structure

```
CS485HW2/
├── README.md                          # This file
├── Slater_Enzo_485_hw2.ipynb         # Main notebook with all code
├── CVHW2 images/                     # Image and mask directory
│   ├── flowers.jpg
│   ├── flowersLabels.json
│   ├── girrafe.jpg
│   ├── girrafeLabels.json
│   ├── Lady.jpg
│   └── LadyLabels.json
└── [outputs]/                         # Generated visualizations (created by notebook)
    ├── comparison_figures/
    ├── individual_masks/
    └── evaluation_results.csv
```

## Usage

### Prerequisites

```bash
pip install opencv-python
pip install matplotlib
pip install numpy
pip install torch
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### Running the Notebook

1. Open `Slater_Enzo_485_hw2.ipynb` in Jupyter or Google Colab
2. Execute cells sequentially from top to bottom
3. The notebook will:
   - Load images and ground truth masks
   - Apply classical methods (Otsu, GrabCut)
   - Run SAM with point and box prompts
   - Compute IoU and Dice scores
   - Generate comparison visualizations
   - Provide qualitative analysis

### Device Configuration

The code automatically detects GPU availability:
- **GPU Available**: SAM runs on CUDA (fast)
- **GPU Not Available**: SAM runs on CPU (slower, ~30-60 seconds per image)

To force CPU usage, modify the device line:
```python
device = "cpu"  # Change from "cuda" if needed
```

## Results

### Expected Findings

Based on the images and methods:

1. **Otsu Thresholding**
   - Fast but limited
   - Works well on flowers (simple case)
   - Struggles with giraffe and lady (complex backgrounds)

2. **GrabCut**
   - Better than Otsu for complex images
   - Still requires good initialization
   - Moderate computational cost

3. **SAM (Point Prompts)**
   - General purpose segmentation
   - Performance varies with prompt placement
   - More sensitive to where points are placed

4. **SAM (Box Prompts)**
   - More constrained and stable than points
   - Often best overall performance
   - Less prompt tuning needed

## Key Observations

### Strengths of Classical Methods
- Fast execution, even on CPU
- Minimal memory requirements
- Deterministic and interpretable
- Good for simple, well-defined tasks

### Limitations of Classical Methods
- Require careful parameter tuning per image/domain
- Fail on complex textures, shadows, occlusions
- Limited to specific feature types
- No semantic understanding of objects

### Strengths of SAM
- Generalizes across diverse object categories
- Works with minimal prompts (no training needed)
- Handles complex images well
- Flexible prompt interface

### Limitations of SAM
- High computational cost (GPU recommended)
- Slower inference (~30-60s per image on CPU)
- May fail on thin structures or ambiguous boundaries
- Can be sensitive to prompt quality

## Important Implementation Details

### JSON Mask Parsing
The JSON masks from labelImg are converted to binary masks using:
```python
cv2.fillPoly(mask, [polygon_points], 1)
```

This creates filled polygons for each annotated region.

### SAM Inference
- Model: `vit_b` (Vision Transformer Base)
- Checkpoint automatically downloaded on first run
- Multimask output enabled (returns 3 masks, best selected)
- Point labels: All input points marked as foreground (label=1)

### Evaluation
- Metrics computed pixel-wise
- Masks binarized to 0/1 before comparison
- No spatial weighting applied to metrics

## Discussion and Analysis

### When to Use Each Method

**Use Classical Methods When:**
- Deploying on low-resource devices (mobile, embedded)
- Speed is critical (real-time processing needed)
- Objects have consistent, distinct features
- Training data is limited

**Use SAM When:**
- Accuracy and generalization are priorities
- Diverse object categories in deployment
- Limited prompt-specific training possible
- Computational resources available

### Future Improvements

1. **Hybrid Approaches**: Combine SAM embeddings with classical optimization
2. **Fine-tuning**: Adapt SAM to specific domains with limited data
3. **Efficiency**: Optimize SAM for mobile/edge devices
4. **Interactive Refinement**: Build user interfaces for iterative prompt tuning

## Assignment Checklist

- [x] Image Selection (3 images: 1 simple, 2 challenging)
- [x] Ground Truth Masks (created for all 3 images)
- [x] Classical Methods (Otsu + GrabCut)
- [x] SAM Implementation (point and box prompts)
- [x] Quantitative Evaluation (IoU + Dice)
- [x] Qualitative Comparison (visualizations)
- [x] Written Analysis (answers to assignment questions)
- [x] Code Quality (documented, organized, runnable)
- [ ] PDF Report (to be generated separately)

## References

- **SAM**: Kirillov et al., "Segment Anything", Meta AI, 2023
- **OpenCV**: https://opencv.org/
- **GrabCut**: Rother et al., "GrabCut: Interactive Foreground Extraction", SIGGRAPH 2004
- **Otsu Thresholding**: Otsu, "A Threshold Selection Method from Gray-Level Histograms", IEEE 1979

## Notes

- Deadline: April 27, 2026, 23:59
- Submit to Canvas with all required files
- SAM model checkpoint (~375 MB) downloaded on first run
- Total runtime: ~5-10 minutes on GPU, ~15-30 minutes on CPU

---

**Author**: Enzo Slater  
**Course**: CSE 485 - Computer Vision  
**Semester**: Spring 2026

