# Software validation

Environment used: Python 3.12, TensorFlow CPU 2.19.1, Keras 3.15.1, NumPy 2.1.3.

Passed checks:
- 6 unittest tests: exact pixel confusion and metric identities, empty-mask convention, randomly generated mask macro bounds, rounding violations, output shape and probability range for all 9 model variants, Keras save/reload equivalence.
- Default 256×256 model builds for all 9 variants and implementation-derived parameter/MAC counts were exported.
- End-to-end synthetic smoke test: fixed grouped split, training for one epoch on temporary 32×32 artificial data, best checkpoint save and reload, held-out mask evaluation, synchronized inference timing, probability and binary mask export, qualitative/stage activation/Grad-CAM output, measured-results plotting, and independent recalculation of the same metrics from saved probability maps.
- All Python source files compiled; architecture layer shape CSV, model summary and Graphviz SVG exported.
- Manuscript numerical audit regenerated: 48 performance rows, 22 robust violations; 20 ablation pairs, 8 robust violations.

The smoke-test images and scores are deliberately not shipped, and were deleted from temporary storage. These tests demonstrate software functionality only. Genuine biomedical datasets, original author weights and original prediction masks were not supplied. The full 256×256 training runs on biomedical images and V100 FPS measurements were not executed. This reconstruction does not establish the paper's claimed performance.
