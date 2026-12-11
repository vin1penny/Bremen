# Original published figures for Chapter 3

[Open the illustrated PDF](preprocessing-examples.pdf). The separate files are in [source-images/](source-images/). Documentation figures are copies of the published files. The two arXiv extracts reproduce the original labelled figures from the cited pages.

Each source below identifies the figure to credit when using it in the thesis. Page numbers in the guide refer to the PDF above.

## Local contrast with CLAHE

§3.1.1 · Guide page 1

Compare the face of the statue across the three views. Global equalisation brightens the room but washes out the face. The local adjustment preserves more facial detail. OpenCV uses an 8 × 8 grid and a clip limit of 2.0 on a greyscale image.

OpenCV 4.13, “Histograms – 2: Histogram Equalization”, CLAHE section.

[clahe-original-and-global.jpg](source-images/clahe-original-and-global.jpg) · [clahe-local-result.jpg](source-images/clahe-local-result.jpg)

[OpenCV tutorial](https://docs.opencv.org/4.13.0/d5/daf/tutorial_py_histogram_equalization.html)

Original image or figure: [clahe-original-and-global.jpg](https://docs.opencv.org/4.13.0/clahe_1.jpg) · [clahe-local-result.jpg](https://docs.opencv.org/4.13.0/clahe_2.jpg)

## Gamma darkening

§3.1.1 · Guide page 2

The first two columns show the original lunar surface and the result with exponent 2. The middle image has darker midtones, which also shift left in its histogram. The third column shows a separate logarithmic transform.

scikit-image, “Gamma and log contrast adjustment”. The source code sets the exponent to 2.

[gamma-darkening.png](source-images/gamma-darkening.png)

[scikit-image gallery example](https://scikit-image.org/docs/stable/auto_examples/color_exposure/plot_log_gamma.html)

Original image or figure: [gamma-darkening.png](https://scikit-image.org/docs/stable/_images/sphx_glr_plot_log_gamma_001.png)

## Gamma brightening

§3.1.1 · Guide page 3

Look at the shaded building in the left and right halves of the photograph. OpenCV uses exponent 0.4 to lift midtones. On the curve plot, a curve above the diagonal brightens a pixel and one below it darkens it. In this thesis the exponent is 1/γ, so the project setting γ = 1.2 brightens the image.

OpenCV 4.13, “Changing the contrast and brightness of an image!”. Photograph by Visem, CC BY-SA 3.0, as credited by OpenCV.

[gamma-brightening.jpg](source-images/gamma-brightening.jpg) · [gamma-curves.png](source-images/gamma-curves.png)

[OpenCV tutorial](https://docs.opencv.org/4.13.0/d3/dc1/tutorial_basic_linear_transform.html) · [Photograph licence](https://creativecommons.org/licenses/by-sa/3.0/)

Original image or figure: [gamma-brightening.jpg](https://docs.opencv.org/4.13.0/Basic_Linear_Transform_Tutorial_gamma_correction.jpg) · [gamma-curves.png](https://docs.opencv.org/4.13.0/Basic_Linear_Transform_Tutorial_gamma.png)

## Bicubic enlargement and FSRCNN

§3.1.2 · Guide page 4

Compare the original and bicubic panels in the top row with FSRCNN at bottom right. The coloured wing markings and black veins make the differences between the reconstructions visible. The authors show 3× enlargement here. The thesis uses 2×.

Chao Dong, Chen Change Loy and Xiaoou Tang, “Accelerating the Super-Resolution Convolutional Neural Network”, ECCV 2016, Fig. 8, p. 15. All eight original panels and their labels are included.

[bicubic-and-fsrcnn-fig8.png](source-images/bicubic-and-fsrcnn-fig8.png)

[Original paper, Fig. 8](https://arxiv.org/pdf/1608.00367#page=15)

Original image or figure: [bicubic-and-fsrcnn-fig8.png](https://arxiv.org/pdf/1608.00367#page=15)

## Non-local means denoising

§3.1.3 · Guide page 5

The upper panel contains added noise. In the lower panel the flat blue area is smoother and the boundary of the pale oval remains visible. This is OpenCV’s single-image colour example. The tutorial reports input noise with a standard deviation of 25.

OpenCV 4.13, “Image Denoising”, section on fastNlMeansDenoisingColored. OpenCV credits the IPOL non-local means demonstration for its test image.

[non-local-means.jpg](source-images/non-local-means.jpg)

[OpenCV tutorial](https://docs.opencv.org/4.13.0/d5/d69/tutorial_py_non_local_means.html) · [Buades, Coll and Morel, IPOL demonstration](https://www.ipol.im/pub/art/2011/bcm_nlm/)

Original image or figure: [non-local-means.jpg](https://docs.opencv.org/4.13.0/nlm_result1.jpg)

## Bilateral filtering

§3.1.3 · Guide page 6

Compare the texture inside each coloured strip with the sharp boundary between strips. The filtered panel smooths pixels of similar colour while giving less weight to pixels across a strong edge.

OpenCV 4.13, “Smoothing Images”, section 4, Bilateral Filtering. Its example uses diameter 9 and both sigmas at 75.

[bilateral-filter.jpg](source-images/bilateral-filter.jpg)

[OpenCV tutorial, bilateral filtering](https://docs.opencv.org/4.13.0/d4/d13/tutorial_py_filtering.html)

Original image or figure: [bilateral-filter.jpg](https://docs.opencv.org/4.13.0/bilateral.jpg)

## Unsharp masking

§3.1.3 · Guide page 7

Start at the crater rim near the top of each panel. Its light and dark edges become stronger as the sharpening settings change. The original is at top left. The other three panels retain the radius and amount labels from the documentation.

scikit-image, “Unsharp masking”, original four-panel lunar example.

[unsharp-mask.png](source-images/unsharp-mask.png)

[scikit-image gallery example](https://scikit-image.org/docs/stable/auto_examples/filters/plot_unsharp_mask.html)

Original image or figure: [unsharp-mask.png](https://scikit-image.org/docs/stable/_images/sphx_glr_plot_unsharp_mask_001.png)

## Wiener motion deblurring

§3.1.4 · Guide page 8

The red boxes locate two moving cars. Each enlarged number plate is shown before and after restoration. The black car uses a horizontal 125-pixel kernel. The white car uses 78 pixels at 15°. The direction and length are chosen separately for each car.

Vladislav Karpushin, “Motion Deblur Filter”, OpenCV 4.13, Result section.

[motion-blur-input.jpg](source-images/motion-blur-input.jpg) · [motion-deblur-black-car.jpg](source-images/motion-deblur-black-car.jpg) · [motion-deblur-white-car.jpg](source-images/motion-deblur-white-car.jpg)

[OpenCV motion deblur tutorial](https://docs.opencv.org/4.13.0/d1/dfd/tutorial_motion_deblur_filter.html)

Original image or figure: [motion-blur-input.jpg](https://docs.opencv.org/4.13.0/motion_original.jpg) · [motion-deblur-black-car.jpg](https://docs.opencv.org/4.13.0/black_car.jpg) · [motion-deblur-white-car.jpg](https://docs.opencv.org/4.13.0/white_car.jpg)

## Overlapping tiles

§3.1.5 · Guide page 9

Use the lower diagram to follow a slice through inference. A small region is enlarged, processed, then mapped back to the original image, where overlapping detections can be merged. The upper diagram illustrates the authors’ separate fine-tuning procedure.

Fatih Cagatay Akyon, Sinan Onur Altinuc and Alptekin Temizel, “Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection”, ICIP 2022, Fig. 2, PDF p. 2.

[tiling-sahi-fig2.png](source-images/tiling-sahi-fig2.png)

[Original paper, Fig. 2](https://arxiv.org/pdf/2202.06934#page=2)

Original image or figure: [tiling-sahi-fig2.png](https://arxiv.org/pdf/2202.06934#page=2)

## Colour selection for the jersey filter

§3.1.6 · Guide page 10

Read the three panels from left to right. OpenCV selects a blue object by colour, shows the resulting binary mask, and uses the mask to retain the selected pixels. This illustrates the selection step. The jersey method uses a soft Lab-distance mask to blend contrast and chroma changes.

OpenCV 4.13, “Changing Colorspaces”, Object Tracking example. The source operates in HSV. Gerke et al., Fig. 2, give a separate football example of extracting player colours.

[colour-selection-mask.jpg](source-images/colour-selection-mask.jpg)

[OpenCV object-colour mask](https://docs.opencv.org/4.13.0/df/d9d/tutorial_py_colorspaces.html) · [Gerke et al., football player colour features](https://doi.org/10.1109/VCIP.2013.6706424)

Original image or figure: [colour-selection-mask.jpg](https://docs.opencv.org/4.13.0/frame.jpg)

## Combining gamma, CLAHE and sharpening

§3.1.7 · Guide page 11

Trace the arrows from the original grapevine leaves (A) to the enhanced image (E). Li et al. apply CLAHE, unsharp masking, then gamma correction. The scouting experiment brightens with gamma first, applies CLAHE second and sharpens last. The figure illustrates the three operations in a published application.

Chunyang Li et al., “Lightweight detection of grapevine downy mildew using UAV based on image information enhancement and adaptive dual-path fusion attention”, BMC Plant Biology 26, 16, Fig. 3. Original figure reproduced unmodified under CC BY-NC-ND 4.0.

[combined-filters-li-fig3.png](source-images/combined-filters-li-fig3.png)

[Original paper, Fig. 3](https://doi.org/10.1186/s12870-025-07849-0) · [Figure licence](https://creativecommons.org/licenses/by-nc-nd/4.0/)

Original image or figure: [combined-filters-li-fig3.png](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1186%2Fs12870-025-07849-0/MediaObjects/12870_2025_7849_Fig3_HTML.png)

### Two-filter controls

The experiment also tests gamma then CLAHE (guide pp. 1 and 3), gamma then unsharp masking (pp. 3 and 7), and CLAHE then unsharp masking (pp. 1 and 7). The individual figures illustrate their components. Li et al. show the CLAHE-to-unsharp stage within their full sequence (p. 11). No sourced figure in this collection reports the outputs of the three exact scouting ablations.
