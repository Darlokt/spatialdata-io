"""Check 10x file versions and register post-run images for Atera and Xenium.

The reader selects the stains and destination frame. Discovery pairs each
TIFF with its matching matrix or landmarks on the full-resolution DAPI grid.
The registration changes the image transformation without resampling
the pixels. Unregistered images keep the frame supplied by the reader.

References
----------
- `Image Alignment in 10x Explorer
  <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
"""
