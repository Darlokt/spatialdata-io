"""Register post-run H&E and immunofluorescence images for Atera and Xenium.

The reader selects the files and destination frame. An Explorer matrix
or matching landmarks place the image on the full-resolution DAPI grid.
The registration changes the image transformation without resampling
the pixels. Unregistered images keep the frame supplied by the reader.

References
----------
- `Image Alignment in 10x Explorer
  <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
"""
