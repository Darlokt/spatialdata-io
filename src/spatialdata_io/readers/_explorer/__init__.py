"""Read 10x Explorer registrations shared by Atera and Xenium.

An H&E or immunofluorescence image acquired after the instrument run has
its own pixel grid. Explorer can export a transformation matrix or matching
landmarks for placing that image on the full-resolution DAPI grid. See
`Image Alignment in 10x Explorer
<https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
for the workflow and example data.

The calling reader discovers the image and sidecars, resolves ambiguous
names and chooses the destination coordinate system. Within this package,
``_schemas`` describes the CSV fields, ``alignment`` reads the selected files,
``transforms`` fits and scales registrations, and ``images`` builds the lazy
image with the resulting transformations. An unregistered image keeps the
frame supplied by its reader. No step resamples the source pixels.
"""
