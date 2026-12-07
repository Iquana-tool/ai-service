# Cellpose-SAM polyp inference

The provider is registered as `cpsam_polyp_v3_b_seed17` for the
`instance-segmentation` task. In Segment labels, select the provider and target
dataset label, then run it to save ordinary editable Objects directly under that
label. There is no separate preview-acceptance step. The backend supplies the
selected dataset label as `request.label`; the provider does not assume a
benchmark category ID.

## Runtime and weights

The private checkpoint is hosted at
[`iquana/iquana-cellpose-sam-polyp`](https://huggingface.co/iquana/iquana-cellpose-sam-polyp),
and `cellpose==4.2.1.1` is installed by default with the AI service dependencies.
On startup, the provider registers as `ready` without downloading weights.
Configure a Hugging Face token with read access in IQUANA Admin Settings (or
`HF_ACCESS_TOKEN` in the service environment): on first selection or inference,
the provider lazily downloads the pinned `cpsam_best` artifact from Hugging Face,
verifies its SHA-256 digest, and reuses the local Hub cache on subsequent runs.

The lock selects `torch==2.14.0+cu130` on Linux. Deploy to a host with a CUDA
driver compatible with CUDA 13.0; the provider reports unavailable CUDA rather
than silently switching to CPU.

For offline or pre-warmed deployments, you can still use the [HF deployment setup
command](../README.md#polyp-model-checkpoints-from-hugging-face) or manually set
`IQUANA_CELLPOSE_POLYP_CHECKPOINT` to a local `cpsam_best` file (and optionally
`IQUANA_CELLPOSE_POLYP_CHECKPOINT_SHA256` to its expected 64-character
hexadecimal SHA-256). When `IQUANA_CELLPOSE_POLYP_CHECKPOINT` is unset, the Hub
download is always checked against the pinned digest
`8d17682741428d0c71b93dc6112de9ff9d6595fc586fe797bf4566423b788eba`; if an
explicit local checkpoint path is set to a missing file, the model registers as
`not_ready`. A missing or mismatched file fails with a clear error. The provider
builds the pinned Cellpose 4.2.1.1 CPSAM architecture directly and strictly loads
the complete fine-tuned state, so it never downloads or substitutes stock
Cellpose weights and needs no separate base checkpoint.

CUDA is explicit by default (`IQUANA_CELLPOSE_POLYP_DEVICE=cuda:0`). Set the
variable to `cuda:N` to select a device or to `cpu` for an intentional CPU run;
there is no automatic CPU fallback. The loaded model is cached in its worker,
and a worker serializes Cellpose inference to bound GPU memory use. Its cache
identity is the resolved checkpoint path, verified SHA-256, and selected
device. Restart workers after changing any of those settings; predictions
themselves are not cached.

## Prediction behavior

Images are converted from BGR to RGB and kept at native resolution. If either
image side is below 640 pixels, the image is padded along the right and bottom
edges using edge replication to reach at least 640×640 without rescaling.
Predicted pixels within the padding are removed, and surviving tile masks and
contour polygons are mapped back into native original-image coordinates. The
provider runs 640×640 outer tiles with 128-pixel overlap, in row-major order.
Instance centroids belong to half-open tile cores whose cuts are the integer
midpoints of adjacent tile starts and ends; this assigns an overlapping detection
to one tile only.

The Cellpose call uses `batch_size=1`, `bsize=640`, `tile_overlap=0.1`, RGB
`channel_axis=2`, `resample=True`, normalization, `diameter=None`, cell-probability
threshold `0.0`, flow threshold `0.4`, `min_size=15`, `max_size_fraction=0.4`,
and `augment=False`. The checkpoint's trained 80×80 positional embeddings are
loaded after adapting only the fresh architecture's initial 32×32 grid.

Candidate confidence is the mean sigmoid of the raw cell-probability logits
inside each mask. The reference candidate floor is `0.001`; the provisional
application threshold defaults to `0.05` and can be changed independently.

When the request includes `parameters.parent_regions`, it must contain native
image-size COCO RLEs. The provider runs only tiles intersecting their union and
keeps a mask only when its rounded, clipped centroid falls inside that
undilated union (margin 0). An omitted or empty list means whole-image
inference. These ROIs must come from explicitly selected application outlines;
the provider does not use benchmark fragment annotations.

The response contains `contours` plus `prediction_metadata`. Metadata retains
each exact native-size mask as COCO RLE with its score and stable
`source_instance_id`; contour polygons derived from the same mask share that
ID. The shared contour serializer normalizes polygon x/y coordinates, fills
holes, and emits disconnected components as separate contour items. The raw
RLE preserves the original mask, including holes and disconnected regions.
