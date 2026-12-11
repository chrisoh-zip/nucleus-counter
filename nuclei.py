"""Five inspectable stages of classical nucleus segmentation (no learned model)."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage import measure, morphology, segmentation


def prepare(path):
    """Stage 1: preserve TIFF precision until display normalization."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        raise ValueError(f"Expected a readable grayscale TIFF: {path}")
    lo, hi = np.percentile(raw, (1, 99.8))
    original = np.clip((raw.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
    cleaned = cv2.GaussianBlur(original, (0, 0), 1.2)
    return raw, original, cleaned


def foreground(cleaned, scale=1.0, min_area=40):
    """Stage 2: Otsu threshold, remove tiny islands, fill only small holes."""
    gray = np.uint8(np.round(cleaned * 255))
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = gray > threshold * scale
    mask = morphology.remove_small_objects(mask, max_size=min_area - 1)
    return morphology.remove_small_holes(mask, max_size=64)


def centers(mask, prominence=2.0):
    """Stage 3: distance peaks can place several seeds in touching nuclei."""
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    peaks = morphology.h_maxima(distance, prominence) & mask if mask.any() else mask.copy()
    markers = measure.label(peaks)
    # Guarantee a seed for each foreground island, including shallow small ones.
    components = measure.label(mask)
    for region in measure.regionprops(components):
        sl = region.slice
        local = components[sl] == region.label
        if not np.any(markers[sl][local]):
            values = np.where(local, distance[sl], -1)
            y, x = np.unravel_index(values.argmax(), values.shape)
            markers[y + sl[0].start, x + sl[1].start] = markers.max() + 1
    return distance, markers


def separate(mask, distance, markers, min_area=40):
    """Stage 4: flood negative distance from seeds, constrained to foreground."""
    labels = segmentation.watershed(-distance, markers, mask=mask)
    sizes = np.bincount(labels.ravel())
    labels[sizes[labels] < min_area] = 0
    return segmentation.relabel_sequential(labels)[0].astype(np.int32)


def decode_annotation(path):
    """Official decoder: connected equal values in RGB channel 0 (OpenCV R=2)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Missing annotation: {path}")
    return measure.label(bgr[:, :, 2], background=0, connectivity=2)


def compare(pred, truth):
    """Pixel IoU plus one-to-one instance matches at strictly greater than 0.5 IoU."""
    n, m = int(pred.max()), int(truth.max())
    overlap = np.bincount((truth * (n + 1) + pred).ravel(), minlength=(m + 1) * (n + 1)).reshape(m + 1, n + 1)
    union = overlap.sum(1)[:, None] + overlap.sum(0)[None, :] - overlap
    iou = overlap[1:, 1:] / np.maximum(union[1:, 1:], 1)
    # At strict IoU > .5, disjoint instances cannot have competing matches.
    matched = iou > .5
    tp = int(matched.sum())
    pixel_union = np.count_nonzero((pred > 0) | (truth > 0))
    fractions = overlap[1:, 1:] / np.maximum(overlap[1:].sum(1)[:, None], 1)
    return dict(predicted=n, annotated=m, count_error=n-m, absolute_count_error=abs(n-m),
                pixel_iou=np.count_nonzero((pred > 0) & (truth > 0)) / max(pixel_union, 1),
                tp=tp, fp=n-tp, fn=m-tp, instance_f1=2*tp/max(n+m, 1),
                panoptic_quality=float(iou[matched].sum())/max((n+m)/2, 1),
                merge_candidates=int(np.sum((fractions > .1).sum(0) > 1)),
                split_candidates=int(np.sum((fractions > .1).sum(1) > 1)))


def palette(labels):
    colors = np.random.default_rng(101).integers(65, 256, (int(labels.max()) + 1, 3), dtype=np.uint8)
    colors[0] = 0
    return colors[labels]


def overlay(original, labels, ids=True):
    """Stage 5: count accepted labels and draw their boundaries and centroid IDs."""
    canvas = cv2.cvtColor(np.uint8(original * 255), cv2.COLOR_GRAY2BGR)
    boundary = segmentation.find_boundaries(labels, mode='inner') & (labels > 0)
    canvas[boundary] = palette(labels)[boundary]
    if ids:
        for region in measure.regionprops(labels):
            y, x = map(int, region.centroid)
            cv2.putText(canvas, str(region.label), (x, y), cv2.FONT_HERSHEY_SIMPLEX, .32, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(region.label), (x, y), cv2.FONT_HERSHEY_SIMPLEX, .32, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def run(path, scale=1.0, prominence=2.0):
    raw, original, cleaned = prepare(path)
    mask = foreground(cleaned, scale)
    distance, markers = centers(mask, prominence)
    labels = separate(mask, distance, markers)
    return dict(raw=raw, original=original, cleaned=cleaned, mask=mask,
                distance=distance, markers=markers, labels=labels)


def views(result, truth, name):
    """Render real intermediates onto five identically sized recording canvases."""
    r = result
    gray = lambda a: cv2.cvtColor(np.uint8(np.clip(a, 0, 1)*255), cv2.COLOR_GRAY2BGR)
    original = gray(r['original'])
    heat = cv2.applyColorMap(np.uint8(r['distance']/max(r['distance'].max(), 1)*255), cv2.COLORMAP_INFERNO)
    heat[~r['mask']] = 0
    points = original.copy()
    for region in measure.regionprops(r['markers']):
        y, x = map(int, region.centroid)
        cv2.drawMarker(points, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 9, 1)
    metrics = compare(r['labels'], truth)
    panels = [
        ('1 | Prepare image', original, gray(r['cleaned']), f"Original {r['raw'].dtype} (display stretched)", 'Normalized + Gaussian denoising'),
        ('2 | Foreground mask', original, gray(r['mask']), 'Original', 'Otsu threshold + small-region cleanup'),
        ('3 | Likely nucleus centers', heat, points, 'Distance to background (black to yellow)', f"Center markers: {r['markers'].max()}"),
        ('4 | Separate nuclei', original, palette(r['labels']), 'Original', 'Marker-based watershed instances'),
        ('5 | Count and compare', overlay(r['original'], r['labels']), overlay(r['original'], truth, False),
         f"Predicted nuclei: {metrics['predicted']}", f"Annotated nuclei: {metrics['annotated']}")]
    outputs = []
    for title, left, right, a, b in panels:
        canvas = np.full((650, 1392, 3), 22, np.uint8)
        canvas[78:598, :696] = left
        canvas[78:598, 696:] = right
        for text, pos, size in [(title, (16, 28), .7), (name, (16, 53), .42), (a, (16, 73), .48), (b, (712, 73), .48),
                                ('1-5 stages | A/D images | S save all | Q quit', (16, 625), .52)]:
            cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, (240,240,240), 1, cv2.LINE_AA)
        if title.startswith('5'):
            cv2.putText(canvas, f"Pixel IoU {metrics['pixel_iou']:.3f} | Instance F1 {metrics['instance_f1']:.3f}", (760,625), cv2.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1,cv2.LINE_AA)
        outputs.append(canvas)
    return outputs


def single_views(result):
    """One actual result per frame for the video area above the code editor."""
    r = result
    gray = lambda a: cv2.cvtColor(np.uint8(np.clip(a, 0, 1) * 255), cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap(
        np.uint8(r['distance'] / max(r['distance'].max(), 1) * 255),
        cv2.COLORMAP_INFERNO)
    heat[~r['mask']] = 0
    for region in measure.regionprops(r['markers']):
        y, x = map(int, region.centroid)
        cv2.drawMarker(heat, (x, y), (0, 0, 0), cv2.MARKER_CROSS, 9, 3)
        cv2.drawMarker(heat, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 9, 1)
    panels = [
        ('1 | Prepare image', gray(r['cleaned']), 'Normalized brightness + reduced noise'),
        ('2 | Foreground mask', gray(r['mask']), 'White: nucleus foreground | Black: background'),
        ('3 | Likely nucleus centers', heat, f"Distance heatmap + {r['markers'].max()} candidate centers"),
        ('4 | Separate nuclei', palette(r['labels']), 'Each color represents one accepted nucleus region'),
        ('5 | Count nuclei', overlay(r['original'], r['labels']), f"Total predicted nuclei: {r['labels'].max()}"),
    ]
    outputs = []
    for title, panel, caption in panels:
        canvas = np.full((600, 696, 3), 22, np.uint8)
        canvas[40:560] = panel
        cv2.putText(canvas, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    .7, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, caption, (16, 587), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (240, 240, 240), 1, cv2.LINE_AA)
        outputs.append(canvas)
    return outputs


def names(data, split):
    return [Path(s.strip()).stem for s in (data/'metadata'/f'{split}.txt').read_text().splitlines() if s.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, default=Path('outputs'))
    p.add_argument('--split', choices=['training','validation','test'], default='validation')
    p.add_argument('--image', help='Image stem or filename within the selected split')
    p.add_argument('--headless', action='store_true', help='Save five stages without opening a window')
    p.add_argument('--single-panel', action='store_true', help='One result per stage for placement above code in a video')
    p.add_argument('--config', type=Path, default=Path('parameters.json'))
    args = p.parse_args()
    import json
    config = json.loads(args.config.read_text())
    files = names(args.data, args.split)
    index = files.index(Path(args.image).stem) if args.image else 0
    stage = 0
    def load():
        stem = files[index]
        result = run(args.data/'images'/f'{stem}.tif', **config)
        truth = decode_annotation(args.data/'masks'/f'{stem}.png')
        frames = single_views(result) if args.single_panel else views(result, truth, stem)
        folder = args.output/stem
        if args.single_panel:
            folder = folder/'single'
        folder.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(frames, 1):
            if not cv2.imwrite(str(folder/f'stage_{i}.png'), frame):
                raise OSError('Failed to save stage image')
        metrics = compare(result['labels'], truth)
        (folder/'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
        print(stem, metrics)
        return frames
    frames = load()
    if args.headless:
        return
    cv2.namedWindow('Nuclei | CV 101', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Nuclei | CV 101', frames[0].shape[1], frames[0].shape[0])
    while True:
        cv2.imshow('Nuclei | CV 101', frames[stage])
        key = cv2.waitKey(50) & 0xff
        if key in (ord('q'), 27) or cv2.getWindowProperty('Nuclei | CV 101', cv2.WND_PROP_VISIBLE) < 1:
            break
        if ord('1') <= key <= ord('5'):
            stage = key - ord('1')
        if key in (ord('a'), ord('d')):
            index = (index + (1 if key == ord('d') else -1)) % len(files)
            frames = load()
        if key == ord('s'):
            frames = load()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
