"""Camera processing: opponent detection (by team color) and ring border detection.

Both NAO cameras are used. With the head straight, the top camera sees the ground beyond
~1.3 m and the bottom camera (pitched 40 deg down) sees it from ~0.3 m to ~1.3 m: together
they form one tall continuous view.
"""

import math
import numpy as np
import cv2

WIDTH, HEIGHT = 160, 120
HFOV = 1.064  # NAO V5 camera field of view in Webots
FOCAL = (WIDTH / 2) / math.tan(HFOV / 2)
TOP_TILT = 0.0209
BOTTOM_TILT = 0.6929
TOP_HEIGHT = 0.52  # effective camera heights calibrated on simulated images
BOTTOM_HEIGHT = 0.50

# HSV thresholds (OpenCV hue range 0..179) measured on simulated images
BLUE_RANGE = ((104, 124),)
RED_RANGE = ((168, 179), (0, 4))  # close-up shading of the red plastic reaches hue ~4
BORDER_RANGE = ((5, 14),)  # orange-red band at the edge of the ring (parquet floor is ~17, darker)


def hue_mask(hsv, ranges, min_s=120, min_v=70):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.zeros(h.shape, bool)
    for lo, hi in ranges:
        m |= (h >= lo) & (h <= hi)
    return m & (s >= min_s) & (v >= min_v)


def ground_distance(row, tilt, height):
    """Horizontal distance from the camera to a ground point seen at an image row."""
    angle = tilt + math.atan((row + 0.5 - HEIGHT / 2) / FOCAL)
    if angle <= 0.02:
        return 5.0
    return height / math.tan(angle)


def bearing_of(x):
    """Horizontal angle of an image column, > 0 on the left."""
    return -math.atan((x + 0.5 - WIDTH / 2) / FOCAL)


class Blob:
    __slots__ = ('x', 'top', 'bottom', 'left', 'right', 'count')


class Opponent:
    """Fused opponent estimate from both cameras."""
    __slots__ = ('bearing', 'distance', 'lying', 'width', 'source')

    def __repr__(self):
        return (f'Opp(b={math.degrees(self.bearing):+.0f} d={self.distance:.2f} '
                f'w={self.width} lying={self.lying} {self.source})')


class Vision:
    def __init__(self, robot, period, opponent_color):
        self.top = robot.getDevice('CameraTop')
        self.bottom = robot.getDevice('CameraBottom')
        self.top.enable(period)
        self.bottom.enable(period)
        self.opponent_ranges = BLUE_RANGE if opponent_color == 'blue' else RED_RANGE
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 21))
        self.top_hsv = None
        self.bottom_hsv = None

    @staticmethod
    def _hsv(camera):
        raw = camera.getImage()
        if not raw:
            return None
        img = np.frombuffer(raw, np.uint8).reshape((camera.getHeight(), camera.getWidth(), 4))
        return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2HSV)

    def grab(self):
        self.top_hsv = self._hsv(self.top)
        self.bottom_hsv = self._hsv(self.bottom)

    def _blob(self, hsv, min_count=5, min_bottom=0):
        if hsv is None:
            return None
        mask = hue_mask(hsv, self.opponent_ranges).astype(np.uint8)
        if mask.sum() < min_count:
            return None
        grown = cv2.dilate(mask, self.kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
        best, best_count = 0, 0
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] - 10 < min_bottom:
                continue  # a robot standing on the ring reaches below the horizon (rejects wall paintings)
            count = int(mask[labels == i].sum())
            if count > best_count:
                best, best_count = i, count
        if best_count < min_count:
            return None
        # the colored parts (head, chest, shins, feet) are stacked vertically:
        # keep every mask pixel in the column span of the best component
        x0, w = stats[best, cv2.CC_STAT_LEFT], stats[best, cv2.CC_STAT_WIDTH]
        band = np.zeros_like(mask)
        band[:, max(0, x0 - 2):x0 + w + 2] = 1
        ys, xs = np.nonzero(band & mask)
        b = Blob()
        b.x = float(np.median(xs))
        b.top, b.bottom = int(ys.min()), int(ys.max())
        b.left, b.right = int(xs.min()), int(xs.max())
        b.count = len(ys)
        return b

    def opponent(self):
        """Locate the opponent using both cameras (head assumed straight)."""
        top = self._blob(self.top_hsv, min_bottom=80)
        bottom = self._blob(self.bottom_hsv, min_count=8)
        self.bottom_blob = bottom
        if top is None and bottom is None:
            return None
        o = Opponent()
        o.lying = False
        if bottom is not None and bottom.bottom < HEIGHT - 3:
            # feet visible in the bottom camera: 0.35 m .. 1.3 m
            o.distance = ground_distance(bottom.bottom, BOTTOM_TILT, BOTTOM_HEIGHT) + 0.1
            o.source = 'bottom'
        elif bottom is not None:
            o.distance = 0.3  # feet below the field of view: contact range
            o.source = 'close'
        elif top.bottom < HEIGHT - 3:
            o.distance = ground_distance(top.bottom, TOP_TILT, TOP_HEIGHT)
            o.source = 'top'
        else:
            o.distance = 1.3
            o.source = 'top-cut'
        ref = top if top is not None else bottom
        if bottom is not None and (top is None or o.distance < 0.6):
            ref = bottom if top is None else top
        o.bearing = bearing_of(ref.x)
        o.width = ref.right - ref.left
        # a lying robot appears low and wide: no colored parts in the top camera above the horizon
        if top is None and bottom is not None:
            o.lying = (bottom.bottom - bottom.top) < 1.2 * (bottom.right - bottom.left)
        elif top is not None and top.top > 90 and top.bottom < HEIGHT - 3:
            o.lying = True
        return o

    def border(self):
        """Distance to the ring border band in the bottom camera for 3 sectors (center, left, right).
        None when the band is not visible in that sector."""
        hsv = self.bottom_hsv
        if hsv is None:
            return (None, None, None)
        mask = hue_mask(hsv, BORDER_RANGE, min_s=150, min_v=150)
        blob = getattr(self, 'bottom_blob', None)
        if blob is not None:  # ignore the opponent's own colored parts (a red robot looks like the border)
            mask[:, max(0, blob.left - 6):blob.right + 7] = False
        out = []
        for c0, c1 in ((50, 110), (0, 50), (110, 160)):
            counts = mask[:, c0:c1].sum(axis=1)
            rows = np.nonzero(counts >= 6)[0]
            out.append(ground_distance(int(rows.max()), BOTTOM_TILT, BOTTOM_HEIGHT) if len(rows) else None)
        return tuple(out)

    def far_border(self):
        """Distance to the ring border in the top camera for 3 sectors (center, left, right)."""
        hsv = self.top_hsv
        if hsv is None:
            return (None, None, None)
        mask = hue_mask(hsv, BORDER_RANGE, min_s=150, min_v=150)
        mask[95:, :30] = False  # own shoulders
        mask[95:, 130:] = False
        out = []
        for c0, c1 in ((50, 110), (0, 50), (110, 160)):
            counts = mask[:, c0:c1].sum(axis=1)
            rows = np.nonzero(counts >= 6)[0]
            out.append(ground_distance(int(rows.max()), TOP_TILT, TOP_HEIGHT) if len(rows) else None)
        return tuple(out)
