"""
video_activity_detector.py

Python + OpenCV port of the Swift/AVFoundation/Accelerate activity detector.
Detects "activity" (players moving, ball in play, etc.) in footage from a
FIXED, non-panning/non-zooming camera by differencing pixels between sampled
frames. Because the camera never moves, a large pixel change between frames
a fraction of a second apart is almost always motion in the scene rather than
camera motion - so plain frame differencing works well here.

Strategy (mirrors the Swift version)
-------------------------------------
1. cv2.VideoCapture decodes the video once, sequentially - no repeated
   seeking. If start_seconds > 0, we seek ONCE to the nearest frame, then
   read forward from there, just like AVAssetReader's `timeRange`.
2. As frames stream by, we call cap.grab() every iteration (cheap - it
   advances the decoder without doing the full color-conversion copy into a
   numpy array) and only call cap.retrieve() - which does that copy - for
   the ~3 frames per window we actually need. This is the Python/OpenCV
   analogue of the Swift version only calling extractSubsampledGray() on
   frames it keeps.
3. Each kept frame is converted to grayscale and downscaled with
   cv2.resize(..., interpolation=cv2.INTER_AREA) - a box-filtered downscale,
   the same category of operation as vImageScale_Planar8 in the Swift
   version. OpenCV/numpy manage their own internal scratch buffers, so
   there's no manual temp-buffer-reuse step to write here (that was a
   C-API/Accelerate-specific concern, not a Python one).
4. Absolute pixel difference between consecutive sampled frames is computed
   with cv2.absdiff (vectorized, SIMD-accelerated in OpenCV's C++ core) and
   thresholded/counted with numpy - the Python analogue of vDSP.
5. Each window's result is a single float activity score (average
   changed-pixel fraction across its frame pairs) - no threshold/boolean is
   applied, matching the Swift version: compare scores across cameras/
   windows yourself to decide which feed is "more active".
6. Sample target times within each window are strictly inside
   [windowStart, windowStart + windowDuration) - never touching windowEnd -
   so a window's last sample can't get "stolen" by the next window's first
   frame (the same fix we made to the Swift version).

Usage
-----
    from video_activity_detector import VideoActivityDetector, Config

    config = Config(debug_file_folder="/tmp/camera_a_debug")
    detector = VideoActivityDetector(config)

    windows = detector.analyze(
        "camera_a.mp4",
        start_seconds=10.01,
        end_seconds=600.01,
    )
    for w in windows:
        print(f"{w.start_time:.3f}s - {w.end_time:.3f}s: score {w.activity_score:.4f}")

Install dependencies:
    pip install opencv-python numpy
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class ActivityWindow:
    """Result of activity analysis for a single window (0.5s by default)."""
    start_time: float          # seconds, relative to start_seconds passed to analyze()
    end_time: float            # seconds, relative to start_seconds passed to analyze()
    activity_score: float      # average fraction of pixels that changed significantly


@dataclass
class Config:
    # Length of each analysis window, in seconds.
    window_duration: float = 0.5

    # How many frames to sample per window (evenly spaced, strictly inside the window).
    samples_per_window: int = 3

    # Downscale factor: each sampled frame is shrunk to roughly
    # (width/pixel_stride) x (height/pixel_stride) before comparison.
    # Larger = faster but coarser motion detection. 4-8 is a good range for
    # 1080p/4K basketball footage.
    pixel_stride: int = 6

    # A pixel is considered "changed" if its grayscale intensity differs by
    # more than this amount (0-255) between two sampled frames.
    # (Only used when scoring_mode == "pixel_diff".)
    pixel_diff_threshold: int = 25

    # "pixel_diff": score = fraction of pixels that changed by more than
    #     pixel_diff_threshold between consecutive sampled frames. Fast to
    #     compute, but rewards the AREA a thing sweeps through more than its
    #     speed - a large, slowly-moving object (e.g. a referee walking)
    #     can outscore a small, fast-moving one (e.g. a fast-break player).
    #
    # "flow_speed": score = a high percentile of per-pixel optical-flow
    #     speed (pixels/sec) between consecutive sampled frames. This
    #     measures velocity directly, so a handful of fast-moving pixels
    #     can outscore a large mass of slow-moving ones - closer to what a
    #     human's attention would be drawn to. Notably more expensive to
    #     compute than "pixel_diff" (dense optical flow vs. a simple
    #     subtract), so factor that in for long/many videos.
    scoring_mode: str = "pixel_diff"

    # Percentile of the per-pixel flow-speed distribution used as the
    # window's score in "flow_speed" mode. A high percentile (rather than
    # the mean) is what lets a small fast object win: the mean would dilute
    # its contribution across all the static background pixels around it.
    flow_speed_percentile: float = 99.0

    # If set, every scaled/subsampled grayscale frame used for comparison is
    # also written out as a JPEG into this folder, named by its timestamp in
    # seconds (e.g. a frame at 5.166s is saved as "5.166.jpg"). Useful for
    # sanity-checking what the detector is actually comparing. Leave None to
    # skip this entirely.
    debug_file_folder: Optional[str] = None


class VideoActivityDetector:
    def __init__(self, config: Optional[Config] = None):
        self.config = config if config is not None else Config()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        video_path: str,
        start_seconds: float = 0.0,
        end_seconds: Optional[float] = None,
    ) -> List[ActivityWindow]:
        """
        Analyzes a video file and returns per-window activity results in
        time order.

        start_seconds/end_seconds restrict analysis to that range of the
        original file (e.g. 10.01s through 600.01s). The returned windows'
        start_time/end_time are relative to start_seconds - the first
        window always starts at 0.0, regardless of where start_seconds was.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video: {video_path}")

        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                raise ValueError(f"Could not determine a valid FPS for: {video_path}")

            clamped_start = max(0.0, start_seconds)
            start_frame = int(round(clamped_start * fps))
            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            return self._run_analysis(cap, fps, start_frame, clamped_start, end_seconds)
        finally:
            cap.release()

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def _run_analysis(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        start_frame: int,
        clamped_start: float,
        end_seconds: Optional[float],
    ) -> List[ActivityWindow]:
        results: List[ActivityWindow] = []

        current_window_start = 0.0
        window_end = self.config.window_duration
        samples_in_window: List[np.ndarray] = []
        next_sample_targets = self._sample_offsets(0.0)

        # We track frame index ourselves (rather than trusting
        # CAP_PROP_POS_MSEC, which is unreliable across some backends/codecs
        # after a seek) and derive time as frame_index / fps. This assumes a
        # constant frame rate, which is standard for fixed security/venue
        # cameras - if your source has variable frame rate, you'd want to
        # read real per-frame timestamps instead.
        frame_index = start_frame

        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            raw_time = frame_index / fps
            frame_index += 1

            if end_seconds is not None and raw_time >= end_seconds:
                break

            time = max(0.0, raw_time - clamped_start)

            # Roll forward to whichever window this frame belongs to,
            # flushing any windows we've fully passed.
            while time >= window_end:
                results.append(self._finish_window(current_window_start, window_end, samples_in_window))
                samples_in_window = []
                current_window_start = window_end
                window_end += self.config.window_duration
                next_sample_targets = self._sample_offsets(current_window_start)

            # Only decode (retrieve) this frame if it's the first one to
            # reach our next needed sample time within the current window.
            target_idx = next(
                (i for i, target in enumerate(next_sample_targets) if time >= target),
                None,
            )
            if target_idx is not None:
                retrieved, frame = cap.retrieve()
                if retrieved:
                    pixels = self._extract_subsampled_gray(frame, time)
                    samples_in_window.append(pixels)
                next_sample_targets.pop(target_idx)

        # Flush the final partial window, if any samples were collected.
        if samples_in_window:
            results.append(self._finish_window(current_window_start, window_end, samples_in_window))

        return results

    def _sample_offsets(self, window_start: float) -> List[float]:
        """
        Evenly-spaced target sample times strictly inside
        [window_start, window_start + window_duration). None of these ever
        equal window_end, so a window's last target can't get "stolen" by
        the first frame of the next window.
        """
        n = self.config.samples_per_window
        if n <= 0:
            return []
        return [window_start + (i / n) * self.config.window_duration for i in range(n)]

    def _finish_window(
        self,
        start: float,
        end: float,
        samples: List[np.ndarray],
    ) -> ActivityWindow:
        if len(samples) < 2:
            return ActivityWindow(start_time=start, end_time=end, activity_score=0.0)

        # Consecutive samples within a window are evenly spaced, so the time
        # gap between any pair is always window_duration / samples_per_window.
        dt = self.config.window_duration / self.config.samples_per_window

        scores = [
            self._pair_score(samples[i], samples[i + 1], dt)
            for i in range(len(samples) - 1)
        ]
        avg = sum(scores) / len(scores)
        return ActivityWindow(start_time=start, end_time=end, activity_score=avg)

    def _pair_score(self, a: np.ndarray, b: np.ndarray, dt: float) -> float:
        if self.config.scoring_mode == "flow_speed":
            return self._flow_speed_score(a, b, dt)
        return self._changed_pixel_fraction(a, b)

    # ------------------------------------------------------------------
    # Frame sampling
    # ------------------------------------------------------------------

    def _extract_subsampled_gray(self, frame: np.ndarray, time: float) -> np.ndarray:
        """
        Converts a BGR frame to a coarse grayscale grid using OpenCV's
        (SIMD-accelerated) cvtColor + resize, instead of a manual per-pixel
        loop. `time` is only used for naming the optional debug JPEG.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        stride = max(1, self.config.pixel_stride)
        h, w = gray.shape[:2]
        out_w = max(1, w // stride)
        out_h = max(1, h // stride)

        # INTER_AREA does a box-filtered downscale - the same category of
        # operation as vImageScale_Planar8 in the Swift version.
        small = cv2.resize(gray, (out_w, out_h), interpolation=cv2.INTER_AREA)

        if self.config.debug_file_folder:
            self._save_debug_image(small, time, self.config.debug_file_folder)

        return small

    def _save_debug_image(self, pixels: np.ndarray, time: float, folder: str) -> None:
        """
        Writes a grayscale pixel array out as a JPEG named by its timestamp
        in seconds, e.g. a frame at 5.166s is saved as "5.166.jpg".
        """
        os.makedirs(folder, exist_ok=True)
        filename = f"{time:.3f}.jpg"
        path = os.path.join(folder, filename)
        cv2.imwrite(path, pixels)

    # ------------------------------------------------------------------
    # Pixel comparison
    # ------------------------------------------------------------------

    def _changed_pixel_fraction(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Fraction of sampled pixels whose absolute intensity difference
        exceeds pixel_diff_threshold. cv2.absdiff does the vectorized
        subtract+abs; numpy's comparison + count_nonzero does the
        thresholded count - both are vectorized/SIMD operations, the same
        role vDSP played in the Swift version.
        """
        if a.shape != b.shape or a.size == 0:
            return 0.0
        diff = cv2.absdiff(a, b)
        changed = np.count_nonzero(diff > self.config.pixel_diff_threshold)
        return changed / diff.size

    def _flow_speed_score(self, a: np.ndarray, b: np.ndarray, dt: float) -> float:
        """
        Estimates "how fast is the fastest-moving thing in this pair of
        frames" using dense optical flow, instead of raw changed-pixel area.
        This is what lets a small, fast-moving object outscore a large,
        slowly-moving one: optical flow measures per-pixel VELOCITY, so a
        few fast pixels can win over a large mass of slow ones, which a
        pure area-based count can't express.

        Returns a score in pixels/second at the downscaled resolution (not
        a 0..1 fraction) - not comparable to "pixel_diff" mode's scores.
        """
        if a.shape != b.shape or a.size == 0 or dt <= 0:
            return 0.0

        flow = cv2.calcOpticalFlowFarneback(
            a, b, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        speed = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2) / dt

        return float(np.percentile(speed, self.config.flow_speed_percentile))


# ----------------------------------------------------------------------
# Example CLI usage
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Detect activity windows in fixed-camera footage.")
    parser.add_argument("video", help="Path to the video file")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--end", type=float, default=None, help="End time in seconds")
    parser.add_argument("--debug-folder", type=str, default=None, help="Folder to dump sampled JPEGs into")
    args = parser.parse_args()

    detector = VideoActivityDetector(Config(debug_file_folder=args.debug_folder))
    windows = detector.analyze(args.video, start_seconds=args.start, end_seconds=args.end)

    for w in windows:
        print(f"{w.start_time:7.3f}s - {w.end_time:7.3f}s: score {w.activity_score:.4f}")