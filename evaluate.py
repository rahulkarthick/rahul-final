"""
Reproducible Evaluation & Benchmark Script
==========================================
Runs the full 7-module Hybrid Crowd Analysis Pipeline (YOLOv8 + CSRNet +
Lucas-Kanade Optical Flow + 3x3 Grid EMA Risk Engine) on sample frames from
the repository's test videos and records real latency, FPS, hybrid switching,
and risk telemetry.
"""

import os
import sys
import time
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from main import AsyncInferenceThread


def benchmark_video(pipeline: AsyncInferenceThread, video_path: str, max_frames: int = 30):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    pipeline._reset_trackers()
    latencies_ms = []
    counts = []
    densities = []
    motions = []
    anomalies = []
    risks = []
    csrnet_frames = 0

    for _ in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.perf_counter()
        _, metrics = pipeline.process_single_frame(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(dt_ms)
        counts.append(metrics["count"])
        densities.append(metrics["density"])
        motions.append(metrics["motion"])
        anomalies.append(metrics["anomaly_score"])
        risks.append(metrics["risk"])
        if metrics["csrnet_active"]:
            csrnet_frames += 1

    cap.release()
    if not latencies_ms:
        return None

    avg_ms = float(np.mean(latencies_ms))
    return {
        "video": os.path.basename(video_path),
        "frames": len(latencies_ms),
        "avg_ms": avg_ms,
        "fps": 1000.0 / avg_ms if avg_ms > 0 else 0.0,
        "min_count": int(min(counts)),
        "max_count": int(max(counts)),
        "avg_count": float(np.mean(counts)),
        "avg_density": float(np.mean(densities)),
        "avg_motion": float(np.mean(motions)),
        "max_anomaly": float(max(anomalies)),
        "csrnet_active_pct": 100.0 * csrnet_frames / len(latencies_ms),
        "peak_risk": (
            "HIGH RISK" if "HIGH RISK" in risks
            else ("MODERATE" if "MODERATE" in risks else "SAFE")
        ),
    }


def main():
    print("=" * 72)
    print("HYBRID CROWD ANALYSIS FRAMEWORK — REPRODUCIBLE EVALUATION RUN")
    print("=" * 72)

    pipeline = AsyncInferenceThread()
    print(f"Device          : {pipeline.csrnet.device}")
    print(f"CSRNet Ready    : {pipeline.csrnet.ready}")
    print(f"YOLO Weights    : {os.path.join(ROOT, 'weights', 'best.pt')} "
          f"(exists={os.path.exists(os.path.join(ROOT, 'weights', 'best.pt'))})")
    print("-" * 72)

    candidate_videos = [
        os.path.join(ROOT, "videos", "36510-411342239.mp4"),
        os.path.join(ROOT, "videos", "6387-191695740.mp4"),
        os.path.join(ROOT, "videos", "test_case_3_anomaly.mp4"),
    ]

    results = []
    for vp in candidate_videos:
        if os.path.exists(vp):
            res = benchmark_video(pipeline, vp, max_frames=25)
            if res:
                results.append(res)
                print(
                    f"[{res['video']}] frames={res['frames']} | "
                    f"avg={res['avg_ms']:.1f}ms ({res['fps']:.2f} FPS) | "
                    f"count={res['min_count']}..{res['max_count']} (avg {res['avg_count']:.1f}) | "
                    f"CSRNet={res['csrnet_active_pct']:.0f}% | "
                    f"motion={res['avg_motion']:.2f} | "
                    f"peak_risk={res['peak_risk']} ({res['max_anomaly']:.1f}%)"
                )

    print("=" * 72)
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
