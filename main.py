import os
import sys
import queue
import threading
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.processor import VideoProcessor
from detection.yolo_detector import YOLOv8Detector
from density.csrnet import CSRNet
from density.density_estimator import DensityEstimator
from motion.flow_calculator import MotionAnalysis
from anomaly.risk_engine import GridRiskEngine
from visualization.dashboard import VisualizationDashboard
from alert.telemetry_engine import AlertEngine


def _select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CSRNetEstimator:
    """Wrapper around CSRNet for dense crowd density map estimation."""

    def __init__(self, model_path=None, device=None):
        self.device = device if device else _select_device()
        if model_path is None:
            model_path = os.path.join(ROOT, "models", "csrnet", "csrnet_model.pth")

        self.ready = False
        self.model = None
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        if os.path.exists(model_path):
            try:
                self.model = CSRNet(load_weights=True)
                state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
                self.model.load_state_dict(state_dict)
                self.model.to(self.device)
                self.model.eval()
                self.ready = True
                print(f"[INFO] CSRNet loaded from {model_path} on {self.device}")
            except Exception as exc:
                print(f"[WARN] Failed to load CSRNet weights ({exc}); falling back to Gaussian density.")
                self.model = None
                self.ready = False
        else:
            print(f"[WARN] CSRNet weights not found at {model_path}; falling back to Gaussian density.")

    def predict(self, frame):
        """
        Estimate crowd density map and raw count from a BGR frame.
        Returns: (density_map_float32, raw_count_float) or (None, 0.0) if unavailable.
        """
        if not self.ready or self.model is None:
            return None, 0.0

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)

        density_map = output.detach().cpu().numpy().squeeze().astype(np.float32)
        density_map = np.maximum(density_map, 0.0)
        raw_count = float(np.sum(density_map))
        return density_map, raw_count


class AsyncInferenceThread(threading.Thread):
    """
    7-Module Asynchronous Hybrid Crowd Analysis Pipeline:
      1. VideoProcessor (800x600 + CLAHE)
      2. YOLOv8Detector (sparse person detection)
      3. CSRNetEstimator + DensityEstimator (hybrid density heatmap)
      4. MotionAnalysis (Lucas-Kanade sparse optical flow)
      5. GridRiskEngine (3x3 EMA + adaptive threshold anomaly detection)
      6. VisualizationDashboard (heatmap, bboxes, 3x3 risk grid overlay)
      7. AlertEngine (CSV telemetry + forensic snapshot capture)
    """

    def __init__(self, frame_size=(800, 600), apply_clahe=True, max_queue_size=2):
        super().__init__(daemon=True, name="AsyncInferenceThread")
        self.frame_size = frame_size
        self.apply_clahe = apply_clahe

        self._input_queue = queue.Queue(maxsize=max_queue_size)
        self._output_queue = queue.Queue(maxsize=max_queue_size)
        self._reset_event = threading.Event()
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()

        # Initialize all 7 modules
        self.processor = VideoProcessor(target_size=frame_size, apply_clahe=apply_clahe)
        self.detector = YOLOv8Detector()
        self.csrnet = CSRNetEstimator()
        self.density_estimator = DensityEstimator(frame_size=frame_size)
        self.motion_analyzer = MotionAnalysis(smoothing_window=10, grid_size=(3, 3))
        self.risk_engine = GridRiskEngine(ema_alpha=0.15, history_size=150, grid_size=(3, 3))
        self.dashboard = VisualizationDashboard()
        self.alert_engine = AlertEngine(log_dir=os.path.join(ROOT, "logs"))

    def push_frame(self, frame):
        """Non-blocking push; drops oldest frame if queue is full to keep real-time latency."""
        if frame is None:
            return
        if self._input_queue.full():
            try:
                self._input_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._input_queue.put_nowait(frame)
        except queue.Full:
            pass

    def get_output(self):
        """Non-blocking pop; returns (annotated_frame, metrics) or (None, None) if empty."""
        try:
            return self._output_queue.get_nowait()
        except queue.Empty:
            return None, None

    def reset_inference(self):
        """Reset stateful trackers when switching video sources."""
        self._reset_event.set()
        for q in (self._input_queue, self._output_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def stop(self):
        self._stop_event.set()

    def _reset_trackers(self):
        self.density_estimator = DensityEstimator(frame_size=self.frame_size)
        self.motion_analyzer = MotionAnalysis(smoothing_window=10, grid_size=(3, 3))
        self.risk_engine = GridRiskEngine(ema_alpha=0.15, history_size=150, grid_size=(3, 3))

    def process_single_frame(self, raw_frame):
        """Run the full 7-module pipeline on a single BGR frame."""
        # Module 1: Preprocessing (Resize 800x600 + CLAHE)
        frame = self.processor.process_frame(raw_frame)

        # Module 2: YOLOv8 Person Detection
        bboxes, yolo_count, _ = self.detector.detect(frame)

        # Module 3: Gaussian Density + CSRNet Hybrid Fusion
        gauss_density_pct, gauss_map, grid_counts, grid_densities = (
            self.density_estimator.estimate_density(bboxes, frame, grid_size=(3, 3))
        )

        csrnet_active = False
        density_map = gauss_map
        count = yolo_count
        density_pct = gauss_density_pct

        # Run CSRNet when crowd is moderate/dense or every frame if available
        if self.csrnet.ready:
            csr_map, csr_raw = self.csrnet.predict(frame)
            if csr_map is not None:
                # 3-Phase Hybrid Fusion Switch
                if yolo_count <= 10 and csr_raw < 0.25:
                    # Phase 1: Sparse crowd -> rely on YOLOv8
                    count = yolo_count
                    density_map = gauss_map
                    density_pct = gauss_density_pct
                    csrnet_active = False
                elif yolo_count > 10 and csr_raw < 0.40:
                    # Phase 2: Transition -> blend YOLO & CSRNet
                    scaled_csr = int(max(0.0, csr_raw - 0.2) * 55)
                    count = max(yolo_count, scaled_csr)
                    density_map = csr_map
                    density_pct = float(min(100.0, count * 0.35))
                    csrnet_active = True
                else:
                    # Phase 3: Dense occlusion -> CSRNet dominates
                    scaled_csr = int(max(0.0, csr_raw - 0.5) * 85)
                    count = max(yolo_count, scaled_csr)
                    density_map = csr_map
                    density_pct = float(min(100.0, count * 0.25))
                    csrnet_active = True

                # Update grid densities from CSRNet map when active
                if csrnet_active:
                    gh = csr_map.shape[0] // 3
                    gw = csr_map.shape[1] // 3
                    if gh > 0 and gw > 0:
                        for r in range(3):
                            for c in range(3):
                                cell_sum = float(np.sum(csr_map[r * gh:(r + 1) * gh, c * gw:(c + 1) * gw]))
                                cell_est = max(int(grid_counts[r, c]), int(cell_sum * 8.0))
                                grid_counts[r, c] = cell_est
                                grid_densities[r, c] = min(100.0, cell_est * 3.15)

        # Module 4: Lucas-Kanade Sparse Optical Flow
        motion_score, _, grid_motions = self.motion_analyzer.estimate_motion(frame)

        # Module 5: 3x3 Grid EMA Risk Engine
        risk_level, risk_color, anomaly_score, grid_results = self.risk_engine.assess_risk(
            count, density_pct, motion_score,
            grid_counts=grid_counts,
            grid_densities=grid_densities,
            grid_motions=grid_motions,
        )

        # Module 6: Visualization Dashboard Render
        annotated_frame = self.dashboard.render(
            frame, bboxes, count, density_pct,
            density_map, motion_score, risk_level, risk_color,
            csrnet_active=csrnet_active,
            grid_results=grid_results,
        )

        # Module 7: Telemetry & Forensic Snapshot Alerting
        self.alert_engine.process_risk(
            risk_level, count, density_pct, motion_score, anomaly_score, annotated_frame
        )

        metrics = {
            "count": int(count),
            "density": float(density_pct),
            "motion": float(motion_score),
            "risk": risk_level,
            "color": risk_color,
            "csrnet_active": csrnet_active,
            "anomaly_score": float(anomaly_score),
        }
        return annotated_frame, metrics

    def run(self):
        while not self._stop_event.is_set():
            if self._reset_event.is_set():
                with self._state_lock:
                    self._reset_trackers()
                self._reset_event.clear()

            try:
                frame = self._input_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            with self._state_lock:
                annotated_frame, metrics = self.process_single_frame(frame)

            if self._output_queue.full():
                try:
                    self._output_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._output_queue.put_nowait((annotated_frame, metrics))
            except queue.Full:
                pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hybrid Crowd Analysis Framework CLI")
    parser.add_argument("--source", type=str, default="videos/test_case_3_anomaly.mp4",
                        help="Path to video file or webcam index (0)")
    args = parser.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {args.source}")
        sys.exit(1)

    pipeline = AsyncInferenceThread()
    pipeline.start()
    print(f"[INFO] Running Hybrid Crowd Analysis on {args.source} (Press ESC or 'q' to quit)")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            pipeline.push_frame(frame)
            out_frame, metrics = pipeline.get_output()
            if out_frame is not None:
                cv2.putText(
                    out_frame,
                    f"Count: {metrics['count']} | Risk: {metrics['risk']} ({metrics['anomaly_score']:.1f}%)",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, metrics["color"], 2,
                )
                cv2.imshow("Hybrid Crowd Analysis Framework", out_frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        pipeline.stop()
        cap.release()
        cv2.destroyAllWindows()
