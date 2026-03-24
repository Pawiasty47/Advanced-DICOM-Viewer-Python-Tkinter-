#!/usr/bin/env python3
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
import threading
import time
import numpy as np
import os
import glob
import pydicom
import cv2
from ultralytics import YOLO


try:
    import cv2
    OPENCV_AVAILABLE = True
except Exception:
    OPENCV_AVAILABLE = False

def numpy_img_to_pil(img):
    if img is None:
        return None
    arr = img
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode='L')
    elif arr.ndim == 3 and arr.shape[2] == 3:
        return Image.fromarray(arr, mode='RGB')
    elif arr.ndim == 3 and arr.shape[2] == 4:
        return Image.fromarray(arr, mode='RGBA')
    else:
        gray = np.mean(arr, axis=2).astype(np.uint8)
        return Image.fromarray(gray, mode='L')

def normalize_to_uint8(img):
    if img is None:
        return None
    a = img.astype(np.float32)
    mn = np.nanmin(a)
    mx = np.nanmax(a)
    if np.isfinite(mn) and np.isfinite(mx) and (mx - mn) > 1e-6:
        out = (a - mn) / (mx - mn) * 255.0
    else:
        out = np.zeros_like(a)
    return np.clip(out, 0, 255).astype(np.uint8)

def fft_convolve2d(image, kernel):
    if image is None or kernel is None:
        return image
    if image.ndim == 2:
        return _fft_conv_single_channel(image, kernel)
    else:
        out = np.zeros_like(image, dtype=np.float32)
        for c in range(image.shape[2]):
            out[:, :, c] = _fft_conv_single_channel(image[:, :, c], kernel)
        return out

def _fft_conv_single_channel(img, kernel):
    img = img.astype(np.float32)
    kh, kw = kernel.shape
    H, W = img.shape
    pad_k = np.zeros((H, W), dtype=np.float32)
    pad_k[:kh, :kw] = kernel
    img_f = np.fft.rfft2(img)
    k_f = np.fft.rfft2(pad_k)
    res = np.fft.irfft2(img_f * k_f)
    res = np.roll(res, -(kh//2), axis=0)
    res = np.roll(res, -(kw//2), axis=1)
    return res

class IDataSource:
    def open(self): raise NotImplementedError
    def start(self): pass
    def read_frame(self): raise NotImplementedError
    def seek(self, idx): pass
    def get_info(self): return {}
    def close(self): pass

class ImageSequenceSource(IDataSource):
    def __init__(self, folder, patterns=('*.png','*.jpg','*.jpeg','*.bmp')):
        self.folder = folder
        self.patterns = patterns
        self.files = []
        self.index = 0
        self.loop = False

    def open(self):
        files = []
        for p in self.patterns:
            files += sorted(glob.glob(os.path.join(self.folder, p)))
        self.files = files
        self.index = 0
        return len(self.files) > 0

    def read_frame(self):
        if not self.files: return None, {}
        if self.index >= len(self.files):
            return None, {}
        path = self.files[self.index]
        try:
            pil = Image.open(path).convert('RGB')
            arr = np.array(pil)
        except Exception as e:
            print('Image read error', e)
            return None, {}
        meta = {'path': path, 'index': self.index}
        self.index += 1
        if self.index >= len(self.files) and self.loop:
            self.index = 0
        return arr, meta

    def seek(self, index):
        self.index = max(0, min(index, max(0,len(self.files)-1)))

    def get_info(self):
        return {'type': 'image_sequence', 'count': len(self.files)}

    def close(self): self.files = []

class VideoFileSource(IDataSource):
    def __init__(self, filepath):
        self.filepath = filepath
        self.cap = None

    def open(self):
        if not OPENCV_AVAILABLE:
            return False
        self.cap = cv2.VideoCapture(self.filepath)
        return self.cap is not None and self.cap.isOpened()

    def read_frame(self):
        if not self.cap:
            return None, {}
        ret, frame = self.cap.read()
        if not ret:
            return None, {}
        frame = frame[:, :, ::-1]
        return frame, {'path': self.filepath}

    def seek(self, index):
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)

    def get_info(self):
        if not self.cap: return {'type':'video', 'count':0}
        return {'type':'video', 'count': int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)), 'fps': self.cap.get(cv2.CAP_PROP_FPS)}

    def close(self):
        if self.cap:
            self.cap.release()
            self.cap = None

class CameraSource(IDataSource):
    def __init__(self, cam_index=0, requested_width=None, requested_height=None):
        self.cam_index = int(cam_index)
        self.cap = None
        self.thread = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.latest_frame = None  # numpy RGB
        self.latest_meta = None
        self.requested_width = requested_width
        self.requested_height = requested_height
        self.opened = False
        self.backend_tuned = False

    def open(self):
        if not OPENCV_AVAILABLE:
            return False
        self.cap = cv2.VideoCapture(self.cam_index)
        if not (self.cap and self.cap.isOpened()):
            self.cap = None
            return False

        try:
            if hasattr(cv2, 'CAP_PROP_BUFFERSIZE'):
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self.requested_width is not None:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.requested_width))
            if self.requested_height is not None:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.requested_height))
            self._fps = max(1.0, float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0))
        except Exception:
            self._fps = 30.0

        self.opened = True
        return True

    def start(self):
        if not self.opened:
            ok = self.open()
            if not ok:
                return False
        if self.thread and self.thread.is_alive():
            return True
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        return True

    def _capture_loop(self):
        cap = self.cap
        sleep_small = max(0.001, 1.0 / max(5.0, getattr(self, '_fps', 30.0) * 2.0))
        while not self.stop_event.is_set():
            try:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(sleep_small)
                    continue
                rgb = frame[:, :, ::-1]
                with self.lock:
                    self.latest_frame = rgb
                    self.latest_meta = {'camera_index': self.cam_index, 'timestamp': time.time()}
                time.sleep(sleep_small)
            except Exception as e:
                print('Camera capture loop error:', e)
                time.sleep(0.01)
        return

    def read_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None, {}
            f = self.latest_frame.copy()
            m = dict(self.latest_meta) if self.latest_meta is not None else {}
        return f, m

    def seek(self, idx):
        pass

    def get_info(self):
        return {'type': 'camera', 'camera_index': self.cam_index}

    def close(self):
        try:
            self.stop_event.set()
            if self.thread:
                self.thread.join(timeout=1.0)
                self.thread = None
        except Exception:
            pass
        try:
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
        finally:
            with self.lock:
                self.latest_frame = None
                self.latest_meta = None
            self.opened = False

class DicomSource(IDataSource):

    def __init__(self, path_or_folder):
        self.path = path_or_folder
        self.datasets = []
        self.index = 0

    def open(self):
        self.datasets = []
        if os.path.isdir(self.path):
            files = [os.path.join(self.path,f) for f in os.listdir(self.path) if f.lower().endswith('.dcm')]
            loaded = []
            for f in sorted(files):
                try:
                    ds = pydicom.dcmread(f, force=True)
                    loaded.append((f, ds))
                except Exception as e:
                    print('DICOM load err', f, e)
            def keyfn(item):
                ds = item[1]
                inst = getattr(ds, 'InstanceNumber', None)
                ipp = getattr(ds, 'ImagePositionPatient', None)
                z = None
                try:
                    if ipp is not None and len(ipp) >= 3:
                        z = float(ipp[2])
                except Exception:
                    z = None
                return (int(inst) if inst is not None else 0, z if z is not None else 0.0)
            loaded.sort(key=keyfn)
            for f, ds in loaded:
                self.datasets.append(ds)
            return len(self.datasets) > 0
        else:
            try:
                ds = pydicom.dcmread(self.path, force=True)
            except Exception as e:
                print('DICOM read err', e)
                return False
            if hasattr(ds, 'NumberOfFrames') and ds.NumberOfFrames:
                try:
                    arr = ds.pixel_array
                    for i in range(arr.shape[0]):
                        self.datasets.append((ds, arr[i]))
                except Exception as e:
                    print('DICOM multi-frame pixel err', e)
                    return False
            else:
                self.datasets.append(ds)
            return len(self.datasets) > 0

    def _get_frame_from_entry(self, entry):
        try:
            if isinstance(entry, tuple):
                ds, arr = entry
                return prepare_image_from_dicom_array(arr, ds)
            else:
                ds = entry
                arr = ds.pixel_array
                return prepare_image_from_dicom_array(arr, ds)
        except Exception as e:
            print('dicom frame get err', e)
            return None

    def read_frame(self):
        if not self.datasets:
            return None, {}
        if self.index >= len(self.datasets):
            return None, {}
        entry = self.datasets[self.index]
        frame = self._get_frame_from_entry(entry)
        meta = {'index': self.index}
        self.index += 1
        return frame, meta

    def seek(self, idx):
        self.index = max(0, min(idx, max(0, len(self.datasets)-1)))

    def get_info(self):
        return {'type':'dicom', 'count': len(self.datasets)}

    def close(self):
        self.datasets = []

def prepare_image_from_dicom_array(arr, ds=None):
    try:
        if arr is None:
            return None

        if arr.ndim == 3 and arr.shape[-1] == 3:
            return np.clip(arr, 0, 255).astype(np.uint8)

        arrf = arr.astype(np.float32)

        slope = float(getattr(ds, 'RescaleSlope', 1.0) or 1.0)
        inter = float(getattr(ds, 'RescaleIntercept', 0.0) or 0.0)
        arrf = arrf * slope + inter

        wc = getattr(ds, 'WindowCenter', None)
        ww = getattr(ds, 'WindowWidth', None)

        if wc is not None and ww is not None:
            wcv = wc[0] if isinstance(wc, (list, tuple, pydicom.multival.MultiValue)) else float(wc)
            wwv = ww[0] if isinstance(ww, (list, tuple, pydicom.multival.MultiValue)) else float(ww)

            low = wcv - wwv/2.0
            high = wcv + wwv/2.0

            arrc = np.clip(arrf, low, high)
            img8 = ((arrc - low) / max(wwv, 1e-3) * 255.0).astype(np.uint8)
        else:
            mn = np.nanmin(arrf)
            mx = np.nanmax(arrf)
            img8 = ((arrf - mn) / (mx - mn) * 255.0).astype(np.uint8) if mx - mn > 1e-6 else np.zeros_like(arrf, np.uint8)

        return img8

    except Exception as e:
        print('prepare dicom err', e)
        return None

class FrameRingBuffer:
    def __init__(self, capacity=100):
        self.capacity = max(1, int(capacity))
        self.buffer = [None]*self.capacity
        self.meta = [None]*self.capacity
        self.start = 0
        self.size = 0
        self.lock = threading.Lock()

    def push(self, frame, meta=None):
        with self.lock:
            if self.size < self.capacity:
                idx = (self.start + self.size) % self.capacity
                self.buffer[idx] = frame
                self.meta[idx] = meta
                self.size += 1
                return idx
            else:
                idx = self.start
                self.buffer[idx] = frame
                self.meta[idx] = meta
                self.start = (self.start + 1) % self.capacity
                return idx

    def get(self, index):
        with self.lock:
            if self.size == 0: return None, None
            if index < 0: return None, None
            if index >= self.size: return None, None
            idx = (self.start + index) % self.capacity
            return self.buffer[idx], self.meta[idx]

    def latest(self):
        with self.lock:
            if self.size == 0: return None, None
            idx = (self.start + self.size - 1) % self.capacity
            return self.buffer[idx], self.meta[idx]

    def clear(self):
        with self.lock:
            self.buffer = [None]*self.capacity
            self.meta = [None]*self.capacity
            self.start = 0
            self.size = 0

    def get_fill_ratio(self):
        with self.lock:
            return self.size / self.capacity if self.capacity>0 else 0.0

class PlaybackController:
    def __init__(self, ring: FrameRingBuffer):
        self.ring = ring
        self.playing = False
        self.loop = False
        self.fps = 25
        self.index = 0
        self.lock = threading.Lock()
        self.last_advance_time = time.time()

    def play(self):
        with self.lock:
            self.playing = True
            self.last_advance_time = time.time()

    def pause(self):
        with self.lock:
            self.playing = False

    def step(self, delta):
        with self.lock:
            self.index = max(0, min(self.index + delta, max(0, self.ring.size-1)))
            self.playing = False
            return self.index

    def seek(self, idx):
        with self.lock:
            self.index = max(0, min(idx, max(0, self.ring.size-1)))
            self.playing = False

    def update_for_play(self):
        with self.lock:
            if not self.playing or self.ring.size == 0:
                return self.index
            now = time.time()
            interval = 1.0 / max(1, self.fps)
            if now - self.last_advance_time >= interval:
                self.index += 1
                self.last_advance_time = now
                if self.index >= self.ring.size:
                    if self.loop:
                        self.index = 0
                    else:
                        self.index = max(0, self.ring.size-1)
                        self.playing = False
            return self.index

class IDetectionAlgorithm:
    def configure(self, **kwargs): raise NotImplementedError
    def process(self, frame: np.ndarray) -> np.ndarray: raise NotImplementedError
    def name(self): raise NotImplementedError

class ConvolutionAlgorithm(IDetectionAlgorithm):
    PREDEFINED = {
        'None': None,
        'Average 3x3': np.ones((3,3), dtype=np.float32)/9.0,
        'Sobel X': np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32),
        'Sobel Y': np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32),
        'Laplacian': np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=np.float32),
    }
    if OPENCV_AVAILABLE:
        g = cv2.getGaussianKernel(5,1).dot(cv2.getGaussianKernel(5,1).T)
        PREDEFINED['Gaussian 5x5'] = g

    def __init__(self, kernel_name='None'):
        self.kernel_name = kernel_name
        self.kernel = self.PREDEFINED.get(kernel_name, None)

    def configure(self, kernel_name='None'):
        self.kernel_name = kernel_name
        self.kernel = self.PREDEFINED.get(kernel_name, None)

    def process(self, frame: np.ndarray) -> np.ndarray:
        if frame is None:
            return None
        if self.kernel is None:
            return frame
        try:
            img = frame.astype(np.float32)
        except Exception:
            return frame
        if img.ndim == 3 and self.kernel_name in ('Sobel X','Sobel Y','Laplacian'):
            gray = np.dot(img[...,:3], [0.2989,0.5870,0.1140])
            res = fft_convolve2d(gray, self.kernel)
            return normalize_to_uint8(res)
        else:
            if img.ndim == 3:
                out = np.zeros_like(img, dtype=np.uint8)
                for c in range(img.shape[2]):
                    res = fft_convolve2d(img[:,:,c], self.kernel)
                    out[:,:,c] = normalize_to_uint8(res)
                return out
            else:
                res = fft_convolve2d(img, self.kernel)
                return normalize_to_uint8(res)

    def name(self):
        return f'Convolution ({self.kernel_name})'
class KeypointMatcher(IDetectionAlgorithm):

    SUPPORTED = ('FAST', 'SIFT', 'SURF', 'BRISK')

    def __init__(self, algo='SIFT', template=None, ratio=0.75, max_matches=50, draw_matches=True):

        self.last_kp = []
        self.last_desc = None

        self.algo = algo if algo in self.SUPPORTED else 'SIFT'
        self.template = None
        self.template_kp = None
        self.template_desc = None
        self.ratio = float(ratio)
        self.max_matches = int(max_matches)
        self.draw_matches = bool(draw_matches)
        self.last_match_percent = 0.0

        self._init_ok = OPENCV_AVAILABLE
        if OPENCV_AVAILABLE:
            self._create_detector()
        else:
            print('[KeypointMatcher] OpenCV not available — feature matching disabled')
        self.flann_index_kdtree = 1
        self.flann_l2_params = dict(algorithm=self.flann_index_kdtree, trees=5)
        self.flann_l2_search = dict(checks=50)

        self.flann_index_lsh = 6
        self.flann_hamming_params = dict(algorithm=self.flann_index_lsh,
                                         table_number=6,
                                         key_size=12,
                                         multi_probe_level=1)
        self.flann_hamming_search = dict(checks=50)

    def _create_flann(self):
        if self.norm == cv2.NORM_L2:
            return cv2.FlannBasedMatcher(self.flann_l2_params, self.flann_l2_search)
        else:  # NORM_HAMMING
            return cv2.FlannBasedMatcher(self.flann_hamming_params, self.flann_hamming_search)

    def _create_detector(self):
        try:
            if self.algo == 'SIFT':
                self.detector = cv2.SIFT_create()
                self.norm = cv2.NORM_L2
            elif self.algo == 'SURF':
                try:
                    self.detector = cv2.xfeatures2d.SURF_create()
                except Exception:
                    self.detector = cv2.SURF_create() if hasattr(cv2, 'SURF_create') else None
                self.norm = cv2.NORM_L2
            elif self.algo == 'BRISK':
                self.detector = cv2.BRISK_create()
                self.norm = cv2.NORM_HAMMING
            elif self.algo == 'FAST':
                self.detector = cv2.FastFeatureDetector_create()
                try:
                    self.desc_extractor = cv2.xfeatures2d.BriefDescriptorExtractor_create()
                except Exception:
                    self.desc_extractor = cv2.ORB_create()
                self.norm = cv2.NORM_HAMMING
            else:
                self.detector = cv2.SIFT_create()
                self.norm = cv2.NORM_L2
        except Exception as e:
            print('[KeypointMatcher] detector creation error:', e)
            self.detector = None
            self.desc_extractor = None
            self._init_ok = False

        if self._init_ok:
            try:
                self.matcher = cv2.BFMatcher(self.norm, crossCheck=False)
            except Exception:
                self.matcher = None

    def configure(self, algo=None, template=None, template_path=None, ratio=None, max_matches=None, draw_matches=None):
        if algo is not None and algo in self.SUPPORTED:
            self.algo = algo
            if OPENCV_AVAILABLE:
                self._create_detector()
        if ratio is not None:
            self.ratio = float(ratio)
        if max_matches is not None:
            self.max_matches = int(max_matches)
        if draw_matches is not None:
            self.draw_matches = bool(draw_matches)
        if template is not None:
            self.set_template(template)
        elif template_path is not None:
            try:
                from PIL import Image
                im = Image.open(template_path).convert('RGB')
                arr = np.array(im)
                self.set_template(arr)
            except Exception as e:
                print('[KeypointMatcher] failed to load template from path:', e)

    def set_template(self, tpl_img):
        if tpl_img is None:
            self.template = None
            self.template_kp = None
            self.template_desc = None
            return
        tpl = tpl_img
        if tpl.dtype != np.uint8:
            tpl = np.clip(tpl, 0, 255).astype(np.uint8)
        self.template = tpl
        if OPENCV_AVAILABLE and getattr(self, 'detector', None) is not None:
            gray = tpl if tpl.ndim == 2 else cv2.cvtColor(tpl, cv2.COLOR_RGB2GRAY)
            try:
                if self.algo == 'FAST' and getattr(self, 'desc_extractor', None) is not None:
                    kp = self.detector.detect(gray, None)
                    kp, desc = self.desc_extractor.compute(gray, kp)
                else:
                    kp, desc = self.detector.detectAndCompute(gray, None)
                self.template_kp = kp
                self.template_desc = desc
            except Exception as e:
                print('[KeypointMatcher] template feature compute error:', e)
                self.template_kp = None
                self.template_desc = None
        else:
            self.template_kp = None
            self.template_desc = None

    def _detect_and_compute(self, img):
        if not OPENCV_AVAILABLE or getattr(self, 'detector', None) is None:
            return None, None
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        try:
            if self.algo == 'FAST' and getattr(self, 'desc_extractor', None) is not None:
                kp = self.detector.detect(gray, None)
                kp, desc = self.desc_extractor.compute(gray, kp)
            else:
                kp, desc = self.detector.detectAndCompute(gray, None)
            return kp, desc
        except Exception as e:
            print('[KeypointMatcher] detect_compute error:', e)
            return None, None

    def process(self, frame: np.ndarray) -> np.ndarray:
        if not OPENCV_AVAILABLE:
            return frame

        if frame is None:
            return None

        img = frame
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        if img.ndim == 2:
            color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            color = img.copy()

        if self.template is not None and self.template_desc is not None:

            kp1, desc1 = self._detect_and_compute(color)
            kp2, desc2 = self.template_kp, self.template_desc

            self.last_kp = kp1 if kp1 else []
            self.last_desc = desc1

            if desc1 is None or desc2 is None or len(kp1) == 0 or len(kp2) == 0:
                out = cv2.drawKeypoints(color, kp1, None,
                                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
                return out

            try:
                flann = self._create_flann()
                matches = flann.knnMatch(desc2, desc1, k=2)

            except Exception as e:
                print("[KeypointMatcher] FLANN error:", e)
                return color

            good = []
            for pair in matches:
                if len(pair) != 2:
                    continue
                m, n = pair
                if m.distance < self.ratio * n.distance:
                    good.append(m)
            if self.template_kp:
                self.last_match_percent = (len(good) / len(self.template_kp)) * 100.0
            else:
                self.last_match_percent = 0.0

            if len(good) < 4:
                out = cv2.drawKeypoints(color, kp1, None,
                                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
                return out

            src_pts = []
            dst_pts = []

            for m in good:
                if m.queryIdx < len(kp2) and m.trainIdx < len(kp1):
                    src_pts.append(kp2[m.queryIdx].pt)  # TEMPLATE
                    dst_pts.append(kp1[m.trainIdx].pt)  # KLATKA

            if len(src_pts) >= 4:
                src_pts = np.float32(src_pts).reshape(-1, 1, 2)
                dst_pts = np.float32(dst_pts).reshape(-1, 1, 2)

                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

                if H is not None:
                    h, w = self.template.shape[:2]
                    corners = np.float32([[0, 0], [w - 1, 0],
                                          [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)

                    proj = cv2.perspectiveTransform(corners, H)
                    cv2.polylines(color, [np.int32(proj)], True, (0, 255, 0), 3)


            return color

        kp, desc = self._detect_and_compute(color)

        self.last_kp = kp if kp is not None else []
        self.last_desc = desc

        if kp is None:
            return color

        out = cv2.drawKeypoints(color, kp, None,
                                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        return out

    def load_template_file(self, path):
        from PIL import Image
        try:
            im = Image.open(path).convert('RGB')
            arr = np.array(im)
            self.set_template(arr)
            print("[KeypointMatcher] Wczytano template:", path)
        except Exception as e:
            print("[KeypointMatcher] Nie można wczytać template:", e)

    def clear_template(self):
        self.template = None
        self.template_kp = None
        self.template_desc = None
class YoloDetectionAlgorithm(IDetectionAlgorithm):
    def __init__(self, model_path="yolov8n.pt", conf=0.25):
        self.model_path = model_path
        self.conf = conf
        self.model = YOLO(model_path)

    def configure(self, model_path=None, conf=None):
        if model_path is not None:
            self.model_path = model_path
            self.model = YOLO(model_path)
        if conf is not None:
            self.conf = float(conf)

    def process(self, frame: np.ndarray) -> np.ndarray:
        if frame is None:
            return None

        img = frame.copy()

        results = self.model.predict(
            source=img,
            conf=self.conf,
            verbose=False
        )

        if not results:
            return img

        r = results[0]

        if r.boxes is None:
            return img

        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = self.model.names.get(cls_id, str(cls_id))

            text = f"{label} {conf:.2f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                text,
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return img

    def name(self):
        return f"YOLO ({os.path.basename(self.model_path)})"


class StreamApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Stream Viewer - fixed (stacked)')
        self.geometry('1000x900')

        self.ring = FrameRingBuffer(capacity=200)
        self.playback = PlaybackController(self.ring)
        self.algorithm = ConvolutionAlgorithm('None')
        self.yolo_conf_var = tk.DoubleVar(value=0.25)
        self.yolo_model_path = None
        # --- YOLO training ---
        self.train_epochs_var = tk.IntVar(value=10)
        self.train_batch_var = tk.IntVar(value=8)
        self.train_imgsz_var = tk.IntVar(value=640)
        self.training_thread = None
        self.training_running = False

        self.acq_thread = None
        self.acq_stop_event = threading.Event()

        self.current_source = None
        self.current_source_name = tk.StringVar(self, value='(brak)')

        self.recording = False
        # --- Annotation mode ---
        self.annotation_mode = False
        self.annotations = []  # [(x1, y1, x2, y2, class_id)]
        self.current_rect = None
        self.current_class_id = 0
        # klasy YOLO
        self.class_names = ["object"]
        self.class_var = tk.StringVar(value=self.class_names[0])

        # mapowanie canvas -> obraz
        self.proc_img_offset = (0, 0)
        self.proc_img_scale = 1.0
        self.proc_img_size = (1, 1)

        self.record_folder = None

        self.fps_var = tk.IntVar(value=25)
        self.buf_var = tk.IntVar(value=self.ring.capacity)

        self._build_ui()

        self.after(30, self._ui_update_loop)

    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        paned = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        paned.grid(row=0, column=0, sticky='nsew')

        left_frame = ttk.Frame(paned)
        right_frame = ttk.Frame(paned, width=360)
        paned.add(left_frame, weight=3)
        paned.add(right_frame, weight=1)

        # LEFT: stacked canvases
        left_frame.columnconfigure(0, weight=1)
        left_frame.rowconfigure(0, weight=1)
        left_frame.rowconfigure(1, weight=1)

        self.src_canvas = tk.Canvas(left_frame, bg='black')
        self.src_canvas.grid(row=0, column=0, sticky='nsew')

        self.proc_canvas = tk.Canvas(left_frame, bg='black')
        self.proc_canvas.grid(row=1, column=0, sticky='nsew')
        self.proc_canvas.bind("<Button-1>", self._on_click_keypoint)

        self.proc_canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.proc_canvas.bind("<B1-Motion>", self._on_mouse_move)
        self.proc_canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        right_frame.columnconfigure(0, weight=1)

        src_box = ttk.LabelFrame(right_frame, text='Źródło danych')
        src_box.grid(row=0, column=0, sticky='ew', padx=5, pady=5)
        ttk.Button(src_box, text='Otwórz folder (obrazy)', command=self._open_image_folder).grid(row=0, column=0,
                                                                                                 sticky='ew')
        ttk.Button(src_box, text='Otwórz folder DICOM', command=self._open_dicom_folder).grid(row=0, column=1,
                                                                                              sticky='ew')
        if OPENCV_AVAILABLE:
            ttk.Button(src_box, text='Lista kamer', command=self._list_cameras).grid(row=0, column=2, sticky='ew')
        else:
            ttk.Label(src_box, text='OpenCV nieznalezione').grid(row=0, column=2, sticky='ew')


        ctl = ttk.LabelFrame(right_frame, text='Sterowanie odtwarzaniem')
        ctl.grid(row=1, column=0, sticky='ew', padx=5, pady=5)
        self.play_btn = ttk.Button(ctl, text='Play', command=self._play_clicked)
        self.pause_btn = ttk.Button(ctl, text='Pause', command=self._pause_clicked)
        self.play_btn.grid(row=0, column=0)
        self.pause_btn.grid(row=0, column=1)
        ttk.Button(ctl, text='Step -1', command=lambda: self._step(-1)).grid(row=0, column=2)
        ttk.Button(ctl, text='Step +1', command=lambda: self._step(1)).grid(row=0, column=3)
        ttk.Button(ctl, text='Loop', command=self._toggle_loop).grid(row=0, column=4)

        ttk.Label(ctl, text='FPS:').grid(row=1, column=0)
        ttk.Entry(ctl, textvariable=self.fps_var, width=6).grid(row=1, column=1)
        ttk.Button(ctl, text='Apply FPS', command=self._apply_fps).grid(row=1, column=2)

        ttk.Label(ctl, text='Buffer size:').grid(row=1, column=3)
        ttk.Entry(ctl, textvariable=self.buf_var, width=6).grid(row=1, column=4)
        ttk.Button(ctl, text='Apply buffer', command=self._apply_buffer_size).grid(row=1, column=5)

        alg = ttk.LabelFrame(right_frame, text='Algorytm')
        alg.grid(row=2, column=0, sticky='ew', padx=5, pady=5)

        alg_list = (
                list(ConvolutionAlgorithm.PREDEFINED.keys())
                + ["FAST", "SIFT", "SURF", "BRISK", "YOLO"]
        )

        try:
            _ = cv2.xfeatures2d.SURF_create()
        except Exception:
            if "SURF" in alg_list:
                alg_list.remove("SURF")

        self.alg_combo = ttk.Combobox(alg, values=alg_list)
        self.alg_combo.set('None')
        self.alg_combo.grid(row=0, column=0, sticky='ew')
        ttk.Button(alg, text='Apply', command=self._apply_algorithm).grid(row=0, column=1)

        ann = ttk.LabelFrame(right_frame, text='Adnotacje')
        ann.grid(row=8, column=0, sticky='ew', padx=5, pady=5)

        ttk.Button(
            ann,
            text='Annotation mode ON / OFF',
            command=self._toggle_annotation_mode
        ).grid(row=0, column=0, sticky='ew')

        cls_box = ttk.LabelFrame(right_frame, text='Klasy')
        cls_box.grid(row=9, column=0, sticky='ew', padx=5, pady=5)

        self.class_combo = ttk.Combobox(
            cls_box,
            textvariable=self.class_var,
            values=self.class_names,
            state="readonly"
        )
        self.class_combo.grid(row=0, column=0, sticky='ew')

        self.class_combo.bind(
            "<<ComboboxSelected>>",
            lambda e: self._on_class_selected()
        )

        ttk.Button(
            cls_box,
            text='Dodaj klasę',
            command=self._add_class
        ).grid(row=0, column=1, sticky='ew')

        cls_box.columnconfigure(0, weight=1)

        ttk.Button(
            ann,
            text='Zapisz adnotacje (YOLO)',
            command=self._save_annotations
        ).grid(row=1, column=0, sticky='ew')

        tpl = ttk.LabelFrame(right_frame, text='Template matching')
        tpl.grid(row=3, column=0, sticky='ew', padx=5, pady=5)

        ttk.Button(tpl, text='Wczytaj template', command=self._load_template).grid(row=0, column=0, sticky='ew')
        ttk.Button(tpl, text='Usuń template', command=self._clear_template).grid(row=0, column=1, sticky='ew')

        yolo_box = ttk.LabelFrame(right_frame, text='YOLO')
        yolo_box.grid(row=4, column=0, sticky='ew', padx=5, pady=5)

        ttk.Button(yolo_box, text='Wybierz model (.pt)', command=self._select_yolo_model).grid(
            row=0, column=0, columnspan=2, sticky='ew'
        )

        ttk.Label(yolo_box, text='Confidence').grid(row=1, column=0, sticky='w')

        conf_slider = ttk.Scale(
            yolo_box,
            from_=0.05,
            to=1.0,
            variable=self.yolo_conf_var,
            command=lambda e: self._update_yolo_conf()
        )
        conf_slider.grid(row=1, column=1, sticky='ew')

        yolo_box.columnconfigure(1, weight=1)

        train_box = ttk.LabelFrame(right_frame, text='Trening YOLO')
        train_box.grid(row=10, column=0, sticky='ew', padx=5, pady=5)

        ttk.Label(train_box, text='Epoki').grid(row=0, column=0, sticky='w')
        ttk.Entry(train_box, textvariable=self.train_epochs_var, width=6).grid(row=0, column=1)

        ttk.Label(train_box, text='Batch').grid(row=1, column=0, sticky='w')
        ttk.Entry(train_box, textvariable=self.train_batch_var, width=6).grid(row=1, column=1)

        ttk.Label(train_box, text='Img size').grid(row=2, column=0, sticky='w')
        ttk.Entry(train_box, textvariable=self.train_imgsz_var, width=6).grid(row=2, column=1)

        ttk.Button(
            train_box,
            text='Start trening',
            command=self._start_yolo_training
        ).grid(row=3, column=0, columnspan=2, sticky='ew')

        rec = ttk.LabelFrame(right_frame, text='Nagrywanie')
        rec.grid(row=5, column=0, sticky='ew', padx=5, pady=5)
        ttk.Button(rec, text='Start Recording', command=self._start_record).grid(row=0, column=0)
        ttk.Button(rec, text='Stop Recording', command=self._stop_record).grid(row=0, column=1)

        meta = ttk.LabelFrame(right_frame, text='Metadane')
        meta.grid(row=6, column=0, sticky='nsew', padx=5, pady=5)
        meta.rowconfigure(0, weight=1)
        self.meta_tree = ttk.Treeview(meta, columns=('k', 'v'), show='headings')
        self.meta_tree.heading('k', text='Atrybut')
        self.meta_tree.heading('v', text='Wartość')
        self.meta_tree.grid(row=0, column=0, sticky='nsew')

        self.status_var = tk.StringVar(value='Gotowe')
        self.match_percent_var = tk.StringVar(value="Match: 0%")

        ttk.Label(right_frame, textvariable=self.status_var).grid(row=6, column=0, sticky='ew')
        ttk.Label(right_frame, textvariable=self.match_percent_var).grid(row=7, column=0, sticky='ew')

        self.bind('<space>', lambda e: self._play_clicked())
        self.bind('<Left>', lambda e: self._step(-1))
        self.bind('<Right>', lambda e: self._step(1))

    def _open_image_folder(self):
        print('[GUI] Otwórz folder obrazów - kliknięto')
        folder = filedialog.askdirectory(title='Wybierz folder z obrazami')
        if not folder:
            print('[GUI] Otwórz folder obrazów - anulowano')
            return
        src = ImageSequenceSource(folder)
        if not src.open():
            messagebox.showerror('Błąd','Nie udało się otworzyć folderu')
            print('[GUI] Otwórz folder obrazów - błąd otwarcia')
            return
        print(f'[GUI] Otwieram źródło: obrazy z {folder}')
        self._set_source(src, f'Images: {folder}')

    def _open_dicom_folder(self):
        print('[GUI] Otwórz folder DICOM - kliknięto')
        folder = filedialog.askdirectory(title='Wybierz folder z plikami DICOM')
        if not folder:
            print('[GUI] Otwórz DICOM - anulowano')
            return
        src = DicomSource(folder)
        ok = src.open()
        if not ok:
            messagebox.showerror('Błąd','Nie udało się wczytać folderu DICOM (brak lub błąd plików)')
            print('[GUI] Otwórz DICOM - błąd otwarcia folderu')
            return
        print(f'[GUI] Otwieram DICOM: {folder} (seria: {len(src.datasets)} klatek)')
        self._set_source(src, f'DICOM: {folder}')
        self._populate_metadata_from_dicom(src)

    def _on_click_keypoint(self, event):
        if not isinstance(self.algorithm, KeypointMatcher):
            return

        kp_list = self.algorithm.last_kp
        desc = self.algorithm.last_desc
        if kp_list is None or desc is None:
            return

        cx, cy = event.x, event.y

        if not hasattr(self, "proc_tk"):
            return

        disp_w = self.proc_canvas.winfo_width()
        disp_h = self.proc_canvas.winfo_height()
        img_w = self.proc_tk.width()
        img_h = self.proc_tk.height()

        scale_x = img_w / disp_w
        scale_y = img_h / disp_h

        img_x = cx * scale_x
        img_y = cy * scale_y

        nearest = None
        nearest_d = 999999
        nearest_idx = -1

        for i, kp in enumerate(kp_list):
            dx = kp.pt[0] - img_x
            dy = kp.pt[1] - img_y
            dist = dx * dx + dy * dy
            if dist < nearest_d:
                nearest_d = dist
                nearest = kp
                nearest_idx = i

        if nearest is None:
            return

        desc_vec = desc[nearest_idx] if desc is not None else None

        self.meta_tree.delete(*self.meta_tree.get_children())

        self.meta_tree.insert("", "end", values=("x", f"{nearest.pt[0]:.2f}"))
        self.meta_tree.insert("", "end", values=("y", f"{nearest.pt[1]:.2f}"))
        self.meta_tree.insert("", "end", values=("size", f"{nearest.size:.2f}"))
        self.meta_tree.insert("", "end", values=("response", f"{nearest.response:.4f}"))
        self.meta_tree.insert("", "end", values=("angle", f"{nearest.angle:.2f}"))
        self.meta_tree.insert("", "end", values=("octave", str(nearest.octave)))

        if desc_vec is not None:
            self.meta_tree.insert("", "end", values=("descriptor", " ".join(str(int(v)) for v in desc_vec)))

    def _on_mouse_down(self, event):
        if not self.annotation_mode:
            return
        x, y = self._canvas_to_image_coords(event.x, event.y)
        self.current_rect = (x, y, x, y)

    def _on_mouse_move(self, event):
        if not self.annotation_mode or self.current_rect is None:
            return
        x1, y1, _, _ = self.current_rect
        x2, y2 = self._canvas_to_image_coords(event.x, event.y)
        self.current_rect = (x1, y1, x2, y2)

    def _on_mouse_up(self, event):
        if not self.annotation_mode or self.current_rect is None:
            return

        x1, y1, x2, y2 = self.current_rect
        if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
            self.annotations.append((x1, y1, x2, y2, self.current_class_id))
            print("[ANNOT] bbox added (IMAGE COORDS):", self.annotations[-1])

        self.current_rect = None

    def _list_cameras(self):
        print('[GUI] Lista kamer - kliknięto')
        if not OPENCV_AVAILABLE:
            messagebox.showinfo('Info','OpenCV nie jest dostępne')
            print('[GUI] Lista kamer - OpenCV brak')
            return
        cams = []
        for i in range(6):
            cap = cv2.VideoCapture(i)
            if cap is not None and cap.isOpened():
                cams.append(i)
                cap.release()
        if not cams:
            messagebox.showinfo('Info','Nie znaleziono kamer')
            print('[GUI] Lista kamer - brak kamer')
            return
        sel = simpledialog.askinteger('Wybierz kamerę', f'Dostępne indeksy: {cams}\nWprowadź indeks')
        if sel is None:
            print('[GUI] Lista kamer - anulowano wybór')
            return
        src = CameraSource(sel)
        if not src.open():
            messagebox.showerror('Błąd','Nie udało się otworzyć kamery')
            print('[GUI] Lista kamer - nie udało się otworzyć kamery')
            return
        print(f'[GUI] Otwieram kamerę {sel}')
        self._set_source(src, f'Camera {sel}')

    def _set_source(self, source: IDataSource, name:str):
        print('[GUI] _set_source: zatrzymywanie istniejącej akwizycji')
        self._stop_acquisition()
        self.ring.clear()
        self.playback.index = 0
        self.current_source = source
        self.current_source_name.set(name)
        self.playback.fps = max(1, int(self.fps_var.get()))
        print('[GUI] _set_source: start akwizycji')
        self._start_acquisition()
        self.status_var.set(f'Otworzono: {name}')
        print('[GUI] _set_source: źródło ustawione')

    def _populate_metadata_from_dicom(self, src:DicomSource):
        self.meta_tree.delete(*self.meta_tree.get_children())
        try:
            if src.datasets:
                entry = src.datasets[0]
                ds = entry if not isinstance(entry, tuple) else entry[0]
                for elem in ds:
                    if elem.keyword == 'PixelData':
                        continue
                    name = elem.keyword if elem.keyword else elem.name
                    try:
                        sval = str(elem.value)
                    except Exception:
                        sval = '<unprintable>'
                    if sval and sval.strip():
                        self.meta_tree.insert('', 'end', values=(name, sval))
        except Exception as e:
            print('meta err', e)

    def _start_acquisition(self):
        if self.current_source is None:
            return
        try:
            self.current_source.start()
        except Exception:
            pass
        self.acq_stop_event.clear()
        self.acq_thread = threading.Thread(target=self._acquisition_loop, daemon=True)
        self.acq_thread.start()
        print('[GUI] Akwizycja wystartowała (app puller)')

    def _stop_acquisition(self):
        self.acq_stop_event.set()
        if self.acq_thread:
            self.acq_thread.join(timeout=1.0)
            self.acq_thread = None
        if self.current_source:
            try:
                self.current_source.close()
            except Exception:
                pass
        print('[GUI] Akwizycja zatrzymana')


    def _acquisition_loop(self):
        src = self.current_source
        while not self.acq_stop_event.is_set():
            t0 = time.time()
            try:
                frame, meta = src.read_frame()
            except Exception as e:
                print('read frame err', e)
                frame, meta = None, None
            if frame is None:
                if isinstance(src, CameraSource) or isinstance(src, VideoFileSource):
                    time.sleep(0.002)
                    continue
                else:
                    break
            self.ring.push(frame, meta)

            if self.recording and self.record_folder:
                try:
                    ext = '.jpg'
                    ts = int(time.time() * 1000)
                    fname = os.path.join(self.record_folder, f'frame_{ts}{ext}')
                    if OPENCV_AVAILABLE:
                        bgr = frame[:, :, ::-1]
                        ret, enc = cv2.imencode(ext, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        if ret:
                            with open(fname, 'wb') as f:
                                f.write(enc.tobytes())
                    else:
                        Image.fromarray(frame).save(fname)
                except Exception as e:
                    print('record err', e)

            fps_now = max(1, int(self.fps_var.get()))
            interval = 1.0 / fps_now
            elapsed = time.time() - t0
            to_sleep = interval - elapsed
            if to_sleep > 0:
                time.sleep(min(to_sleep, 0.04))
        print('[GUI] acquisition loop ended')

    def _ui_update_loop(self):
        try:
            if self.playback.playing:

                self.playback.fps = max(1, int(self.fps_var.get()))
                idx = self.playback.update_for_play()
                f, m = self.ring.get(idx)
                if f is not None:
                    p = self.algorithm.process(f)
                    # Jeśli to KeypointMatcher — pokaż % zgodności
                    if isinstance(self.algorithm, KeypointMatcher):
                        perc = getattr(self.algorithm, "last_match_percent", 0.0)
                        self.match_percent_var.set(f"Match: {perc:.1f}%")

                    self._display_frames(f, p)
            else:
                idx = self.playback.index
                f, m = self.ring.get(idx)
                if f is not None:
                    p = self.algorithm.process(f)
                    # Jeśli to KeypointMatcher — pokaż % zgodności
                    if isinstance(self.algorithm, KeypointMatcher):
                        perc = getattr(self.algorithm, "last_match_percent", 0.0)
                        self.match_percent_var.set(f"Match: {perc:.1f}%")

                    self._display_frames(f, p)
                else:
                    f2, m2 = self.ring.latest()
                    if f2 is not None:
                        p2 = self.algorithm.process(f2)
                        self._display_frames(f2, p2)
            self.status_var.set(f'Frames in buffer: {self.ring.size}/{self.ring.capacity} | Fill: {self.ring.get_fill_ratio():.2f}')
        except Exception as e:
            print('UI update err', e)
        finally:
            self.after(30, self._ui_update_loop)

    def _display_frames(self, src_frame, proc_frame):
        if src_frame is not None:
            pil = numpy_img_to_pil(src_frame)
            w = self.src_canvas.winfo_width()
            h = self.src_canvas.winfo_height()
            if w < 10 or h < 10:
                w, h = 800, 400
            pil = pil.resize(self._fit_size(pil.size, (w,h)), Image.NEAREST)
            self.src_tk = ImageTk.PhotoImage(pil)
            self.src_canvas.delete('all')
            self.src_canvas.create_image(0,0,anchor='nw',image=self.src_tk)
        if proc_frame is not None:
            pil2 = numpy_img_to_pil(proc_frame)
            w2 = self.proc_canvas.winfo_width()
            h2 = self.proc_canvas.winfo_height()
            if w2 < 10 or h2 < 10:
                w2, h2 = 800, 400
            orig_w, orig_h = pil2.size
            new_w, new_h = self._fit_size(pil2.size, (w2, h2))

            scale = new_w / orig_w

            pil2 = pil2.resize((new_w, new_h), Image.NEAREST)
            self.proc_tk = ImageTk.PhotoImage(pil2)

            self.proc_canvas.delete('all')

            # centrowanie obrazu
            off_x = (w2 - new_w) // 2
            off_y = (h2 - new_h) // 2

            self.proc_canvas.create_image(off_x, off_y, anchor='nw', image=self.proc_tk)

            # zapamiętanie mapowania
            self.proc_img_offset = (off_x, off_y)
            self.proc_img_scale = scale
            self.proc_img_size = (orig_w, orig_h)
        if self.annotation_mode:
            off_x, off_y = self.proc_img_offset
            scale = self.proc_img_scale

            for (x1, y1, x2, y2, cls_id) in self.annotations:
                cx1 = int(x1 * scale + off_x)
                cy1 = int(y1 * scale + off_y)
                cx2 = int(x2 * scale + off_x)
                cy2 = int(y2 * scale + off_y)

                self.proc_canvas.create_rectangle(
                    cx1, cy1, cx2, cy2,
                    outline='red',
                    width=2
                )

            if self.current_rect:
                x1, y1, x2, y2 = self.current_rect
                cx1 = int(x1 * scale + off_x)
                cy1 = int(y1 * scale + off_y)
                cx2 = int(x2 * scale + off_x)
                cy2 = int(y2 * scale + off_y)

                self.proc_canvas.create_rectangle(
                    cx1, cy1, cx2, cy2,
                    outline='yellow',
                    dash=(4, 2),
                    width=2
                )

    def _fit_size(self, src_size, dest_size):
        sw, sh = src_size
        dw, dh = dest_size
        scale = min(dw/sw, dh/sh)
        return (max(1,int(sw*scale)), max(1,int(sh*scale)))

    def _canvas_to_image_coords(self, x, y):
        off_x, off_y = self.proc_img_offset
        scale = self.proc_img_scale
        img_w, img_h = self.proc_img_size

        ix = (x - off_x) / scale
        iy = (y - off_y) / scale

        ix = max(0, min(ix, img_w - 1))
        iy = max(0, min(iy, img_h - 1))

        return int(ix), int(iy)

    def _play_clicked(self):
        print('[GUI] Play clicked')
        with self.playback.lock:
            if self.playback.index >= max(0, self.ring.size-1) and self.ring.size>0:
                self.playback.index = 0
        self.playback.play()
        print('[GUI] Play: playing started/resumed')

    def _pause_clicked(self):
        print('[GUI] Pause clicked')
        self.playback.pause()
        print(f'[GUI] Pause: paused at index {self.playback.index}')

    def _step(self, delta):
        print(f'[GUI] Step {delta} clicked')
        idx = self.playback.step(delta)
        f, m = self.ring.get(idx)
        if f is not None:
            p = self.algorithm.process(f)
            self._display_frames(f, p)
        print(f'[GUI] Step applied, now at index {idx}')

    def _toggle_loop(self):
        self.playback.loop = not self.playback.loop
        print(f'[GUI] Toggle loop clicked -> loop={self.playback.loop}')
        self.status_var.set(f'Loop: {self.playback.loop}')

    def _toggle_annotation_mode(self):
        self.annotation_mode = not self.annotation_mode
        self.current_rect = None

        if self.annotation_mode:
            self.status_var.set("Annotation mode: ON")
        else:
            self.status_var.set("Annotation mode: OFF")

    def _add_class(self):
        name = simpledialog.askstring("Nowa klasa", "Podaj nazwę klasy:")
        if not name:
            return

        if name in self.class_names:
            messagebox.showinfo("Info", "Taka klasa już istnieje.")
            return

        self.class_names.append(name)
        self.class_combo["values"] = self.class_names
        self.class_var.set(name)
        self.current_class_id = self.class_names.index(name)

        print("[CLASS] Dodano klasę:", name)

    def _on_class_selected(self):
        name = self.class_var.get()
        if name in self.class_names:
            self.current_class_id = self.class_names.index(name)
            print("[CLASS] Wybrano klasę:", name)

    def _save_annotations(self):
        if not self.annotations:
            messagebox.showinfo("Info", "Brak adnotacji do zapisu.")
            return

        base = filedialog.askdirectory(title="Wybierz folder datasetu")
        if not base:
            return

        img_dir = os.path.join(base, "images", "train")
        lbl_dir = os.path.join(base, "labels", "train")

        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        # aktualna klatka
        frame, _ = self.ring.get(self.playback.index)
        if frame is None:
            messagebox.showerror("Błąd", "Brak obrazu.")
            return

        h, w = frame.shape[:2]
        name = f"img_{int(time.time() * 1000)}"

        # zapis obrazu
        Image.fromarray(frame).save(os.path.join(img_dir, name + ".jpg"))

        # zapis label YOLO
        with open(os.path.join(lbl_dir, name + ".txt"), "w") as f:
            for x1, y1, x2, y2, cls_id in self.annotations:
                xc = ((x1 + x2) / 2) / w
                yc = ((y1 + y2) / 2) / h
                bw = abs(x2 - x1) / w
                bh = abs(y2 - y1) / h

                f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        self.annotations.clear()
        self.status_var.set("Adnotacje zapisane (YOLO)")
        print("[YOLO] Zapisano adnotacje")

    def _start_yolo_training(self):
        if self.training_running:
            messagebox.showinfo("Info", "Trening już trwa.")
            return

        dataset_dir = filedialog.askdirectory(title="Wybierz folder datasetu YOLO")
        if not dataset_dir:
            return

        yaml_path = os.path.join(dataset_dir, "data.yaml")
        if not os.path.exists(yaml_path):
            messagebox.showerror("Błąd", "Brak pliku data.yaml w dataset.")
            return

        self.training_running = True
        self.status_var.set("YOLO training started...")

        self.training_thread = threading.Thread(
            target=self._yolo_training_thread,
            args=(yaml_path,),
            daemon=True
        )
        self.training_thread.start()

    def _yolo_training_thread(self, yaml_path):
        try:
            base_model = self.yolo_model_path or "yolov8n.pt"
            model = YOLO(base_model)

            epochs = int(self.train_epochs_var.get())
            batch = int(self.train_batch_var.get())
            imgsz = int(self.train_imgsz_var.get())

            print("[YOLO TRAIN] start")
            model.train(
                data=yaml_path,
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                verbose=True
            )

            out_dir = model.trainer.save_dir
            best_model = os.path.join(out_dir, "weights", "best.pt")

            self.after(0, lambda: self._on_training_finished(best_model))


        except Exception as err:

            print("[YOLO TRAIN] error:", err)

            msg = str(err)

            self.after(0, lambda m=msg: messagebox.showerror("Błąd treningu", m))

            self.training_running = False

    def _on_training_finished(self, model_path):
        self.training_running = False
        self.status_var.set("YOLO training finished")

        if os.path.exists(model_path):
            self.algorithm = YoloDetectionAlgorithm(model_path=model_path)
            self.yolo_model_path = model_path
            self.status_var.set(f"Używany model: {os.path.basename(model_path)}")
            print("[YOLO] Loaded trained model:", model_path)
        else:
            messagebox.showerror("Błąd", "Nie znaleziono wytrenowanego modelu.")

    def _apply_fps(self):
        print('[GUI] Apply FPS clicked')
        newfps = max(1, int(self.fps_var.get()))
        self.playback.fps = newfps
        self.status_var.set(f'FPS ustawione na {newfps}')
        print(f'[GUI] FPS ustawione na {newfps}')

    def _apply_buffer_size(self):
        print('[GUI] Apply buffer clicked')
        try:
            newcap = max(1, int(self.buf_var.get()))
        except Exception:
            messagebox.showerror('Błąd','Nieprawidłowy rozmiar bufora')
            print('[GUI] Apply buffer - nieprawidłowy rozmiar')
            return
        if newcap == self.ring.capacity:
            print('[GUI] Apply buffer - bez zmian')
            return
        print('[GUI] Apply buffer - zatrzymuję akwizycję by zmienić rozmiar bufora')
        cur_src = self.current_source
        self._stop_acquisition()
        new_ring = FrameRingBuffer(newcap)
        with self.ring.lock:
            start_idx = max(0, self.ring.size - newcap)
            for i in range(start_idx, self.ring.size):
                f, m = self.ring.get(i)
                if f is not None:
                    new_ring.push(f, m)
        self.ring = new_ring
        self.playback.ring = new_ring
        self.buf_var.set(newcap)
        self.status_var.set(f'Zmieniono rozmiar bufora na {newcap}')
        print(f'[GUI] Apply buffer - nowy rozmiar {newcap}, restart akwizycji (jeśli była otwarta)')
        if cur_src is not None:
            self.current_source = cur_src
            self._start_acquisition()

    def _apply_algorithm(self):
        sel = self.alg_combo.get()
        print(f'[GUI] Apply algorithm clicked -> {sel}')

        if sel in ("FAST", "SIFT", "SURF", "BRISK"):
            # tworzymy nowy algorytm i nadpisujemy poprzedni
            self.algorithm = KeypointMatcher(algo=sel)
            self.status_var.set(f'Algorytm: KeypointMatcher ({sel})')
            print(f'[GUI] Algorytm ustawiony: KeypointMatcher ({sel})')
            return
        if sel == "YOLO":
            self.algorithm = YoloDetectionAlgorithm()
            self.status_var.set("Algorytm: YOLO")
            return
        self.algorithm.configure(kernel_name=sel)
        self.status_var.set(f'Algorytm: {self.algorithm.name()}')
        print(f'[GUI] Algorytm ustawiony: {self.algorithm.name()}')

    def _select_yolo_model(self):
        if not isinstance(self.algorithm, YoloDetectionAlgorithm):
            messagebox.showinfo("Info", "Najpierw wybierz algorytm YOLO.")
            return

        path = filedialog.askopenfilename(
            title="Wybierz model YOLO",
            filetypes=[("YOLO model", "*.pt")]
        )

        if not path:
            return

        try:
            self.algorithm.configure(model_path=path)
            self.yolo_model_path = path
            self.status_var.set(f"YOLO model: {os.path.basename(path)}")
            print("[YOLO] Model loaded:", path)
        except Exception as e:
            messagebox.showerror("Błąd", f"Nie udało się wczytać modelu:\n{e}")

    def _update_yolo_conf(self):
        if isinstance(self.algorithm, YoloDetectionAlgorithm):
            self.algorithm.configure(conf=self.yolo_conf_var.get())

    def _load_template(self):
        """Wczytuje obraz template i przekazuje go do KeypointMatcher"""
        if not isinstance(self.algorithm, KeypointMatcher):
            messagebox.showinfo("Info", "Najpierw wybierz FAST / SIFT / SURF / BRISK w algorytmach.")
            return

        path = filedialog.askopenfilename(
            title="Wybierz obraz template",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff")]
        )

        if not path:
            return

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img is None:
            messagebox.showerror("Błąd", "Nie udało się wczytać obrazu template.")
            return

        self.algorithm.set_template(img)


        self.status_var.set(f"Wczytano template: {path}")
        print("[GUI] Template loaded:", path)

    def _clear_template(self):
        if isinstance(self.algorithm, KeypointMatcher):
            self.algorithm.clear_template()
            self.status_var.set("Template wyczyszczony.")
            print("[GUI] Template cleared")

    def _start_record(self):
        print('[GUI] Start Recording clicked')
        folder = filedialog.askdirectory(title='Folder zapisu nagrania')
        if not folder:
            print('[GUI] Start Recording - anulowano')
            return
        self.recording = True
        self.record_folder = folder
        print(f'[GUI] Nagrywanie zaczęte do folderu {folder}')
        self.status_var.set(f'Recording to {folder}')

    def _stop_record(self):
        print('[GUI] Stop Recording clicked')
        self.recording = False
        self.record_folder = None
        self.status_var.set('Recording stopped')
        print('[GUI] Nagrywanie zatrzymane')

    def on_close(self):
        print('[GUI] Zamknięcie aplikacji - zatrzymuję akwizycję')
        self._stop_acquisition()
        self.destroy()

if __name__ == '__main__':
    app = StreamApp()
    app.protocol('WM_DELETE_WINDOW', app.on_close)
    app.mainloop()
