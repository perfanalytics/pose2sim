#!/usr/bin/env python
# -*- coding: utf-8 -*-


'''
###########################################################################
## POSE ESTIMATION                                                       ##
###########################################################################

    Estimate pose from a video file or a folder of images and 
    write the results to JSON files, videos, and/or images.
    Results can optionally be displayed in real time.

    Supported models: HALPE_26 (default, body and feet), COCO_133 (body, feet, hands), COCO_17 (body)
    Supported modes: lightweight, balanced, performance (edit paths at rtmlib/tools/solutions if you 
    need nother detection or pose models)

    Optionally gives consistent person ID across frames (slower but good for 2D analysis)
    Optionally runs detection every n frames and inbetween tracks points (faster but less accurate).

    If a valid cuda installation is detected, uses the GPU with the ONNXRuntime backend. Otherwise, 
    uses the CPU with the OpenVINO backend.

    INPUTS:
    - videos or image folders from the video directory
    - a Config.toml file

    OUTPUTS:
    - JSON files with the detected keypoints and confidence scores in the OpenPose format
    - Optionally, videos and/or image files with the detected keypoints 
'''


## INIT
import os
import platform
import json
import re
import logging
import ast
import shutil
from tqdm import tqdm
from anytree import RenderTree
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import threading

from rtmlib import PoseTracker, BodyWithFeet, Wholebody, Body, Hand, Custom, Animal, draw_skeleton
from rtmlib.tools.object_detection.post_processings import nms
from rtmlib.tools.base import RTMLIB_SETTINGS
from Pose2Sim.common import natural_sort_key, sort_people_sports2d, sort_people_deepsort,\
                        colors, thickness, draw_bounding_box, draw_keypts, draw_skel, bbox_xyxy_compute, \
                        get_screen_size, calculate_display_size, is_video_file, is_image_file, get_max_workers
from Pose2Sim.skeletons import *

np.set_printoptions(legacy='1.21') # otherwise prints np.float64(3.0) rather than 3.0
import warnings # Silence numpy and CoreML warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="All-NaN slice encountered")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in scalar divide")
warnings.filterwarnings("ignore", message=".*Input.*has a dynamic shape.*but the runtime shape.*has zero elements.*")

## FIXED
# # Not safe, but to be used until OpenMMLab/RTMlib's SSL certificates are updated
# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

## FIXED
# # Patch rtmlib URLs to use HuggingFace mirror (OpenMMLab seems to have shut down)
# def _patch_rtmlib_urls(hf_repo="DavidPagnon/rtmlib_models"):
#     '''
#     Monkey-patches all high-level rtmlib classes (solutions).
#     For each URL value, extracts the filename (stem + ext, trying .onnx if
#     original is .zip) and looks it up in the HF index. If found, replaces
#     the URL. Logs a warning for any URL it cannot resolve.
#     '''
#
#     def build_hf_filename_index(hf_repo=hf_repo):
#         '''
#         Lists every file in the HF dataset repo and returns a dict:
#         { "model_filename.onnx": "https://huggingface.co/datasets/.../resolve/main/path/to/model_filename.onnx" }
#         '''
#         from huggingface_hub import list_repo_files
#         index = {}
#         base = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/"
#         for path in list_repo_files(hf_repo, repo_type="dataset"):
#             filename = path.split("/")[-1]
#             index[filename] = base + path
#         logging.info(f"HF repo index built: {len(index)} files found in '{hf_repo}'.")
#         return index
# 
#     def rewrite(url):
#         '''
#         Find matching URL in HF repo or return original if not found
#         '''
#         filename = url.split("/")[-1]
#         stem     = Path(filename).stem
#         # Look for the same filename in the HF repo, trying both .zip and .onnx
#         for candidate in (stem + ".onnx",):
#             if candidate in index:
#                 new_url = index[candidate]
#                 return new_url
#
#     index = build_hf_filename_index(hf_repo)
#
#     # All rtmlib solution classes that carry a MODE dict with URLs
#     patched, failed = [], []
#     from rtmlib import BodyWithFeet, Wholebody, Body, Hand, Animal
#     for cls in [BodyWithFeet, Wholebody, Body, Hand, Animal]:
#         if not hasattr(cls, 'MODE'):
#             continue
#         for mode_name, cfg in cls.MODE.items():
#             for key, val in cfg.items():
#                 if not isinstance(val, str) or not val.startswith("http"):
#                     continue
#                 new_val = rewrite(val)
#                 if new_val != val:
#                     cls.MODE[mode_name][key] = new_val
#                     patched.append(f"{cls.__name__}['{mode_name}']['{key}']")
#                 else:
#                     failed.append(val)
# 
#     logging.info(f"rtmlib URL patch: {len(patched)} URLs redirected, {len(failed)} unresolved.")
# 
# _patch_rtmlib_urls(hf_repo="DavidPagnon/rtmlib_models")


## CONSTANTS
DEFAULT_BLUR_TYPE = 'blur' # 'blur' or 'black'
DEFAULT_BLUR_INTENSITY = "medium" # low, medium, high
DEFAULT_BLUR_SHAPE = "rectangle" # 'polygon' or 'rectangle'
DEFAULT_BLUR_SIZE = "small" # 'small', 'medium', 'large'
DEFAULT_CONFIDENCE_THRESHOLD = 0.0 # Face keypoint confidence threshold (often low confidence).


## AUTHORSHIP INFORMATION
__author__ = "HunMin Kim, David Pagnon"
__copyright__ = "Copyright 2021, Pose2Sim"
__credits__ = ["HunMin Kim", "David Pagnon"]
__license__ = "BSD 3-Clause License"
__version__ = version('pose2sim')
__maintainer__ = "David Pagnon"
__email__ = "contact@david-pagnon.com"
__status__ = "Development"


## FUNCTIONS
def setup_pose_tracker(ModelClass, det_frequency, mode, tracking, backend, device):
    '''
    Set up the RTMLib pose tracker with the appropriate model and backend.
    If CUDA is available, use it with ONNXRuntime backend; else use CPU with openvino

    INPUTS:
    - ModelClass: class. The RTMlib model class to use for pose detection (Body, BodyWithFeet, Wholebody)
    - det_frequency: int. The frequency of pose detection (every N frames)
    - mode: str. The mode of the pose tracker ('lightweight', 'balanced', 'performance')
    - tracking: bool. Whether to track persons across frames with RTMlib tracker
    - backend: str. The backend to use for pose detection (onnxruntime, openvino, opencv)
    - device: str. The device to use for pose detection (cpu, cuda, rocm, mps)

    OUTPUTS:
    - pose_tracker: PoseTracker. The initialized pose tracker object    
    '''

    backend, device = setup_backend_device(backend=backend, device=device)

    # Initialize the pose tracker with Halpe26 model
    pose_tracker = PoseTracker(
        ModelClass,
        det_frequency=det_frequency,
        mode=mode,
        backend=backend,
        device=device,
        tracking=tracking,
        to_openpose=False)
        
    return pose_tracker


def get_model_names(pose_model):
    '''
    Map the pose_model of Config.toml (any case, or alias) to:
    - model_name: keypoint set output by the pose estimator
    - skeleton_name: skeleton used for the analysis (name in skeletons.py or Config.toml)
    '''

    name = pose_model.upper()
    aliases = {
        'HALPE_26': ('HALPE_26', 'HALPE_26'),
        'BODY_WITH_FEET': ('HALPE_26', 'HALPE_26'),
        'LOWER_BODY': ('HALPE_26', 'HALPE_26_LOWER'),
        'HALPE_26_LOWER': ('HALPE_26', 'HALPE_26_LOWER'),
        'COCO_133': ('COCO_133', 'COCO_133'),
        'WHOLE_BODY': ('COCO_133', 'COCO_133'),
        'COCO_133_WRIST': ('COCO_133', 'COCO_133_WRIST'),
        'WHOLE_BODY_WRIST': ('COCO_133', 'COCO_133_WRIST'),
        'COCO_17': ('COCO_17', 'COCO_17'),
        'BODY': ('COCO_17', 'COCO_17'),
        'HAND_21': ('HAND_21', 'HAND_21'),
        'HAND': ('HAND_21', 'HAND_21'),
        'FACE_106': ('FACE_106', 'FACE_106'),
        'FACE': ('FACE_106', 'FACE_106'),
        'ANIMAL2D_17': ('ANIMAL2D_17', 'ANIMAL2D_17'),
        'ANIMAL': ('ANIMAL2D_17', 'ANIMAL2D_17'),
    }
    
    # If the pose_model is not in the aliases, use it as both model_name and skeleton_name
    model_name, skeleton_name = aliases.get(name, (name, name))
    
    return model_name, skeleton_name


def setup_model_class_mode(pose_model, mode, config_dict={}, log=True):
    '''
    Set up the skeleton, pose model class and mode.
    ModelClass is None if RTMLib cannot estimate this model with the given mode
    (e.g. CUSTOM or OpenPose models whose 2D poses were computed externally).
    '''

    model_name, skeleton_name = get_model_names(pose_model)
    ModelClass = {'HALPE_26': BodyWithFeet,
                  'COCO_133': Wholebody,
                  'COCO_17': Body,
                  'HAND_21': Hand,
                  'ANIMAL2D_17': Animal}.get(model_name)
    if model_name == 'COCO_133':
        logging.warning('WHOLE_BODY AND WHOLE_BODY_WRIST ARE NOT AVAILABLE FOR COMMERCIAL PURPOSES.')
    builtin_mode = mode in ['lightweight', 'balanced', 'performance']
    if log:
        logging.info(f"Using model {model_name} for {pose_model} in {mode} mode.")

    # Read from skeletons.py or from Config.toml
    try:
        skeleton_model = eval(skeleton_name)
    except:
        try: # from Config.toml
            from anytree.importer import DictImporter
            model_name = pose_model.upper()
            skeleton_model = DictImporter().import_(config_dict.get('pose').get(pose_model)[0])
            if skeleton_model.id == 'None':
                skeleton_model.id = None
            logging.info(f"Using model {model_name} for pose estimation.")
        except:
            raise NameError(f'{pose_model} not found in skeletons.py nor in Config.toml')

    # Manually select the models if mode is a dictionary rather than 'lightweight', 'balanced', or 'performance'
    if not builtin_mode:
        try:
            from functools import partial
            try:
                mode = ast.literal_eval(mode)
            except: # if within single quotes instead of double quotes when run with sports2d --mode '''{dictionary}'''
                mode = mode.strip("'").replace('\n', '').replace(" ", "").replace(",", '", "').replace(":", '":"').replace("{", '{"').replace("}", '"}').replace('":"/',':/').replace('":"\\',':\\')
                mode = re.sub(r'"\[([^"]+)",\s?"([^"]+)\]"', r'[\1,\2]', mode) # changes "[640", "640]" to [640,640]
                mode = json.loads(mode)
            det_class = mode.get('det_class')
            det = mode.get('det_model')
            det_input_size = mode.get('det_input_size')
            pose_class = mode.get('pose_class')
            pose = mode.get('pose_model')
            pose_input_size = mode.get('pose_input_size')

            ModelClass = partial(Custom,
                        det_class=det_class, det=det, det_input_size=det_input_size,
                        pose_class=pose_class, pose=pose, pose_input_size=pose_input_size)

            if pose_class == 'ViTPose' and model_name == 'HALPE_26':
                logging.warning("ViTPose does not support 'HALPE_26' pose model. Switching to 'COCO_25'.")
                skeleton_model = eval('COCO_25')
            if pose_class == 'RTMO' and model_name != 'COCO_17':
                logging.warning("RTMO currently only supports 'Body' pose model. Switching to 'Body'.")
                skeleton_model = eval('COCO_17')
            
        except (json.JSONDecodeError, TypeError):
            logging.warning("Invalid mode. Must be 'lightweight', 'balanced', 'performance', or '''{dictionary}''' of parameters within triple quotes. Make sure input_sizes are within square brackets.")
            logging.warning('Using the default "balanced" mode.')
            mode = 'balanced'

    return skeleton_model, ModelClass, mode


def setup_backend_device(backend='auto', device='auto'):
    '''
    Set up the backend and device for the pose tracker based on the availability of hardware acceleration.
    TensorRT is not supported by RTMLib yet: https://github.com/Tau-J/rtmlib/issues/12

    If device and backend are not specified, they are automatically set up in the following order of priority:
    1. GPU with CUDA and ONNXRuntime backend (if CUDAExecutionProvider is available)
    2. GPU with ROCm and ONNXRuntime backend (if ROCMExecutionProvider is available, for AMD GPUs)
    3. GPU with MPS or CoreML and ONNXRuntime backend (for macOS systems)
    4. CPU with OpenVINO backend (default fallback)
    '''

    valid_backends = [b for b in RTMLIB_SETTINGS]
    valid_devices = set().union(*(RTMLIB_SETTINGS[b] for b in valid_backends))

    # Backend and device validation
    if backend != 'auto':
        backend = backend.lower()
        if backend not in valid_backends:
            logging.warning(f"Backend '{backend}' not recognized. Falling back to auto-detection.")
            backend = 'auto'

    if device != 'auto':
        device = device.lower()
        if device not in valid_devices:
            logging.warning(f"Device '{device}' not recognized. Falling back to auto-detection.")
            device = 'auto'

    if backend != 'auto' and device != 'auto' and device not in RTMLIB_SETTINGS[backend]:
        logging.warning(f"Device '{device}' is not available with backend '{backend}' "
                        f"(valid: {list(RTMLIB_SETTINGS[backend])}). Falling back to auto-detection.")
        backend, device = 'auto', 'auto'

    if backend == 'auto' and device != 'auto':
        logging.warning(f"Backend is set to 'auto' but device is not. Both will be determined automatically.")
    elif backend != 'auto' and device == 'auto':
        logging.warning(f"Device is set to 'auto' but backend is not. Both will be determined automatically.")

    if backend != 'auto' and device != 'auto':
        logging.info(f"Using {device} device with {backend} backend.")
        if backend == 'openvino' and platform.system() == 'Darwin':
            logging.warning(f"OpenVINO backend does not work on macOS for RTMO models.")
        return backend, device

    # Automatic determination of device and backend
    import onnxruntime as ort
    available_providers = ort.get_available_providers()

    # onnxruntime, CUDA
    try:
        import torch
        if torch.cuda.is_available() and 'CUDAExecutionProvider' in available_providers:
            logging.info("Valid CUDA installation found: using ONNXRuntime backend with GPU.")
            return 'onnxruntime', 'cuda'
    except Exception:
        pass
    
    # onnxruntime, ROCm
    if 'ROCMExecutionProvider' in available_providers:
        logging.info("Valid ROCM installation found: using ONNXRuntime backend with GPU.")
        return 'onnxruntime', 'rocm'
 
    # # Issues currently with mps inference (see https://github.com/Tau-J/rtmlib/issues/77)
    # onnxruntime, mps 
    if 'MPSExecutionProvider' in available_providers or 'CoreMLExecutionProvider' in available_providers:
        if ort.__version__ <= '1.26.0':
            logging.info("Valid MPS installation found: using ONNXRuntime backend with GPU.")
            return 'onnxruntime', 'mps'
        else:
            logging.warning("The detection models do not support 'mps' device with ONNXRuntime > 1.26.0. Please consider downgrading: `uv pip install onnxruntime==1.26.0`. Switching to ONNXRuntime backend with CPU. ")
            return 'onnxruntime', 'cpu'
 
    # openvino, cpu
    logging.info("No valid CUDA, ROCM, or MPS installation found: using OpenVINO backend with CPU. Does not work on macOS for RTMO models.")
    return 'openvino', 'cpu'


def get_face_keypoint_ids(skeleton_model):
    '''
    Return the ids of the nose, eyes[, ears], or None if the model has no face keypoints.
    '''

    name_to_id = {node.name: node.id for _, _, node in RenderTree(skeleton_model) if node.id is not None}
    if all(k in name_to_id for k in ['Nose', 'LEye', 'REye']):
        # Eyes listed in the skeleton (e.g. COCO_133)
        face_ids = [name_to_id[k] for k in ['Nose', 'LEye', 'REye']]
        if 'LEar' in name_to_id and 'REar' in name_to_id:
            face_ids += [name_to_id['LEar'], name_to_id['REar']]
    elif name_to_id.get('Nose') == 0:
        # COCO-style models (e.g. HALPE_26) output nose, eyes, ears as ids 0-4 even if not in the skeleton
        face_ids = [0, 1, 2, 3, 4]
    else:
        logging.warning('No face keypoints in this pose model: faces will not be blurred.')
        return None
    return face_ids


def save_to_openpose(json_file_path, keypoints, scores):
    '''
    Save the keypoints and scores to a JSON file in the OpenPose format

    INPUTS:
    - json_file_path: Path to save the JSON file
    - keypoints: Detected keypoints
    - scores: Confidence scores for each keypoint

    OUTPUTS:
    - JSON file with the detected keypoints and confidence scores in the OpenPose format
    '''

    # Prepare keypoints with confidence scores for JSON output
    nb_detections = len(keypoints)
    # print('results: ', keypoints, scores)
    detections = []
    for i in range(nb_detections): # nb of detected people
        keypoints_with_confidence_i = []
        for kp, score in zip(keypoints[i], scores[i]):
            keypoints_with_confidence_i.extend([kp[0].item(), kp[1].item(), score.item()])
        detections.append({
                    "person_id": [-1],
                    "pose_keypoints_2d": keypoints_with_confidence_i,
                    "face_keypoints_2d": [],
                    "hand_left_keypoints_2d": [],
                    "hand_right_keypoints_2d": [],
                    "pose_keypoints_3d": [],
                    "face_keypoints_3d": [],
                    "hand_left_keypoints_3d": [],
                    "hand_right_keypoints_3d": []
                })
            
    # Create JSON output structure
    json_output = {"version": 1.3, "people": detections}
    
    # Save JSON output for each frame
    json_output_dir = (Path(json_file_path) / '..').resolve()
    os.makedirs(json_output_dir, exist_ok=True)
    with open(json_file_path, 'w') as json_file:
        json.dump(json_output, json_file)


def run_parallel(worker_fn, items, max_workers):
    '''
    Run worker_fn(item, init_lock, cancel_event) for each item in a thread pool.
    If one worker raises, the others are cancelled and the error is re-raised.
    '''

    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    init_lock = threading.Lock()
    cancel_event = threading.Event()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(worker_fn, item, init_lock, cancel_event): item for item in items}
        try:
            remaining = set(futures.keys())
            while remaining:
                done = set()
                for future in remaining:
                    try:
                        future.result(timeout=0.1)
                        done.add(future)
                    except TimeoutError:
                        pass
                    except Exception:
                        cancel_event.set()
                        for f in futures:
                            f.cancel()
                        raise
                remaining -= done
        except KeyboardInterrupt:
            logging.warning('Pose estimation interrupted by user. Shutting down...')
            cancel_event.set()
            executor.shutdown(wait=True, cancel_futures=True)
            raise KeyboardInterrupt('Pose estimation interrupted by user. Shutting down...')

        
def process_video(video_path, pose_tracker, skeleton_model, frame_range, average_likelihood_threshold_pose, output_format, save_video, save_images, display_detection, tracking_mode, sports2d_tracking_params, deepsort_tracker, cancel_event=None, blur_faces=False):
    '''
    Estimate pose from a video file
    
    INPUTS:
    - video_path: str. Path to the input video file
    - pose_tracker: PoseTracker. Initialized pose tracker object from RTMLib
    - skeleton_model: Anytree node. The skeleton model to use for pose estimation (HALPE_26, COCO_133, COCO_17)
    - frame_range: list. Range of frames to process
    - average_likelihood_threshold_pose: float. If the average confidence score of the detected keypoints for a person is below this threshold, the person will be dropped (default: 0.5)
    - output_format: str. Output format for the pose estimation results ('openpose', 'mmpose', 'deeplabcut')
    - save_video: bool. Whether to save the output video
    - save_images: bool. Whether to save the output images
    - display_detection: bool. Whether to show real-time visualization
    - tracking_mode: str. The tracking mode to use for person tracking (deepsort, sports2d)
    - sports2d_tracking_params: tuple. Parameters for sports2d tracking mode
    - deepsort_tracker: DeepSort tracker object or None
    - cancel_event: threading. Event object to signal cancellation of processing
    - blur_faces: bool. Whether to blur faces in the saved videos/images (ignored if save_video is 'none')

    OUTPUTS:
    - JSON files with the detected keypoints and confidence scores in the OpenPose format
    - if save_video: Video file with the detected keypoints and confidence scores drawn on the frames
    - if save_images: Image files with the detected keypoints and confidence scores drawn on the frames
    '''

    cap = cv2.VideoCapture(video_path)
    cap.read()
    if cap.read()[0] == False:
        raise NameError(f"{video_path} is not a video. Images must be put in one subdirectory per camera.")
    
    pose_dir = Path(video_path).parents[1] / 'pose'
    os.makedirs(pose_dir, exist_ok=True)
    video_name_wo_ext = Path(video_path).stem
    json_output_dir = Path(pose_dir) / f'{video_name_wo_ext}_json'
    output_video_path = Path(pose_dir) / f'{video_name_wo_ext}_pose.mp4'
    img_output_dir = Path(pose_dir) / f'{video_name_wo_ext}_img'
    
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) # Get the width and height from the raw video
    fps = round(cap.get(cv2.CAP_PROP_FPS)) # Get the frame rate from the raw video

    if save_video: # Set up video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for the output video
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (W, H)) # Create the output video file
        
    if display_detection:
        screen_width, screen_height = get_screen_size()
        display_width, display_height = calculate_display_size(W, H, screen_width, screen_height, margin=50)
        cv2.namedWindow(f"Pose Estimation {Path(video_path).name}", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(f"Pose Estimation {Path(video_path).name}", display_width, display_height)

    frame_idx = 0
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f_range = [[0,total_frames] if frame_range in ('all', 'auto', []) else frame_range][0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_range[0])
    frame_idx = f_range[0]

    # Retrieve keypoint names from model
    keypoints_ids = [node.id for _, _, node in RenderTree(skeleton_model) if node.id!=None]
    kpt_id_max = max(keypoints_ids)+1

    face_ids = get_face_keypoint_ids(skeleton_model) if blur_faces and (save_video or save_images) else None
    if face_ids is not None:
        from Pose2Sim.Utilities.face_blurring import blur_faces_in_frame

    use_prediction, match_by, max_distance_px, max_unseen_frames = sports2d_tracking_params
    frames_since_last_seen = None
    with tqdm(iterable=range(*f_range), desc=f'Processing {Path(video_path).name}') as pbar:
        while cap.isOpened():
            if frame_idx in range(*f_range):
                # print('\nFrame ', frame_idx)
                success, frame = cap.read()
                if not success:
                    break
                if cancel_event and cancel_event.is_set():
                    break
            
                try: # Frames with no detection cause errors on MacOS CoreMLExecutionProvider
                    # Detect poses
                    keypoints, scores = pose_tracker(frame)

                    # Non maximum suppression (at pose level, not detection, and only using likely keypoints)
                    frame_shape = frame.shape
                    mask_scores = np.mean(scores, axis=1) > 0.2

                    likely_keypoints = np.where(mask_scores[:, np.newaxis, np.newaxis], keypoints, np.nan)
                    likely_scores = np.where(mask_scores[:, np.newaxis], scores, np.nan)
                    likely_bboxes = bbox_xyxy_compute(frame_shape, likely_keypoints, padding=0)
                    score_likely_bboxes = np.nanmean(np.where(np.isnan(likely_scores), 0, likely_scores), axis=1)

                    valid_indices = np.where(score_likely_bboxes > average_likelihood_threshold_pose)[0]
                    if len(valid_indices) > 0:
                        valid_bboxes = likely_bboxes[valid_indices]
                        valid_scores = score_likely_bboxes[valid_indices]
                        keep_valid = nms(valid_bboxes, valid_scores, nms_thr=0.45)
                        keep = valid_indices[keep_valid]
                    else:
                        keep = []
                    keypoints, scores = likely_keypoints[keep], likely_scores[keep]

                    # Track poses across frames
                    if tracking_mode == 'deepsort':
                        keypoints, scores = sort_people_deepsort(keypoints, scores, deepsort_tracker, frame, frame_idx - f_range[0])
                    if tracking_mode == 'sports2d': 
                        if 'prev_keypoints' not in locals(): # Initialization
                            prev_keypoints = keypoints
                            if use_prediction:
                                pred_displacement = np.zeros((len(keypoints), 2))
                            else:
                                pred_displacement = None
                        ret = sort_people_sports2d(prev_keypoints, keypoints, scores=scores, 
                                                match_by=match_by, pred_displacement=pred_displacement, 
                                                max_dist=max_distance_px, 
                                                max_unseen_frames=max_unseen_frames, frames_since_last_seen=frames_since_last_seen)
                        if use_prediction:
                            prev_keypoints, keypoints, scores, frames_since_last_seen, pred_displacement = ret
                        else:
                            prev_keypoints, keypoints, scores, frames_since_last_seen = ret
                    else:
                        pass

                except Exception as e:
                    logging.debug(f'Frame {frame_idx}: detection/tracking failed, filling with NaN. {e}')
                    keypoints = np.full((1,kpt_id_max,2), fill_value=np.nan)
                    scores = np.full((1,kpt_id_max), fill_value=np.nan)
                    
                # Save to json
                if 'openpose' in output_format:
                    json_file_path = Path(json_output_dir) / f'{video_name_wo_ext}_{frame_idx:06d}.json'
                    save_to_openpose(json_file_path, keypoints, scores)

                # Draw skeleton on the frame
                if display_detection or save_video or save_images:
                    # try:
                    #     # MMPose skeleton
                    #     img_show = frame.copy()
                    #     img_show = draw_skeleton(img_show, keypoints, scores, kpt_thr=0.1) # maybe change this value if 0.1 is too low
                    # except:
                        # Sports2D skeleton
                        valid_X, valid_Y, valid_scores = [], [], []
                        for person_keypoints, person_scores in zip(keypoints, scores):
                            person_X, person_Y = person_keypoints[:, 0], person_keypoints[:, 1]
                            valid_X.append(person_X)
                            valid_Y.append(person_Y)
                            valid_scores.append(person_scores)
                        img_show = frame.copy()
                        if face_ids is not None:
                            img_show = blur_faces_in_frame(img_show, keypoints, scores, face_ids, 
                                                           blur_type=DEFAULT_BLUR_TYPE, blur_shape=DEFAULT_BLUR_SHAPE, blur_intensity=DEFAULT_BLUR_INTENSITY, blur_size=DEFAULT_BLUR_SIZE, conf_threshold=DEFAULT_CONFIDENCE_THRESHOLD)
                        img_show = draw_bounding_box(img_show, valid_X, valid_Y, colors=colors, fontSize=2, thickness=thickness)
                        img_show = draw_keypts(img_show, valid_X, valid_Y, valid_scores, cmap_str='RdYlGn')
                        img_show = draw_skel(img_show, valid_X, valid_Y, skeleton_model)
                
                if display_detection:
                    cv2.imshow(f"Pose Estimation {Path(video_path).name}", img_show)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                if save_video:
                    out.write(img_show)

                if save_images:
                    if not Path(img_output_dir).is_dir(): os.makedirs(img_output_dir)
                    cv2.imwrite(Path(img_output_dir) / f'{video_name_wo_ext}_{frame_idx:06d}.jpg', img_show)

                frame_idx += 1
                pbar.update(1)

            if frame_idx >= f_range[1]:
                break

    cap.release()
    if save_video:
        out.release()
        logging.info(f"--> Output video saved to {output_video_path.resolve()}.")
    if save_images:
        logging.info(f"--> Output images saved to {img_output_dir.resolve()}.")
    if display_detection:
        cv2.destroyAllWindows()


def process_video_worker(video_path, ModelClass, det_frequency, mode, backend, device,
                         skeleton_model, frame_range, average_likelihood_threshold_pose,
                         output_format, save_video, save_images, display_detection, tracking_mode,
                         sports2d_tracking_params, deepsort_params, init_lock, cancel_event, blur_faces=False):
    '''
    Worker function for parallel pose estimation. Creates its own PoseTracker
    and optional DeepSort tracker, then processes one video independently.
    '''

    if init_lock is not None:
        with init_lock:
            pose_tracker = setup_pose_tracker(ModelClass, det_frequency, mode, False, backend, device)
    else:
        pose_tracker = setup_pose_tracker(ModelClass, det_frequency, mode, False, backend, device)
    deepsort_tracker = None
    if tracking_mode == 'deepsort':
        from deep_sort_realtime.deepsort_tracker import DeepSort
        deepsort_tracker = DeepSort(**deepsort_params)
    process_video(video_path, pose_tracker, skeleton_model, frame_range, average_likelihood_threshold_pose, 
                  output_format, save_video, save_images, display_detection,
                  tracking_mode, sports2d_tracking_params, deepsort_tracker, cancel_event=cancel_event, blur_faces=blur_faces)


def process_images(image_folder_path, pose_tracker, skeleton_model, average_likelihood_threshold_pose, output_format, fps, save_video, save_images, display_detection, frame_range, tracking_mode, sports2d_tracking_params, deepsort_tracker, cancel_event=None, blur_faces=False):
    '''
    Estimate pose estimation from a folder of images
    
    INPUTS:
    - image_folder_path: str. Path to the input image folder
    - pose_tracker: PoseTracker. Initialized pose tracker object from RTMLib
    - skeleton_model: Anytree node. The skeleton model to use for pose estimation (HALPE_26, COCO_133, COCO_17)
    - average_likelihood_threshold_pose: float. Drop detections whose average keypoint likelihood is below this value
    - output_format: str. Output format for the pose estimation results ('openpose', 'mmpose', 'deeplabcut')
    - fps: int. Frame rate of the output video
    - save_video: bool. Whether to save the output video
    - save_images: bool. Whether to save the output images
    - display_detection: bool. Whether to show real-time visualization
    - frame_range: list. Range of frames to process
    - tracking_mode: str. The tracking mode to use for person tracking (deepsort, sports2d)
    - sports2d_tracking_params: tuple. Parameters for Sports2D tracking
    - deepsort_tracker: DeepSort tracker object or None
    - cancel_event: threading. Event object to signal cancellation of processing
    - blur_faces: bool. Whether to blur faces in the saved videos/images (ignored if save_video is 'none')

    OUTPUTS:
    - JSON files with the detected keypoints and confidence scores in the OpenPose format
    - if save_video: Video file with the detected keypoints and confidence scores drawn on the frames
    - if save_images: Image files with the detected keypoints and confidence scores drawn on the frames
    '''    

    pose_dir = Path(image_folder_path).parents[1] / 'pose'
    os.makedirs(pose_dir, exist_ok=True)
    json_output_dir = Path(pose_dir) / f'{Path(image_folder_path).stem}_json'
    output_video_path = Path(pose_dir) / f'{Path(image_folder_path).stem}_pose.mp4'
    img_output_dir = Path(pose_dir) / f'{Path(image_folder_path).stem}_img'
    image_files = sorted([f for f in Path(image_folder_path).glob('*') if is_image_file(f)], key=natural_sort_key)
    if len(image_files) == 0:
        raise NameError(f'No image files found in {image_folder_path}.')

    if save_video or display_detection:
        first_frame = cv2.imread(str(image_files[0]))
        H, W = first_frame.shape[:2]

    if save_video: # Set up video writer
        logging.info(f'Output video framerate: {fps} fps (set frame_rate in Config.toml to change it).')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for the output video
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (W, H)) # Create the output video file

    if display_detection:
        screen_width, screen_height = get_screen_size()
        display_width, display_height = calculate_display_size(W, H, screen_width, screen_height, margin=50)
        cv2.namedWindow(f"Pose Estimation {Path(image_folder_path).name}", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(f"Pose Estimation {Path(image_folder_path).name}", display_width, display_height)
    
    # Retrieve keypoint names from model
    keypoints_ids = [node.id for _, _, node in RenderTree(skeleton_model) if node.id!=None]
    kpt_id_max = max(keypoints_ids)+1

    face_ids = get_face_keypoint_ids(skeleton_model) if blur_faces and (save_video or save_images) else None
    if face_ids is not None:
        from Pose2Sim.Utilities.face_blurring import blur_faces_in_frame
    
    use_prediction, match_by, max_distance_px, max_unseen_frames = sports2d_tracking_params
    frames_since_last_seen = None
    f_range = [[0,len(image_files)] if frame_range in ('all', 'auto', []) else frame_range][0]
    for frame_idx, image_file in enumerate(tqdm(image_files, desc=f'Processing {Path(img_output_dir).name}')):
        if cancel_event and cancel_event.is_set():
            break
        if frame_idx in range(*f_range):
            frame = cv2.imread(image_file)
            if frame is None:
                raise NameError(f"{image_file} could not be read as an image. Videos must be put in the video directory, not in subdirectories.")
            
            try:
                # Detect poses
                keypoints, scores = pose_tracker(frame)

                # Non maximum suppression (same as in process_video)
                frame_shape = frame.shape
                mask_scores = np.mean(scores, axis=1) > 0.2
                likely_keypoints = np.where(mask_scores[:, np.newaxis, np.newaxis], keypoints, np.nan)
                likely_scores = np.where(mask_scores[:, np.newaxis], scores, np.nan)
                likely_bboxes = bbox_xyxy_compute(frame_shape, likely_keypoints, padding=0)
                score_likely_bboxes = np.nanmean(np.where(np.isnan(likely_scores), 0, likely_scores), axis=1)
                valid_indices = np.where(score_likely_bboxes > average_likelihood_threshold_pose)[0]
                if len(valid_indices) > 0:
                    keep_valid = nms(likely_bboxes[valid_indices], score_likely_bboxes[valid_indices], nms_thr=0.45)
                    keep = valid_indices[keep_valid]
                else:
                    keep = []
                keypoints, scores = likely_keypoints[keep], likely_scores[keep]

                # Track poses across frames
                if tracking_mode == 'deepsort':
                    keypoints, scores = sort_people_deepsort(keypoints, scores, deepsort_tracker, frame, frame_idx - f_range[0])
                if tracking_mode == 'sports2d': 
                    if 'prev_keypoints' not in locals(): # Initialization
                        prev_keypoints = keypoints
                        if use_prediction:
                            pred_displacement = np.zeros((len(keypoints), 2))
                        else:
                            pred_displacement = None
                    ret = sort_people_sports2d(prev_keypoints, keypoints, scores=scores, 
                                            match_by=match_by, pred_displacement=pred_displacement, 
                                            max_dist=max_distance_px, 
                                            max_unseen_frames=max_unseen_frames, frames_since_last_seen=frames_since_last_seen)
                    if use_prediction:
                        prev_keypoints, keypoints, scores, frames_since_last_seen, pred_displacement = ret
                    else:
                        prev_keypoints, keypoints, scores, frames_since_last_seen = ret
                else:
                    pass
            except Exception as e:
                logging.debug(f'Frame {frame_idx}: detection/tracking failed, filling with NaN. {e}')
                keypoints = np.full((1,kpt_id_max,2), fill_value=np.nan)
                scores = np.full((1,kpt_id_max), fill_value=np.nan)

            # Extract frame number from the filename
            if 'openpose' in output_format:
                json_file_path = Path(json_output_dir) / f"{Path(image_file.stem)}_{frame_idx:06d}.json"
                save_to_openpose(json_file_path, keypoints, scores)

            # Draw skeleton on the image
            if display_detection or save_video or save_images:
                try:
                    # MMPose skeleton
                    img_show = frame.copy()
                    if face_ids is not None:
                        img_show = blur_faces_in_frame(img_show, keypoints, scores, face_ids, 
                                                           blur_type=DEFAULT_BLUR_TYPE, blur_shape=DEFAULT_BLUR_SHAPE, blur_intensity=DEFAULT_BLUR_INTENSITY, blur_size=DEFAULT_BLUR_SIZE, conf_threshold=DEFAULT_CONFIDENCE_THRESHOLD)
                    img_show = draw_skeleton(img_show, keypoints, scores, kpt_thr=0.1) # maybe change this value if 0.1 is too low
                except:
                    # Sports2D skeleton
                    valid_X, valid_Y, valid_scores = [], [], []
                    for person_keypoints, person_scores in zip(keypoints, scores):
                        person_X, person_Y = person_keypoints[:, 0], person_keypoints[:, 1]
                        valid_X.append(person_X)
                        valid_Y.append(person_Y)
                        valid_scores.append(person_scores)
                    img_show = frame.copy()
                    if face_ids is not None:
                        img_show = blur_faces_in_frame(img_show, keypoints, scores, face_ids)
                    img_show = draw_bounding_box(img_show, valid_X, valid_Y, colors=colors, fontSize=2, thickness=thickness)
                    img_show = draw_keypts(img_show, valid_X, valid_Y, valid_scores, cmap_str='RdYlGn')
                    img_show = draw_skel(img_show, valid_X, valid_Y, skeleton_model)

            if display_detection:
                cv2.imshow(f"Pose Estimation {Path(image_folder_path).name}", img_show)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if save_video:
                out.write(img_show)

            if save_images:
                if not Path(img_output_dir).is_dir(): os.makedirs(img_output_dir)
                cv2.imwrite(Path(img_output_dir) / f'{Path(image_file.stem)}_{frame_idx:06d}.png', img_show)

    if save_video:
        out.release()
        logging.info(f"--> Output video saved to {output_video_path}.")
    if save_images:
        logging.info(f"--> Output images saved to {img_output_dir}.")
    if display_detection:
        cv2.destroyAllWindows()


def process_images_worker(image_folder_path, ModelClass, det_frequency, mode, backend, device,
                          skeleton_model, average_likelihood_threshold_pose, output_format, fps,
                          save_video, save_images, display_detection, frame_range, tracking_mode,
                          sports2d_tracking_params, deepsort_params, init_lock, cancel_event, blur_faces=False):
    '''
    Worker function for parallel pose estimation on image folders. Creates its own PoseTracker
    and optional DeepSort tracker, then processes one image folder independently.
    '''

    if init_lock is not None:
        with init_lock:
            pose_tracker = setup_pose_tracker(ModelClass, det_frequency, mode, False, backend, device)
    else:
        pose_tracker = setup_pose_tracker(ModelClass, det_frequency, mode, False, backend, device)
    deepsort_tracker = None
    if tracking_mode == 'deepsort':
        from deep_sort_realtime.deepsort_tracker import DeepSort
        deepsort_tracker = DeepSort(**deepsort_params)
    process_images(image_folder_path, pose_tracker, skeleton_model, average_likelihood_threshold_pose,
                   output_format, fps, save_video, save_images, display_detection, frame_range,
                   tracking_mode, sports2d_tracking_params, deepsort_tracker,
                   cancel_event=cancel_event, blur_faces=blur_faces)
    

def filter_valid_sections(col, config_dict, filter_type, frame_rate):
    '''
    Apply filter1d separately to each continuous section of valid values, 
    since not all filters can deal with NaNs.

    INPUTS:
    - col: pandas Series. Column of a DataFrame containing the values to filter
    - config_dict: dictionary from Config.toml
    - filter_type: str. Type of filter to apply, from Config.toml
    - frame_rate: float. Frame rate of the camera

    OUTPUTS:
    - col_filtered: pandas Series. Filtered column
    '''

    from Pose2Sim.filtering import filter1d

    col_filtered = col.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, col.notna(), False].astype(int)))
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start > 4: # shorter sections are left unfiltered
            section = col.iloc[start:end].reset_index(drop=True)
            col_filtered.iloc[start:end] = np.asarray(filter1d(section, config_dict, filter_type, frame_rate))

    return col_filtered


def plot_pose_2d(raw, processed, frame_rate, keypoint_names, title, display=False, save_dir=None):
    '''
    Plot 2D coordinates before and after post-processing, one tab per keypoint

    INPUTS:
    - raw, processed: arrays of shape (frames, keypoints, 2), in pixels
    - frame_rate: float. Frame rate of the camera
    - keypoint_names: dictionary {keypoint id: keypoint name}
    - title: str. Window title and prefix of the saved files
    - display: bool. Whether to show the figures (blocks until the window is closed)
    - save_dir: Path or None. Folder where to save the figures

    OUTPUTS:
    - tabbed window and/or png files
    '''

    from matplotlib.figure import Figure
    if display:
        from Pose2Sim.common import plotWindow
        pw = plotWindow()
        pw.MainWindow.setWindowTitle(title)
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    time = np.arange(len(raw)) / frame_rate
    for kpt_id, name in sorted(keypoint_names.items()):
        if kpt_id >= raw.shape[1]:
            continue
        f = Figure(figsize=(12.8, 7.2), dpi=100) # not managed by pyplot: no need to close it
        axes = f.subplots(2, 1, sharex=True)
        for c, ax in enumerate(axes):
            ax.plot(time, raw[:, kpt_id, c], label='unfiltered')
            ax.plot(time, processed[:, kpt_id, c], label='filtered')
            ax.set_ylabel(f'{name} {"XY"[c]} (px)')
        axes[0].legend()
        axes[1].set_xlabel('Time (seconds)')

        if save_dir:
            f.savefig(save_dir / f'{title}_{name.replace(" ", "_").replace("/", "_")}.png', bbox_inches='tight')
        if display:
            pw.addPlot(name, f)

    if display:
        pw.show()


def postprocess_pose_2d(config_dict, pose_dir, frame_rate, skeleton_model):
    '''
    Interpolate, trim, reject outliers, and filter the 2D keypoints of each person in each camera.
    Same process as in Sports2D.

    The original json files are kept in <project_dir>/pose-unfiltered, and the processed ones 
    are written in pose. Processing always starts from the originals, so it is never applied twice.

    INPUTS:
    - config_dict: dictionary from Config.toml
    - pose_dir: Path to the pose folder, containing one *_json folder per camera
    - frame_rate: float. Frame rate of the cameras
    - skeleton_model: Anytree node. Used for keypoint names in figures

    OUTPUTS:
    - processed JSON files in pose, original ones in pose-unfiltered
    - optionally, figures displayed and/or saved in pose_plots
    '''

    from Pose2Sim.common import interpolate_zeros_nans
    from Pose2Sim.filtering import hampel_filter
    from Pose2Sim.triangulation import indices_of_first_last_non_nan_chunks

    interpolation_kind = config_dict.get('pose').get('interpolation')
    interp_gap = config_dict.get('pose').get('interp_if_gap_smaller_than', 10)
    fill_large_gaps_with = config_dict.get('pose').get('fill_large_gaps_with', 'nan').lower()
    sections_to_keep = config_dict.get('pose').get('sections_to_keep', 'all')
    min_chunk_size = config_dict.get('pose').get('min_chunk_size', 10)
    reject_outliers = config_dict.get('pose').get('reject_outliers', True)
    do_filter = config_dict.get('pose') .get('filter', True)
    filter_type = config_dict.get('pose').get('filter_type', 'butterworth').lower()
    display_figures = config_dict.get('pose').get('display_figures', False)
    save_plots = config_dict.get('pose').get('save_filt_plots', False)
    keypoint_names = {node.id: node.name for _, _, node in RenderTree(skeleton_model) if node.id is not None}
    if fill_large_gaps_with not in ('nan', 'last_value', 'zeros'):
        raise ValueError(f"Invalid fill_large_gaps_with: {fill_large_gaps_with}. Must be 'nan', 'last_value', or 'zeros'.")

    pose_dir = Path(pose_dir)
    raw_dir = pose_dir.parent / 'pose-unfiltered'
    json_dirs = sorted([d for d in pose_dir.glob('*_json') if d.is_dir()], key=natural_sort_key)
    logging.info('\nPost-processing 2D pose:')

    recap_pose_2d(config_dict, pose_dir)

    for json_dir in json_dirs:
        raw_json_dir = raw_dir / json_dir.name

        # Back up the originals once (copy to a temporary folder first, in case of interruption)
        if not raw_json_dir.exists():
            tmp_dir = raw_dir / f'{json_dir.name}.tmp'
            shutil.rmtree(tmp_dir, ignore_errors=True)
            shutil.copytree(json_dir, tmp_dir)
            tmp_dir.rename(raw_json_dir)

        # Read all frames into an array of shape (frames, persons, keypoints, [x, y, score])
        json_files = sorted(raw_json_dir.glob('*.json'), key=natural_sort_key)
        frames = [json.loads(f.read_text()) for f in json_files]
        nb_persons = max((len(js['people']) for js in frames), default=0)
        nb_kpts = max((len(person['pose_keypoints_2d'])//3 for js in frames for person in js['people']), default=0)
        if nb_persons == 0 or nb_kpts == 0:
            logging.info(f'- {json_dir.name}: no person detected, nothing to do.')
            continue
        data = np.full((len(frames), nb_persons, nb_kpts, 3), np.nan)
        for f, js in enumerate(frames):
            for i, person in enumerate(js['people']):
                kpts = np.array(person['pose_keypoints_2d'], dtype=float).reshape(-1, 3)
                data[f, i, :len(kpts)] = kpts
        missing = np.isnan(data[..., :2]).any(axis=-1) | (data[..., :2] == 0).all(axis=-1)
        data[missing] = np.nan

        for i in range(nb_persons):
            raw = data[:, i, :, :2].copy()
            x, y, score = (pd.DataFrame(data[:, i, :, c].copy()) for c in range(3))

            # Interpolate small gaps (scores too, or triangulation would ignore the new points)
            if interpolation_kind != 'none':
                try:
                    x, y, score = (df.apply(interpolate_zeros_nans, axis=0, args=[interp_gap, interpolation_kind]) for df in (x, y, score))
                except:
                    logging.warning(f'Interpolation was not possible for person {i}. This means that not enough points are available, which is often due to a bad calibration.')

            # Remove sections that are too short, and fill remaining gaps
            for k in range(nb_kpts):
                start, end = indices_of_first_last_non_nan_chunks(x[k], min_chunk_size=min(min_chunk_size, len(frames)), 
                                                                  chunk_choice_method=sections_to_keep)
                for df in (x, y, score):
                    df.iloc[:start, k] = np.nan
                    df.iloc[end:, k] = np.nan # end is excluded from the chunk
                    if fill_large_gaps_with == 'last_value':
                        df.iloc[start:end, k] = df.iloc[start:end, k].ffill().bfill()

            if x.isna().all().all():
                logging.info(f'  Person {i}: less than {min_chunk_size} valid frames in a row. Deleting person.')

            # Reject outliers
            if reject_outliers:
                window = max(3, round(7*frame_rate/30))
                x, y = (df.apply(hampel_filter, axis=0, args=[window, 2]) for df in (x, y))

            # Filter coordinates (not scores)
            if do_filter:
                x, y = (df.apply(filter_valid_sections, axis=0, args=[{'filtering': config_dict.get('pose', {})}, filter_type, frame_rate]) for df in (x, y))

            data[:, i] = np.stack([x.to_numpy(), y.to_numpy(), score.to_numpy()], axis=-1)

            if (display_figures or save_plots) and not np.isnan(raw).all():
                plot_pose_2d(raw, data[:, i, :, :2], frame_rate, keypoint_names, 
                             f'{json_dir.name.removesuffix("_json")}_person{i:02d}', display=display_figures,
                             save_dir = pose_dir / 'pose_plots' if save_plots else None)

        if fill_large_gaps_with == 'zeros':
            data = np.nan_to_num(data, nan=0.0)

        # Write the processed files
        for f, (json_file, js) in enumerate(zip(json_files, frames)):
            while len(js['people']) < nb_persons: # a person may have been filled in a frame where they were not listed
                js['people'].append({'person_id': [-1], 'pose_keypoints_2d': []})
            for i, person in enumerate(js['people']):
                person['pose_keypoints_2d'] = data[f, i].ravel().tolist()
            (json_dir / json_file.name).write_text(json.dumps(js))
        logging.info(f'- {json_dir.name}: {nb_persons} person(s) processed.')


def recap_pose_2d(config_dict, pose_dir):
    '''
    Print a log message giving the 2D pose post-processing parameters.
    Mirror of recap_filter3d in Pose2Sim.filtering.

    INPUTS:
    - config_dict: dictionary from Config.toml
    - pose_dir: Path to the pose folder
    '''

    pose_cfg = config_dict.get('pose', {})
    interpolation_kind = pose_cfg.get('interpolation')
    interp_gap = pose_cfg.get('interp_if_gap_smaller_than', 10)
    fill_large_gaps_with = pose_cfg.get('fill_large_gaps_with', 'nan').lower()
    sections_to_keep = pose_cfg.get('sections_to_keep', 'all')
    min_chunk_size = pose_cfg.get('min_chunk_size', 10)
    reject_outliers = pose_cfg.get('reject_outliers', True)
    do_filter = pose_cfg.get('filter', True)
    filter_type = pose_cfg.get('filter_type', 'butterworth').lower()

    # Filter-specific parameters (pose config is wrapped as {'filtering': pose_cfg} for filter1d)
    butterworth_order = int(pose_cfg.get('butterworth', {}).get('order', 4))
    butterworth_cutoff = int(pose_cfg.get('butterworth', {}).get('cut_off_frequency', 6))
    kalman_trustratio = int(pose_cfg.get('kalman', {}).get('trust_ratio', 500))
    kalman_smooth = int(pose_cfg.get('kalman', {}).get('smooth', True))
    kalman_smooth_str = 'smoother' if kalman_smooth else 'filter'
    accminimizing_cutoff = float(pose_cfg.get('acc_minimizing', {}).get('cut_off_frequency', 6.0))
    gcv_cutoff = pose_cfg.get('gcv_spline', {}).get('cut_off_frequency', 'auto')
    gcv_smoothing = float(pose_cfg.get('gcv_spline', {}).get('smoothing_factor', 1.0))
    one_euro_min = pose_cfg.get('one_euro', {}).get('cut_off_frequency', 2.5)
    one_euro_beta = pose_cfg.get('one_euro', {}).get('beta', 0.9)
    one_euro_d = pose_cfg.get('one_euro', {}).get('d_cut_off_frequency', 1.0)
    butter_speed_order = int(pose_cfg.get('butterworth_on_speed', {}).get('order', 4))
    butter_speed_cutoff = int(pose_cfg.get('butterworth_on_speed', {}).get('cut_off_frequency', 10))
    gaussian_sigma = int(pose_cfg.get('gaussian', {}).get('sigma_kernel', 1))
    loess_nb = pose_cfg.get('loess', pose_cfg.get('LOESS', {})).get('nb_values_used', 5)
    median_kernel = pose_cfg.get('median', {}).get('kernel_size', 3)

    # Recap
    logging.info(f'Interpolation: {interpolation_kind} for gaps smaller than {interp_gap} frames. Gaps larger than {interp_gap} frames filled with: {fill_large_gaps_with}.')
    logging.info('Outliers rejected with a Hampel filter.')
    if do_filter:
        filter_mapping_recap = {
            'butterworth': f'Filter type: Butterworth low-pass. Order {butterworth_order}, Cut-off frequency {butterworth_cutoff} Hz.',
            'acc_minimizing': f'Filter type: Acceleration-minimizing. Cut-off frequency: {accminimizing_cutoff} Hz.',
            'one_euro': f'Filter type: OneEuro (zero-phase). Min cutoff frequency: {one_euro_min} Hz, Beta: {one_euro_beta}, Derivative cutoff frequency: {one_euro_d} Hz.',
            'gcv_spline': f'Filter type: Generalized Cross-Validation Spline. {f"Optimal parameters automatically estimated with smoothing factor {gcv_smoothing}" if gcv_cutoff == "auto" else f"Cut-off frequency {gcv_cutoff} Hz"}.',
            'kalman': f'Filter type: Kalman {kalman_smooth_str}. Measurements trusted {kalman_trustratio} times as much as previous data, assuming a constant acceleration process.',
            'butterworth_on_speed': f'Filter type: Butterworth on speed low-pass. Order {butter_speed_order}, Cut-off frequency {butter_speed_cutoff} Hz.',
            'gaussian': f'Filter type: Gaussian. Standard deviation kernel: {gaussian_sigma}',
            'loess': f'Filter type: LOESS. Number of values used: {loess_nb}',
            'median': f'Filter type: Median. Kernel size: {median_kernel}',
        }
        if filter_type in filter_mapping_recap:
            logging.info(filter_mapping_recap[filter_type])
        else:
            logging.warning(f'Unknown filter type: {filter_type}. No filter applied.')
    else:
        logging.info('No filtering applied. Set filter to true in Config.toml to filter coordinates.')

    
def estimate_pose_all(config_dict):
    '''
    Estimate pose from a video file or a folder of images and 
    write the results to JSON files, videos, and/or images.
    Results can optionally be displayed in real time.

    Supported models: HALPE_26 (default, body and feet), COCO_133 (body, feet, hands), COCO_17 (body)
    Supported modes: lightweight, balanced, performance (edit paths at rtmlib/tools/solutions if you 
    need nother detection or pose models)

    Optionally gives consistent person ID across frames (slower but good for 2D analysis)
    Optionally runs detection every n frames and inbetween tracks points (faster but less accurate).

    If a valid cuda installation is detected, uses the GPU with the ONNXRuntime backend. Otherwise, 
    uses the CPU with the OpenVINO backend.

    INPUTS:
    - videos or image folders from the video directory
    - a Config.toml file

    OUTPUTS:
    - JSON files with the detected keypoints and confidence scores in the OpenPose format
    - Optionally, videos and/or image files with the detected keypoints 
    '''

    # Read config
    project_dir = config_dict.get('project', {}).get('project_dir', '.')
    frame_range = config_dict.get('project', {}).get('frame_range', 'auto')
    multi_person = config_dict.get('project', {}).get('multi_person', False)
    max_workers_input = config_dict.get('pose', {}).get('parallel_workers_pose', 'auto')
    video_dir = Path(project_dir) / 'videos'
    pose_dir = Path(project_dir) / 'pose'

    pose_model = config_dict.get('pose', {}).get('pose_model', 'Body_with_feet')
    mode = config_dict.get('pose', {}).get('mode', 'balanced')
    
    output_format = config_dict.get('pose', {}).get('output_format', 'openpose')
    save_video = True if 'to_video' in config_dict.get('pose', {}).get('save_video', 'to_video') else False
    save_images = True if 'to_images' in config_dict.get('pose', {}).get('save_video', 'to_video') else False
    det_frequency = config_dict.get('pose', {}).get('det_frequency', 4)
    device = config_dict.get('pose', {}).get('device', 'auto')
    backend = config_dict.get('pose', {}).get('backend', 'auto')
    display_detection = config_dict.get('pose', {}).get('display_detection', True)
    run_pose_editor = config_dict.get('pose', {}).get('run_pose_editor', True)
    postprocess_pose = config_dict.get('pose', {}).get('postprocess_pose', True)

    blur_faces = config_dict.get('pose', {}).get('blur_faces', True)
    if blur_faces and not (save_video or save_images):
        logging.warning("blur_faces is ignored because save_video is 'none'.")
        blur_faces = False
    overwrite_pose = config_dict.get('pose', {}).get('overwrite_pose', False)
    average_likelihood_threshold_pose = config_dict.get('pose', {}).get('average_likelihood_threshold', 0.5)
    
    tracking_mode = config_dict.get('pose', {}).get('tracking_mode', 'sports2d')
    use_prediction = config_dict.get('pose', {}).get('predict_displacement', False)
    match_by = config_dict.get('pose', {}).get('match_by', 'keypoints')
    max_distance_px = config_dict.get('pose', {}).get('max_distance_px', 250)
    min_iou = config_dict.get('pose', {}).get('min_iou', 0.1)
    if match_by == 'bbox':
        max_distance_px = 1 - min_iou
    max_unseen_frames = config_dict.get('pose', {}).get('max_unseen_frames', 100)
    sports2d_tracking_params = (use_prediction, match_by, max_distance_px, max_unseen_frames)
    
    if tracking_mode == 'deepsort' and multi_person:
        deepsort_params = config_dict.get('pose', {}).get('deepsort_params', '{}')
        try:
            deepsort_params = ast.literal_eval(deepsort_params)
        except: # if within single quotes instead of double quotes when run with sports2d --mode '''{dictionary}'''
            deepsort_params = deepsort_params.strip("'").replace('\n', '').replace(" ", "").replace(",", '", "').replace(":", '":"').replace("{", '{"').replace("}", '"}').replace('":"/',':/').replace('":"\\',':\\')
            deepsort_params = re.sub(r'"\[([^"]+)",\s?"([^"]+)\]"', r'[\1,\2]', deepsort_params) # changes "[640", "640]" to [640,640]
            deepsort_params = json.loads(deepsort_params)
        from deep_sort_realtime.deepsort_tracker import DeepSort
        deepsort_tracker = DeepSort(**deepsort_params)
    else:
        deepsort_tracker = None
        deepsort_params = {}

    # Determine frame rate
    video_files = sorted([f for f in Path(video_dir).glob('*') if is_video_file(f)], key=natural_sort_key)
    frame_rate = config_dict.get('project', {}).get('frame_rate', 'auto')
    if frame_rate == 'auto': 
        try:
            cap = cv2.VideoCapture(video_files[0])
            cap.read()
            if cap.read()[0] == False:
                raise
            frame_rate = round(cap.get(cv2.CAP_PROP_FPS))
        except:
            if len(video_files) == 0:
                logging.info('Input is image folders: frame rate set to 30 fps. Set frame_rate in Config.toml if different.')
            else:
                logging.warning(f'Cannot read video. Frame rate will be set to 30 fps.')
            frame_rate = 30  

    # Select the appropriate model based on the model_type
    logging.info('Estimating pose...\n')
    skeleton_model, ModelClass, mode = setup_model_class_mode(pose_model, mode, config_dict)

    # Estimate pose
    try:
        pose_listdirs_names = next(os.walk(pose_dir))[1]
        os.listdir(Path(pose_dir) / pose_listdirs_names[0])[0]
        if not overwrite_pose:
            logging.info('Skipping pose estimation as it has already been done. Set overwrite_pose to true in Config.toml if you want to run it again.')
        else:
            logging.info('Overwriting previous pose estimation. Set overwrite_pose to false in Config.toml if you want to keep the previous results.')
            raise
            
    except:
        shutil.rmtree(Path(project_dir) / 'pose-unfiltered', ignore_errors=True)
        
        # Set up detection frequency
        low_likelihood_message = f'Detections are dropped if their average keypoint likelihood is below {average_likelihood_threshold_pose}.'
        logging.info(f'Persons detection is run every {det_frequency} frames (pose estimation is run for every frame). Tracking is done with {tracking_mode}: match_by {match_by}, predict_displacement {use_prediction}. {low_likelihood_message}')

        if ModelClass is None:
            logging.error(f'RTMLib has no built-in solution for {pose_model}. Set mode to a \"\"\"{{dictionary}}\"\"\" pointing to a pose model (see Config.toml).')
            raise ValueError(f'RTMLib has no built-in solution for {pose_model}: set mode to a \"\"\"{{dictionary}}\"\"\" pointing to a pose model (see Config.toml).')

        # Video files or image folders?
        if len(video_files) > 0:
            inputs = video_files
        else:
            inputs = sorted([Path(video_dir) / f for f in os.listdir(video_dir) if (Path(video_dir) / f).is_dir()])
            inputs = [folder for folder in inputs
                      if any(is_image_file(Path(folder) / f) for f in os.listdir(folder))]
            if len(inputs) == 0:
                raise NameError(f'No video files and no image folders found in {video_dir}.')
        n_inputs = len(inputs)

        # Select device and backend
        backend, device = setup_backend_device(backend=backend, device=device)
        
        # Set up parallelization
        if not isinstance(max_workers_input, int) and max_workers_input != 'auto' and max_workers_input != False:
            raise ValueError(f"Invalid parallel_workers_pose value: {max_workers_input}. Must be an integer greater or equal to 1, 'auto', or false.")
        if max_workers_input == 1 or max_workers_input == False:
            parallel_pose = 1
            logging.info(f'Pose estimation will not be processed in parallel as parallel_workers_pose is set to {max_workers_input}.')
        else:
            if display_detection:
                logging.warning(f'Cannot run pose estimation in parallel with display_detection=true. Set it to false for faster pose estimation.')
                parallel_pose = 1
            else:
                max_workers_calc = get_max_workers(device)
                requested = max_workers_calc if max_workers_input == 'auto' else int(max_workers_input)
                parallel_pose = min(requested, n_inputs)
                if requested > max_workers_calc:
                    logging.warning(f'Going with the requested {requested} workers, but the recommended limit with this hardware is {max_workers_calc}.')
                else:
                    logging.info(f'Using {parallel_pose} parallel workers.')
                    
        # Tracking
        if tracking_mode not in ['deepsort', 'sports2d']:
            logging.warning(f"Tracking mode {tracking_mode} not recognized. Using sports2d method.")
            tracking_mode = 'sports2d'
        logging.info(f'Tracking is performed with {tracking_mode}{"" if not tracking_mode=="deepsort" else f" with parameters: {deepsort_params}"}.\n')

        if len(video_files) > 0:
            # Process video files
            logging.info(f'Found {len(video_files)} video files in {video_dir}.')

            # In parallel
            if parallel_pose != 1 and n_inputs > 1:
                worker = lambda v, lock, ev: process_video_worker(
                    v, ModelClass, det_frequency, mode, backend, device,
                    skeleton_model, frame_range, average_likelihood_threshold_pose,
                    output_format, save_video, save_images, display_detection, tracking_mode,
                    sports2d_tracking_params, deepsort_params, lock, ev, blur_faces)
                run_parallel(worker, video_files, parallel_pose)

            # Sequentially
            else:
                pose_tracker = setup_pose_tracker(ModelClass, det_frequency, mode, False, backend, device)
                for video_path in video_files:
                    pose_tracker.reset()
                    if tracking_mode == 'deepsort':
                        deepsort_tracker.tracker.delete_all_tracks()
                    process_video(video_path, pose_tracker, skeleton_model, frame_range, average_likelihood_threshold_pose, output_format, save_video, save_images, display_detection, tracking_mode, sports2d_tracking_params, deepsort_tracker, blur_faces=blur_faces)

        else:
            image_folders = inputs
            logging.info(f'No video files found. Found {len(image_folders)} image folders in {video_dir}.')

            # In parallel
            if parallel_pose != 1 and n_inputs > 1:
                worker = lambda f, lock, ev: process_images_worker(
                    f, ModelClass, det_frequency, mode, backend, device,
                    skeleton_model, average_likelihood_threshold_pose, output_format, frame_rate,
                    save_video, save_images, display_detection, frame_range, tracking_mode,
                    sports2d_tracking_params, deepsort_params, lock, ev, blur_faces)
                run_parallel(worker, image_folders, parallel_pose)

            # Sequentially
            else:
                try:
                    pose_tracker = setup_pose_tracker(ModelClass, det_frequency, mode, False, backend, device)
                except Exception as e:
                    logging.error(f'Error: Pose estimation failed. Check in Config.toml that pose_model and mode are valid. {e}')
                    raise ValueError(f'Error: Pose estimation failed. Check in Config.toml that pose_model and mode are valid. {e}')
                for image_folder_path in image_folders:
                    pose_tracker.reset()
                    if tracking_mode == 'deepsort':
                        deepsort_tracker.tracker.delete_all_tracks()
                    process_images(image_folder_path, pose_tracker, skeleton_model, average_likelihood_threshold_pose, output_format, frame_rate, save_video, save_images, display_detection, frame_range, tracking_mode, sports2d_tracking_params, deepsort_tracker, blur_faces=blur_faces)

    # Automatic pose post-processing
    if postprocess_pose:
        postprocess_pose_2d(config_dict, pose_dir, frame_rate, skeleton_model)

    # Manual pose editing
    if run_pose_editor:
        logging.info('\nLaunching the pose editor. Set run_pose_editor to false if you don\'t want it.')
        from Pose2Sim.Utilities import pose_editor
        pose_editor.pose_editor_func(pose2sim_folder=project_dir, message=True, stage='pose')
