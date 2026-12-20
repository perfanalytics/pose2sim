#!/usr/bin/env python
# -*- coding: utf-8 -*-


'''
###########################################################################
## CAMERAS CALIBRATION                                                   ##
###########################################################################

Use this module to calibrate your cameras and save results to a .toml file.

Several ways to do it:
- Convert existing calibration files from Qualisys, Optitrack, Vicon, NOKOV, EasyMocap, bioCV, or OpenCap
- Calibrate from scratch
  - Intrinsics: Use a checkerboard or a charucoboard
      Optional for scene calibration. Otherwise estimated assuming 
      no distortions, square pixels, centered principal point, zero skew (generally reasonable).
  - Extrinsics: 
    - Use a static or moving checkerboard / charucoboard, or 
    - Use a single image of the scene per camera, or
    - Use keypoint coordinates for a fully automatic calibration

Recommended:
- Research-grade requirements: Use a checkerboard or charucoboard for intrinsics, and a moving charucoboard for extrinsics
- Historical videos: Retrieve known scene coordinates, and run calibration from a single image. No need to know their intrinsics
- Non-commercial purpose and known intrinsics: Fully automatic calibration with keypoints coordinates
    
INPUTS: 
- a calibration file in the 'calibration' folder (.qca.txt extension)
- OR folders 'calibration/intrinsics' (populated with video or about 30 images) and 'calibration/extrinsics' (populated with video or one image)
- a Config.toml file in the 'User' folder

OUTPUTS: 
- a calibration file in the 'calibration' folder (.toml extension)
'''


## INIT
from Pose2Sim.common import read_calib, world_to_camera_persp, rotate_cam, quat2mat, euclidean_distance, zup2yup, \
                            natural_sort_key, set_always_on_top, show_qt_message_box, is_video_file, is_image_file

import os
import sys
import logging
import pickle
import numpy as np
np.set_printoptions(legacy='1.21') # otherwise prints np.float64(3.0) rather than 3.0
os.environ["OPENCV_LOG_LEVEL"]="FATAL"
import matplotlib as mpl
headless = not (os.environ.get('DISPLAY') or sys.platform in ('win32', 'darwin'))
try:
    mpl.use('Agg' if headless else 'qtagg')
    import matplotlib.pyplot as plt
    fig = plt.figure(); plt.close(fig)
except Exception as e:
    logging.warning(f"GUI not available ({e}), falling back to 'Agg' backend.")
    mpl.use('Agg')
    import matplotlib.pyplot as plt
import pandas as pd
import cv2
import rtoml
import json
import re
from lxml import etree
from importlib.metadata import version
from pathlib import Path
import warnings
from contextlib import contextmanager,redirect_stderr,redirect_stdout
from os import devnull

outline_offsets = [(-2,-2),(-2,2),(2,-2),(2,2),(-2,0),(2,0),(0,-2),(0,2)]

## AUTHORSHIP INFORMATION
__author__ = "David Pagnon"
__copyright__ = "Copyright 2021, Pose2Sim"
__credits__ = ["David Pagnon"]
__license__ = "BSD 3-Clause License"
__version__ = version('pose2sim')
__maintainer__ = "David Pagnon"
__email__ = "contact@david-pagnon.com"
__status__ = "Development"


## FUNCTIONS
def calib_qca_fun(file_to_convert_path, binning_factor=1):
    '''
    Convert a Qualisys .qca.txt calibration file
    Converts from camera view to object view, Pi rotates cameras, 
    and converts rotation with Rodrigues formula

    INPUTS:
    - file_to_convert_path: path of the .qca.text file to convert
    - binning_factor: when filming in 540p, one out of 2 pixels is binned so that the full frame is used

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''
    
    logging.info(f'Converting {file_to_convert_path} to .toml calibration file...')
    ret, C, S, D, K, R, T = read_qca(file_to_convert_path, binning_factor)
    
    RT = [world_to_camera_persp(r,t) for r, t in zip(R, T)]
    R = [rt[0] for rt in RT]
    T = [rt[1] for rt in RT]

    RT = [rotate_cam(r, t, ang_x=np.pi, ang_y=0, ang_z=0) for r, t in zip(R, T)]
    R = [rt[0] for rt in RT]
    T = [rt[1] for rt in RT]

    R = [np.array(cv2.Rodrigues(r)[0]).flatten() for r in R]
    T = np.array(T)

    return ret, C, S, D, K, R, T

    
def read_qca(qca_path, binning_factor):
    '''
    Reads a Qualisys .qca.txt calibration file
    Returns 6 lists of size N (N=number of cameras)
    
    INPUTS: 
    - qca_path: path to .qca.txt calibration file: string
    - binning_factor: usually 1: integer

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of 3x3 arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''

    root = etree.parse(qca_path).getroot()
    ret, C, S, D, K, R, T = [], [], [], [], [], [], []
    vid_id = []
    
    # Camera name
    for i, tag in enumerate(root.findall('cameras/camera')):
        ret += [float(tag.attrib.get('avg-residual'))]
        C += [tag.attrib.get('serial')]
        if any(model in tag.attrib.get('model', '').lower() for model in ["video", "hybrid", "none"]):
            vid_id += [i]
    
    # Image size
    for i, tag in enumerate(root.findall('cameras/camera/fov_video')):
        w = (float(tag.attrib.get('right')) - float(tag.attrib.get('left')) +1) /binning_factor
        h = (float(tag.attrib.get('bottom')) - float(tag.attrib.get('top')) +1) /binning_factor
        S += [[w, h]]
    
    # Intrinsic parameters: distorsion and intrinsic matrix
    for i, tag in enumerate(root.findall('cameras/camera/intrinsic')):
        k1 = float(tag.get('radialDistortion1'))/64/binning_factor
        k2 = float(tag.get('radialDistortion2'))/64/binning_factor
        p1 = float(tag.get('tangentalDistortion1'))/64/binning_factor
        p2 = float(tag.get('tangentalDistortion2'))/64/binning_factor
        D+= [np.array([k1, k2, p1, p2])]
        
        fu = float(tag.get('focalLengthU'))/64/binning_factor
        fv = float(tag.get('focalLengthV'))/64/binning_factor
        cu = float(tag.get('centerPointU'))/64/binning_factor \
            - float(root.findall('cameras/camera/fov_video')[i].attrib.get('left'))
        cv = float(tag.get('centerPointV'))/64/binning_factor \
            - float(root.findall('cameras/camera/fov_video')[i].attrib.get('top'))
        K += [np.array([fu, 0., cu, 0., fv, cv, 0., 0., 1.]).reshape(3,3)]

    # Extrinsic parameters: rotation matrix and translation vector
    for tag in root.findall('cameras/camera/transform'):
        tx = float(tag.get('x'))/1000
        ty = float(tag.get('y'))/1000
        tz = float(tag.get('z'))/1000
        r11 = float(tag.get('r11'))
        r12 = float(tag.get('r12'))
        r13 = float(tag.get('r13'))
        r21 = float(tag.get('r21'))
        r22 = float(tag.get('r22'))
        r23 = float(tag.get('r23'))
        r31 = float(tag.get('r31'))
        r32 = float(tag.get('r32'))
        r33 = float(tag.get('r33'))

        # Rotation (by-column to by-line)
        R += [np.array([r11, r12, r13, r21, r22, r23, r31, r32, r33]).reshape(3,3).T]
        T += [np.array([tx, ty, tz])]
   
    # Cameras names by natural order
    C_vid = [C[v] for v in vid_id]
    C_vid_id = [C_vid.index(c) for c in sorted(C_vid, key=natural_sort_key)]
    C_id = [vid_id[c] for c in C_vid_id]
    C = [C[c] for c in C_id]
    ret = [ret[c] for c in C_id]
    S = [S[c] for c in C_id]
    D = [D[c] for c in C_id]
    K = [K[c] for c in C_id]
    R = [R[c] for c in C_id]
    T = [T[c] for c in C_id]
   
    return ret, C, S, D, K, R, T


def calib_optitrack_fun(config_dict, binning_factor=1):
    '''
    Convert an Optitrack calibration file 

    INPUTS:
    - a Config.toml file

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''
    
    logging.warning('See Readme.md to retrieve Optitrack calibration values.')
    raise NameError("See Readme.md to retrieve Optitrack calibration values.")


def calib_vicon_fun(file_to_convert_path, binning_factor=1):
    '''
    Convert a Vicon .xcp calibration file 
    Converts from camera view to object view, 
    and converts rotation with Rodrigues formula

    INPUTS:
    - file_to_convert_path: path of the .xcp file to convert
    - binning_factor: always 1 with Vicon calibration

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''
   
    logging.info(f'Converting {file_to_convert_path} to .toml calibration file...')
    ret, C, S, D, K, R, T = read_vicon(file_to_convert_path)
    
    RT = [world_to_camera_persp(r,t) for r, t in zip(R, T)]
    R = [rt[0] for rt in RT]
    T = [rt[1] for rt in RT]

    R = [np.array(cv2.Rodrigues(r)[0]).flatten() for r in R]
    T = np.array(T)
    
    return ret, C, S, D, K, R, T


def read_vicon(vicon_path):
    '''
    Reads a Vicon .xcp calibration file 
    Returns 6 lists of size N (N=number of cameras)
    
    INPUTS: 
    - vicon_path: path to .xcp calibration file: string

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of 3x3 arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''

    root = etree.parse(vicon_path).getroot()
    ret, C, S, D, K, R, T = [], [], [], [], [], [], []
    vid_id, vid_ids = 0, []

    video_path = Path(vicon_path).parents[1] / 'videos'
    if not video_path.exists():
        logging.error(f'No video folder found at {video_path}. Required for Vicon calibration.')
        raise FileNotFoundError(f'No video folder found at {video_path}. Required for Vicon calibration.')
    
    for cam_elem in root.findall('Camera'):
        if cam_elem.attrib.get('SYSTEM') == 'DV':
            vid_ids += [vid_id]
            vid_id += 1

            # Camera name and errors
            cam_name = cam_elem.attrib.get('DEVICEID')
            C += [cam_name]
            ret += [float(cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('WORLD_ERROR'))]
            
            # Image size and errors
            cam_path = list(video_path.glob(f'*{cam_name}*'))[0]
            cap = cv2.VideoCapture(cam_path)
            img_res = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
            S += [img_res]

            # Distorsion
            try:
                dist = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('VICON_RADIAL2').split()[3:5]
            except:
                dist = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('VICON_RADIAL').split()
            D += [[float(d) for d in dist] + [0.0, 0.0]]

            # Intrinsic parameters: focal length and principal point (with offset)
            fu = float(cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('FOCAL_LENGTH'))
            fv = fu / float(cam_elem.attrib.get('PIXEL_ASPECT_RATIO'))
            cam_center = [float(c) for c in cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('PRINCIPAL_POINT').split()]
            sensor_size = [float(t) for t in cam_elem.attrib.get('SENSOR_SIZE').split()]
            roi_offset = [(sensor_size[i] - img_res[i])/2 for i in range(2)]
            cu, cv = [cam_center[i] - roi_offset[i] for i in range(2)]
            K += [np.array([fu, 0., cu, 0., fv, cv, 0., 0., 1.]).reshape(3,3)]

            # Extrinsic parameters: rotation matrix and translation vector
            rot = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('ORIENTATION').split()
            R_quat = [float(r) for r in rot]
            R_mat = quat2mat(R_quat, scalar_idx=3)
            R += [R_mat]

            trans = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('POSITION').split()
            T += [[float(t)/1000 for t in trans]]

    # Camera by natural order of their names
    sorted_cams = sorted(zip(C, S, D, K, R, T), key=natural_sort_key)
    C, S, D, K, R, T = zip(*sorted_cams)

    return ret, C, S, D, K, R, T


def read_nokov_text(cal_path):
    '''
    Read a plain-text export or an encrypted XINGYING calibration.
    '''

    data = Path(cal_path).read_bytes()
    try:
        text = data.decode('utf-8-sig').rstrip('\0')
    except UnicodeDecodeError:
        text = ''
    if any(line.strip() in ('[Camera]', '[InExKK]') for line in text.splitlines()):
        return text

    if not data or len(data) % 16:
        raise ValueError('Expected NOKOV calibration text or a complete encrypted .cal file.')
    try:
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    except ImportError as exc:
        raise ImportError("Install 'cryptography' to read encrypted NOKOV .cal files.") from exc

    # XINGYING uses the AES-256-CBC test vector from NIST SP 800-38A.
    key = bytes.fromhex('603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4')
    iv = bytes(range(16))
    decoder = Cipher(algorithms.AES(key), modes.CBC(iv)).decryptor()

    cal_text = (decoder.update(data) + decoder.finalize()).rstrip(b'\0').decode('utf-8-sig')

    return cal_text


def calib_nokov_fun(file_to_convert_path, binning_factor=1):
    '''
    Read a NOKOV XINGYING .cal / plain-text export
    (a file path, or the already decoded text).
    Returns 7 lists of size N (N = number of cameras),
    in the same format as read_vicon.

    OUTPUTS:
    - ret: residual reprojection error (from [Calibration2DRes]): list of floats
    - C: camera name: list of strings
    - S: image size: list of [width, height] floats
    - D: distortion: list of 4-element arrays [k1, k2, p1, p2]
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation (world-to-camera, Rodrigues vector): list of 3-element arrays of floats
    - T: extrinsic translation (world-to-camera, meters): list of 3-element arrays of floats
    '''

    from scipy.spatial.transform import Rotation
    if isinstance(file_to_convert_path, Path) or ('[Camera]' not in str(file_to_convert_path) and '[InExKK]' not in str(file_to_convert_path)):
        text = read_nokov_text(file_to_convert_path)
    else:
        text = str(file_to_convert_path)

    sections = {}
    section = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('['):
            section = line[1:-1] if line.endswith(']') else None
            if section in ('Camera', 'Width', 'Height', 'InExKK', 'Calibration2DRes'):
                if section in sections:
                    raise ValueError(f'Duplicate NOKOV section [{section}].')
                sections[section] = []
        elif section in sections and line and not line.startswith(('#', ';')):
            sections[section].append(line)

    rows = sections.get('InExKK', [])
    count = len(rows)
    for entry in sections.get('Camera', []):
        key, _, value = entry.partition('=')
        if key.strip() == 'NumberOf' and int(value) != count:
            raise ValueError('NOKOV camera count does not match the [InExKK] rows.')
    sizes = []
    for field in ('Width', 'Height'):
        values = ','.join(sections.get(field, [])).rstrip(',').split(',')
        if not count or len(values) != count:
            raise ValueError(f'Expected one [{field}] value per NOKOV camera.')
        sizes.append([float(v) for v in values])

    res_values = ','.join(sections.get('Calibration2DRes', [])).rstrip(',').split(',')
    if res_values and res_values[0] != '':
        if len(res_values) != count:
            raise ValueError('NOKOV [Calibration2DRes] count does not match the camera count.')
        ret = [float(v) for v in res_values]
    else:
        ret = [0.0] * count

    C, S, D, K, R, T = [], [], [], [], [], []
    for i, (row, w, h) in enumerate(zip(rows, *sizes), 1):
        params = [float(v) for v in row.rstrip(',').split(',')]
        if len(params) not in (13, 14, 15) or not np.isfinite([*params, w, h]).all():
            raise ValueError(f'Invalid [InExKK] parameters or image size for camera {i}.')
        f, dx, dy, cx, cy = params[:5]
        if min(f, dx, dy, w, h) <= 0:
            raise ValueError(f'Invalid focal length, pixel pitch or image size for camera {i}.')
        # NOKOV stores the camera center in mm and Euler angles in degrees.
        rotation = Rotation.from_euler('XYZ', -np.array(params[8:11]), degrees=True)
        translation = -rotation.apply(params[5:8]) / 1000
        # Convert distortion from sensor-plane mm to normalized image coordinates.
        k1, k2, p1, p2 = (params[11:] + [0., 0.])[:4]

        C.append(f'cam_{i}')
        S.append([w, h])
        D.append(np.array([k1*f**2, k2*f**4, p1*f, p2*f]))
        K.append(np.array([[f/dx, 0., cx], [0., f/dy, cy], [0., 0., 1.]]))
        R.append(rotation.as_rotvec())
        T.append(translation)

    return ret, C, S, D, K, R, T


def read_intrinsic_yml(intrinsic_path):
    '''
    Reads an intrinsic .yml calibration file
    Returns 3 lists of size N (N=number of cameras):
    - S (image size)
    - K (intrinsic parameters)
    - D (distorsion)

    N.B. : Size is calculated as twice the position of the optical center. Please correct in the .toml file if needed.
    '''
    intrinsic_yml = cv2.FileStorage(intrinsic_path, cv2.FILE_STORAGE_READ)
    cam_number = intrinsic_yml.getNode('names').size()
    N, S, D, K = [], [], [], []
    for i in range(cam_number):
        name = intrinsic_yml.getNode('names').at(i).string()
        N.append(name)
        K.append(intrinsic_yml.getNode(f'K_{name}').mat())
        D.append(intrinsic_yml.getNode(f'dist_{name}').mat().flatten()[:-1])
        S.append([K[i][0,2]*2, K[i][1,2]*2])
    return N, S, K, D
    

def read_extrinsic_yml(extrinsic_path):
    '''
    Reads an intrinsic .yml calibration file
    Returns 3 lists of size N (N=number of cameras):
    - R (extrinsic rotation, Rodrigues vector)
    - T (extrinsic translation)
    '''
    extrinsic_yml = cv2.FileStorage(extrinsic_path, cv2.FILE_STORAGE_READ)
    cam_number = extrinsic_yml.getNode('names').size()
    N, R, T = [], [], []
    for i in range(cam_number):
        name = extrinsic_yml.getNode('names').at(i).string()
        N.append(name)
        R.append(extrinsic_yml.getNode(f'R_{name}').mat().flatten()) # R_1 pour Rodrigues, Rot_1 pour matrice
        T.append(extrinsic_yml.getNode(f'T_{name}').mat().flatten())
    return N, R, T


def calib_easymocap_fun(files_to_convert_paths, binning_factor=1):
    '''
    Reads EasyMocap .yml calibration files

    INPUTS:
    - files_to_convert_paths: paths of the intri.yml and extri.yml calibration files to convert
    - binning_factor: always 1 with easymocap calibration

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''

    extrinsic_path, intrinsic_path = files_to_convert_paths
    C, S, K, D = read_intrinsic_yml(intrinsic_path)
    _, R, T = read_extrinsic_yml(extrinsic_path)
    ret = [np.nan]*len(C)
    
    return ret, C, S, D, K, R, T


def calib_biocv_fun(files_to_convert_paths, binning_factor=1):
    '''
    Convert bioCV calibration files.

    INPUTS:
    - files_to_convert_paths: paths of the calibration files to convert (no extension)
    - binning_factor: always 1 with biocv calibration

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''
    
    logging.info(f'Converting {[Path(f).name for f in files_to_convert_paths]} to .toml calibration file...')

    ret, C, S, D, K, R, T = [], [], [], [], [], [], []
    for i, f_path in enumerate(files_to_convert_paths):
        with open(f_path) as f:
            calib_data = f.read().split('\n')
            ret += [np.nan]
            C += [f'cam_{str(i).zfill(2)}']
            S += [[int(calib_data[0]), int(calib_data[1])]]
            D += [[float(d) for d in calib_data[-2].split(' ')[:4]]]
            K += [np.array([k.strip().split(' ') for k in calib_data[2:5]], np.float32)]
            RT = np.array([k.strip().split(' ') for k in calib_data[6:9]], np.float32)
            R += [cv2.Rodrigues(RT[:,:3])[0].squeeze()]
            T += [RT[:,3]/1000]
                        
    return ret, C, S, D, K, R, T


def calib_opencap_fun(files_to_convert_paths, binning_factor=1):
    '''
    Convert OpenCap calibration files.
    
    Extrinsics in OpenCap are calculated with a vertical board for the world frame.
    As we want the world frame to be horizontal, we need to rotate cameras by -Pi/2 around x in the world frame. 
    T is good the way it is.

    INPUTS:
    - files_to_convert_paths: paths of the .pickle calibration files to convert
    - binning_factor: always 1 with opencap calibration

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''
    
    logging.info(f'Converting {[Path(f).name for f in files_to_convert_paths]} to .toml calibration file...')
    
    ret, C, S, D, K, R, T = [], [], [], [], [], [], []
    for i, f_path in enumerate(files_to_convert_paths):
        with open(f_path, 'rb') as f_pickle:
            calib_data = pickle.load(f_pickle)
            ret += [np.nan]
            C += [f'cam_{str(i).zfill(2)}']
            S += [list(calib_data['imageSize'].squeeze()[::-1])]
            D += [list(calib_data['distortion'][0][:-1])]
            K += [calib_data['intrinsicMat']]
            R_cam = calib_data['rotation']
            T_cam = calib_data['translation'].squeeze()
            
            # Rotate cameras by Pi/2 around x in world frame -> could have just switched some columns in matrix
            # camera frame to world frame
            R_w, T_w = world_to_camera_persp(R_cam, T_cam)
            # x_rotate -Pi/2 and z_rotate Pi
            R_w_90, T_w_90 = rotate_cam(R_w, T_w, ang_x=-np.pi/2, ang_y=0, ang_z=np.pi)
            # world frame to camera frame
            R_c_90, T_c_90 = world_to_camera_persp(R_w_90, T_w_90)
            # store in R and T
            R+=[cv2.Rodrigues(R_c_90)[0].squeeze()]
            T+=[T_cam/1000]

    return ret, C, S, D, K, R, T


def calib_calc_fun(calib_dir, intrinsics_config_dict, extrinsics_config_dict, save_debug_images=True):
    '''
    Obtain intrinsic calibration from a file, using a board, or estimate them from 
    the extrinsics points, assuming fx=fy, centered principal point, and no distortion.
    The calculate extrinsic calibration from a board or from scene coordinates.

    INPUTS:
    - calib_dir: directory containing intrinsic and extrinsic folders, each populated with camera directories
    - intrinsics_config_dict: dictionary of intrinsics parameters
    - extrinsics_config_dict: dictionary of extrinsics parameters

    OUTPUTS:
    - ret: residual reprojection error in _px_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of arrays of floats (Rodrigues)
    - T: extrinsic translation: list of arrays of floats
    '''
    
    overwrite_intrinsics = intrinsics_config_dict.get('overwrite_intrinsics', False)
    calculate_extrinsics = extrinsics_config_dict.get('calculate_extrinsics', True)
    extrinsics_method = extrinsics_config_dict.get('extrinsics_method')#, 'scene')
    extrinsics_dir = Path(calib_dir) / 'extrinsics'

    ret = C = S = D = K = R = T = None

    # Retrieve intrinsics if calib_file found and if overwrite_intrinsics=False
    calib_files = list(Path(calib_dir).glob('*.toml'))
    calib_file = max(calib_files, key=lambda f: f.stat().st_mtime) if calib_files else None # lastly created calibration file
    if not overwrite_intrinsics and calib_file is not None:
        logging.info(f'\nPreexisting calibration file found: \'{calib_file}\'.')
        logging.info(f'\nRetrieving intrinsic parameters from file. Set "overwrite_intrinsics" to true in Config.toml to recalculate them.')
        try:
            ret, C, S, D, K, R, T = read_calib(calib_file)
        except Exception as e:
            logging.warning(f'No intrinsic data found in calibration file {calib_file} ({e}).')
            ret = C = S = D = K = R = T = None

    # Otherwise, calculate intrinsics from the board
    if C is None:
        logging.info(f'\nCalculating intrinsic parameters...')
        try:
            ret, C, S, D, K, R, T = calibrate_intrinsics(calib_dir, intrinsics_config_dict, save_debug_images=save_debug_images)
            # If complete, early write intrinsics in calibration file (only if complete)
            if all(k is not None for k in K):
                calib_output_path = Path(calib_dir) / f'Calib_{extrinsics_method}.toml'
                toml_write(calib_output_path, C, S, D, K, R, T)
        except Exception as e:
            # Intrinsics will be calculated later
            ret = C = S = D = K = R = T = None

    # Otherwise, create calibration file with empty intrinsics, which will be estimated later
    if C is None:
        if not calculate_extrinsics:
            raise RuntimeError('No intrinsic parameters available, and extrinsics are not calculated, so nothing can be estimated.')
        logging.warning('Intrinsic parameters will be estimated with extrinsics, assuming fx=fy, a centered principal point, and no distortion.')
        
        files = list_extrinsics_files(extrinsics_dir)
        if not files:
            raise FileNotFoundError(f'No images or videos found in {extrinsics_dir}.')
        C = [f.parent.name if f.parent != extrinsics_dir else f.stem for f in files]
        ret = [np.nan] * len(C)
        S = [None] * len(C)
        D = [None] * len(C)
        K = [None] * len(C)
        R = [[0.0, 0.0, 0.0] for _ in C]
        T = [[0.0, 0.0, 0.0] for _ in C]

    # If partial intrinsic calibration
    elif any(k is None for k in K):
        if not calculate_extrinsics:
            raise RuntimeError('Some cameras have no valid intrinsics, and extrinsics are not calculated, so they cannot be estimated.')
        logging.warning('Missing intrinsics for some cameras: they will be estimated from the extrinsics points.')
    nb_cams_intrinsics = len(C)

    # Calculate extrinsics
    if calculate_extrinsics:
        logging.info(f'\nCalculating extrinsic parameters...')
        # check that the number of cameras is consistent
        fold = [p for p in extrinsics_dir.iterdir() if p.is_dir()]
        media_files = [p for p in extrinsics_dir.iterdir() if (is_video_file(p) or is_image_file(p))]
        nb_cams_extrinsics = max(len(fold), len(media_files))
        if nb_cams_intrinsics != nb_cams_extrinsics:
            raise Exception(f'Error: The number of cameras is not consistent:\
                    Found {nb_cams_intrinsics} cameras based on the number of intrinsic folders or on calibration file data,\
                    and {nb_cams_extrinsics} cameras based on the number of extrinsic folders.')
        ret, C, S, D, K, R, T = calibrate_extrinsics(calib_dir, extrinsics_config_dict, C, S, K, D, save_debug_images=save_debug_images)
    else:
        logging.info(f'\nExtrinsic parameters won\'t be calculated. Set "calculate_extrinsics" to true in Config.toml to calculate them.')

    return ret, C, S, D, K, R, T


def calibrate_intrinsics(calib_dir, intrinsics_config_dict, save_debug_images=True):
    '''
    Calculate intrinsic parameters from images or videos of a checkerboard
    Extract frames, then detect corners, then calibrate.

    If the calibration fails for a camera, K = D = None. Will be estimated later.

    INPUTS:
    - calib_dir: directory containing intrinsic and extrinsic folders, each populated with camera directories
    - intrinsics_config_dict: dictionary of intrinsics parameters

    OUTPUTS:
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    '''

    intrinsics_dir = Path(calib_dir) / 'intrinsics'
    try:
        root, fold, files = next(os.walk(intrinsics_dir))
        intrinsics_cam_listdirs_names = sorted(fold or [f for f in files if is_video_file(os.path.join(root, f))],
                                                key=natural_sort_key)
    except:
        logging.error(f'Intrinsics calibration failed: No {intrinsics_dir} folder found.')
        raise Exception(f'Intrinsics calibration failed: No {intrinsics_dir} folder found.')
    extract_every_N_sec = intrinsics_config_dict.get('extract_every_N_sec', 1)
    overwrite_extraction = False
    show_detection_intrinsics = intrinsics_config_dict.get('show_detection_intrinsics', True)
    board_type = intrinsics_config_dict.get('board_type', 'charuco')
    corners_nb = intrinsics_config_dict.get('corners_nb', [4, 7])
    square_size = intrinsics_config_dict.get('square_size', 60) / 1000 # convert to meters
    marker_size = square_size * 0.75 # as in calib.io. detectBoard is very tolerant, and work with marker_size = square_size * 0.15 to -0.9
    marker_resolution = str(intrinsics_config_dict.get('marker_resolution', 5)) # resolution of the aruco marker
    ret, C, S, D, K, R, T = [], [], [], [], [], [], []
    
    # Load clicked image points if exist
    image_points = []
    img_pts_path = Path(calib_dir) / 'Image_points.json'
    if img_pts_path.exists():
        with open(img_pts_path, 'r') as f:
            imgp_data = json.load(f)
            image_points = imgp_data.get('intrinsics', [])

    for cam in intrinsics_cam_listdirs_names:
        cam_dir_or_vid = intrinsics_dir / cam
        cam_name = Path(cam).stem
        cam_dir = intrinsics_dir / cam_name

        # Prepare object points
        objp = np.zeros((corners_nb[0]*corners_nb[1],3), np.float32) 
        objp[:,:2] = np.mgrid[0:corners_nb[0],0:corners_nb[1]].T.reshape(-1,2)
        objp[:,:2] = objp[:,0:2]*square_size
        objpoints = [] # 3d points in world space
        imgpoints = [] # 2d points in image plane

        logging.info(f'\nCamera {cam}:')
        if is_video_file(cam_dir_or_vid):
            extract_frames(cam_dir_or_vid, extract_every_N_sec, overwrite_extraction, cam_dir)
            img_vid_files = sorted(cam_dir.glob('*.png'), key=natural_sort_key)
        
        elif cam_dir_or_vid.is_dir():
            img_vid_files = sorted([f for f in (cam_dir_or_vid).glob('*') 
                                    if is_image_file(f) or is_video_file(f)],
                                    key=natural_sort_key)
            if not img_vid_files:
                logging.error(f'No images or videos in {cam_dir_or_vid}')
                raise ValueError(f'No images or videos in {cam_dir_or_vid}')
            if is_video_file(img_vid_files[0]):
                extract_frames(img_vid_files[0], extract_every_N_sec, overwrite_extraction)
                img_vid_files = sorted(cam_dir_or_vid.glob('*.png'), key=natural_sort_key)

        else:
            logging.error(f'{cam_dir_or_vid} is neither a file nor a folder.')
            raise FileNotFoundError(f'{cam_dir_or_vid} is neither a file nor a folder.')

        # find corners
        for img_path in img_vid_files:
            img_name = Path(img_path).name
            if show_detection_intrinsics == True:
                # If previously labeled points exist, check if they are satisfying
                entry = next((e for e in image_points
                            if e["cam_name"] == cam_name and e.get("img_name") == img_name), None)
                if entry is not None and len(entry.get('image_points_2d', [])) > 0:
                    # recalculate reprojected points
                    imgp_prev = np.array(entry['image_points_2d'], dtype=np.float32).reshape(-1, 2)
                    objp_prev = entry.get('object_points_3d', [])
                    objp_prev = np.array(objp_prev, dtype=np.float32).reshape(-1, 3) if len(objp_prev) > 0 else objp
                    create_image_labels(img_path, imgp_prev, calib_dir, 'int', reprojected_points=None, show=True, save=save_debug_images)
                    # Are you satisfied? If so, add to imgpoints and continue; else, redo detection
                    satisfied = show_qt_message_box(
                        "Loaded previous labels",
                        f"Are you satisfied with the previous labels for {cam_name} / {img_name}?",
                        question=True
                    )
                    plt.close('all')
                    if satisfied:
                        imgpoints.append(imgp_prev)
                        objpoints.append(objp_prev)
                        continue
            plt.close('all')

            # If not satisfied, tries to detect corners
            imgp_objp_confirmed = findCorners(img_path, corners_nb, objp=objp, show=show_detection_intrinsics,
                                                board_type=board_type,
                                                aruco_marker_size=marker_size, aruco_square_size=square_size, aruco_marker_resolution=marker_resolution)

            # Append valid img and obj points, save detection image and JSON
            if imgp_objp_confirmed is not None:
                if isinstance(imgp_objp_confirmed, tuple):
                    imgp_confirmed, objp_confirmed = imgp_objp_confirmed
                else:
                    imgp_confirmed, objp_confirmed = imgp_objp_confirmed, objp
                if isinstance(imgp_confirmed, np.ndarray):
                    imgpoints.append(imgp_confirmed)
                    objpoints.append(objp_confirmed)
                    # Save detection image and JSON
                    saved_img_path = create_image_labels(img_path, imgp_confirmed, calib_dir, 'int', reprojected_points=None, show=False, save=save_debug_images)
                    append_points_to_json(calib_dir, 'intrinsics', cam_name, imgp_confirmed, img_name=img_name)
                    append_points_to_json(calib_dir, 'intrinsics', cam_name, objp_confirmed, object_points=True, img_name=img_name)

        if len(imgpoints) < 10:
            logging.info(f'Corners were detected only on {len(imgpoints)} images for camera {cam}. Calibration of intrinsic parameters may not be accurate with fewer than 10 good images of the board.')

        # calculate intrinsics
        img = cv2.imread(str(img_path))
        h, w = [np.float32(i) for i in img.shape[:-1]]
        try:
            objpoints = [pts.astype(np.float32) for pts in objpoints]
            imgpoints = [pts.astype(np.float32) for pts in imgpoints]
            ret_cam, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img.shape[1::-1], 
                                        None, None, flags=(cv2.CALIB_FIX_K3+cv2.CALIB_USE_LU))# + cv2.CALIB_FIX_PRINCIPAL_POINT))
            dist_cam = dist[0]
        except Exception as e:
            logging.warning(f'Intrinsics calibration failed for camera {cam} ({e}). '
                            f'They will be estimated later.')
            ret_cam, mtx, dist_cam = np.nan, None, None

        ret.append(ret_cam)
        C.append(cam)
        S.append([w, h])
        D.append(dist_cam)
        K.append(mtx)
        R.append([0.0, 0.0, 0.0])
        T.append([0.0, 0.0, 0.0])
        
        if mtx is not None:
            logging.info(f'Intrinsics error: {np.around(ret_cam, decimals=3)} px for each cameras.')

    return ret, C, S, D, K, R, T


def calibrate_extrinsics(calib_dir, extrinsics_config_dict, C, S, K, D, save_debug_images=True):
    '''
    Calibrates extrinsic parameters
    from an image or the first frame of a video
    of a checkerboard or of measured clues on the scene

    If intrinsics are missing for a camera (K[i] or D[i] is None), 
    its focal length is estimated along with its translation and rotation, 
    assuming fx=fy, a centered principal point, and no distortion. 

    INPUTS:
    - calib_dir: directory containing intrinsic and extrinsic folders, each populated with camera directories
    - extrinsics_config_dict: dictionary of extrinsics parameters

    OUTPUTS:
    - R: extrinsic rotation: list of arrays of floats (Rodrigues)
    - T: extrinsic translation: list of arrays of floats
    '''

    extrinsics_method = extrinsics_config_dict.get('extrinsics_method', 'scene')
    show_reprojection_error = extrinsics_config_dict.get('show_reprojection_error', True)

    extrinsics_scene = extrinsics_config_dict.get('scene', {})
    extrinsics_static = extrinsics_config_dict.get('static', {})
    extrinsics_charuco = extrinsics_config_dict.get('charuco', {})
    extrinsics_keypoints = extrinsics_config_dict.get('keypoints', {})

    # Detect images or videos in the extrinsics folder, sorted by camera name
    extrinsics_dir = Path(calib_dir) / 'extrinsics'
    img_vid_files = list_extrinsics_files(extrinsics_dir)
    if not img_vid_files:
        logging.error(f'No images or videos found in the folder {extrinsics_dir}.')
        raise FileNotFoundError(f'No images or videos found in the folder {extrinsics_dir}.')

    # Load clicked image points if exist
    img_pts_path = Path(calib_dir) / f'Image_points.json'
    if Path(img_pts_path).exists():
        with open(img_pts_path, 'r') as f:
            imgp_data = json.load(f)
        image_points = imgp_data.get('extrinsics', [])

    ret, R, T = [], [], []
    if extrinsics_method in {'scene', 'chess_static', 'charuco_static'}:
        board_position = extrinsics_static.get('board_position', 'vertical')
        corners_nb = extrinsics_static.get('corners_nb', [4, 7])
        square_size = extrinsics_static.get('square_size', 60) / 1000 # convert to meters
        marker_size = square_size * 0.75 # as in calib.io. detectBoard is very tolerant, and work with marker_size = square_size * 0.15 to -0.9
        marker_resolution = str(extrinsics_static.get('marker_resolution', 5)) # resolution of the aruco marker

        # Define 3D object points
        if extrinsics_method == 'scene':
            object_coords_3d = np.array(extrinsics_scene.get('object_coords_3d', []), dtype=np.float32)
        elif extrinsics_method in ('chess_static', 'charuco_static'):
            board_type = 'chess' if extrinsics_method == 'chess_static' else 'charuco'
            if not board_position:
                logging.warning('board_position not defined in Config.toml. Defaulting to "vertical".')
                board_position = 'vertical'
            object_coords_3d = np.zeros((corners_nb[0] * corners_nb[1], 3), np.float32)
            if board_position == 'horizontal':
                object_coords_3d[:, :2] = np.mgrid[0:corners_nb[1],0:corners_nb[0]].T.reshape(-1, 2)
                object_coords_3d[:, :2] = object_coords_3d[:, 0:2] * square_size + square_size
            else: # 'vertical'
                object_coords_3d[:, [0,2]] = np.mgrid[0:corners_nb[1], 0:corners_nb[0]][::-1].T.reshape(-1, 2)
                object_coords_3d[:, [0,2]] = object_coords_3d[:, [0,2]] * square_size + square_size
                
        # Save reference 3D coordinates as trc
        obj_pts_path = Path(calib_dir) / f'Calibration_points.trc'
        trc_write(object_coords_3d, obj_pts_path)

        # Create or update clicked image points file
        for i, img_vid_file in enumerate(img_vid_files):
            cam_name = img_vid_file.parent.name if img_vid_file.parent!=extrinsics_dir else Path(img_vid_file).stem
            logging.info(f'\nCamera {cam_name}:')
           
            # extract frames from image, or from video if imread is None
            img = cv2.imread(img_vid_file)
            if img is None:
                cap = cv2.VideoCapture(img_vid_file)
                res, img = cap.read()
                if res == False:
                    raise ValueError(f'Could not read image or video: {img_vid_file}')
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]

            # If previously labeled points exist, check if they are satisfying
            if 'image_points' in locals():
                imgp = next((entry['image_points_2d'] for entry in image_points if entry["cam_name"] == cam_name), [])
                objp_ = next((entry['object_points_3d'] for entry in image_points if entry["cam_name"] == cam_name), [])
                if len(objp_) > 0:
                    objp = objp_
                if len(imgp) > 0:
                    # recalculate reprojected points
                    objp = np.array(objp).reshape(-1, 3)
                    imgp = np.array(imgp).reshape(-1, 2)

                    # Pose, with intrinsics estimated if missing. 
                    estimated, D_i, K_i, r, t = calc_extrinsics(objp, imgp, K[i], D[i], (w, h))
                    
                    # Projection of object points to image plane
                    proj_obj = np.squeeze(cv2.projectPoints(objp,r,t,K_i,D_i)[0])
                    proj_obj_all = np.squeeze(cv2.projectPoints(object_coords_3d,r,t,K_i,D_i)[0]) # including the hidden ones
        
                    # Display image with labels and reprojected points
                    saved_img_path = create_image_labels(img_vid_file, imgp, calib_dir, f'ext_{cam_name}', reprojected_points=proj_obj_all, show=show_reprojection_error, save=save_debug_images)

                    # Are you satisfied? If so, add to imgpoints and continue; else, redo detection
                    satisfied = show_qt_message_box(
                        "Loaded previous labels", 
                        f"Are you satisfied with the previous labels for {cam_name}?",
                        question=True
                    )
                    if satisfied:
                        # Calculate reprojection error
                        imgp = np.array(imgp).reshape(-1, 2)
                        imgp_to_objreproj_dist = [euclidean_distance(proj_obj[n], imgp[n]) for n in range(len(proj_obj))]
                        rms_px = np.sqrt(np.sum([d**2 for d in imgp_to_objreproj_dist]) / len(imgp_to_objreproj_dist))
                        ret.append(rms_px)
                        if estimated: S[i] = [w, h]
                        K[i], D[i] = K_i, D_i
                        R.append(r)
                        T.append(t)
                        plt.close('all')
                        continue

                    else:
                        plt.close('all')

            # If not satisfied or previously labeled points don't exist, click them
            if extrinsics_method in ('charuco_static', 'chess_static'):
                imgp, objp = findCorners(img_vid_file, corners_nb, objp=object_coords_3d, show=show_reprojection_error,
                                         board_type=board_type,
                                         aruco_marker_size=marker_size, aruco_square_size=square_size, aruco_marker_resolution=marker_resolution)
                if board_position == 'vertical':
                    objp = objp[:, [1,2,0]]
                if len(imgp) == 0:
                    logging.error('No corners found. Set "show_detection_extrinsics" to true to click corners by hand or use a different calibration method.')
                    raise ValueError('No corners found. Set "show_detection_extrinsics" to true to click corners by hand or use a different calibration method.')

            elif extrinsics_method == 'scene':
                imgp, objp = imgp_objp_visualizer_clicker(img, imgp=[], objp=object_coords_3d, img_path=img_vid_files[i])
                if len(imgp) == 0:
                    logging.error('No points clicked (or fewer than 6). Press \'C\' when the image is displayed, and then click on the image points corresponding to the \'object_coords_3d\' you measured and wrote down in the Config.toml file.')
                    raise ValueError('No points clicked (or fewer than 6). Press \'C\' when the image is displayed, and then click on the image points corresponding to the \'object_coords_3d\' you measured and wrote down in the Config.toml file.')
                if len(objp) < 10:
                    logging.info(f'Only {len(objp)} reference points for camera {cam_name}. Calibration of extrinsic parameters may not be accurate with fewer than 10 reference points, as spread out in the captured volume as possible.')

            elif extrinsics_method == 'keypoints':
                logging.info('Calibration based on keypoints is not available yet.')
                raise NotImplementedError('Calibration based on keypoints is not available yet.')
            
            # Calculate extrinsics
            # If intrinsics are missing, the focal length is estimated by golden section search (centered principal point, no distortion)
            estimated, D_i, K_i, r, t = calc_extrinsics(objp, imgp, K[i], D[i], (w, h))
            K[i], D[i] = K_i, D_i
            if estimated: S[i] = [w, h]

            # Projection of object points to image plane
            proj_obj = np.squeeze(cv2.projectPoints(objp,r,t,K_i,D_i)[0])
            proj_obj_all = np.squeeze(cv2.projectPoints(object_coords_3d,r,t,K_i,D_i)[0]) # including the hidden ones

            # Save detection image with reprojected points and image points in json file
            saved_img_path = create_image_labels(img_vid_file, imgp, calib_dir, f'ext_{cam_name}', reprojected_points=proj_obj_all, show=show_reprojection_error, save=save_debug_images)
            append_points_to_json(calib_dir, 'extrinsics', cam_name, imgp)
            append_points_to_json(calib_dir, 'extrinsics', cam_name, objp, object_points=True)
            if show_reprojection_error:
                show_qt_message_box(
                    "Check reprojection",
                    "Check reprojection and label the next image.",
                    question=False
                )
                plt.close('all')

            # Calculate reprojection error
            imgp_to_objreproj_dist = [euclidean_distance(proj_obj[n], imgp[n]) for n in range(len(proj_obj))]
            rms_px = np.sqrt(np.sum([d**2 for d in imgp_to_objreproj_dist]) / len(imgp_to_objreproj_dist))
            ret.append(rms_px)
            R.append(r)
            T.append(t)
        
    elif extrinsics_method == 'charuco':
        raise NotImplementedError('Calibration with a moving charuco board has not been integrated yet.')

    elif extrinsics_method == 'keypoints':
        ret, R, T = calibrate_extrinsics_keypoints(calib_dir, img_vid_files, extrinsics_config_dict, C, S, K, D)
    
    else:
        raise ValueError('Wrong value for extrinsics_method')

    return ret, C, S, D, K, R, T


def calibrate_extrinsics_keypoints(calib_dir, vid_files, extrinsics_config_dict, C, S, K, D):
    '''
    Calibrates extrinsic parameters from synchronized videos of a person walking in the scene,
    with HumanCalib (https://github.com/flodelaplace/HumanCalib): pose estimation in every view
    (MeTRAbs, or RTMPose + VideoPose3D), linear initialisation, bundle adjustment, then metric
    scale from the participant's height and gravity-aligned orientation (Z up, origin under the
    heels).

    INPUTS:
    - calib_dir: calibration directory; HumanCalib works in calib_dir/humancalib
    - vid_files: one synchronized video per camera, in the order of C
    - extrinsics_config_dict: extrinsics parameters, with the 'keypoints' section, and the
      'project' and 'pose' sections of Config.toml added by calibrate_cams_all
    - C, S, K, D: camera names, image sizes, intrinsic matrices and distortions

    OUTPUTS:
    - ret: reprojection error per camera, in px
    - R: extrinsic rotations (Rodrigues)
    - T: extrinsic translations, in meters
    '''

    try:
        import humancalib
    except ImportError:
        raise ImportError('extrinsics_method = "keypoints" needs HumanCalib: pip install "humancalib[gpu]" '
                          '(MeTRAbs, recommended), or pip install "humancalib[rtmpose]" with pose_engine = "rtmpose". '
                          'See https://github.com/flodelaplace/HumanCalib') from None
    import shutil

    keypoints_config = extrinsics_config_dict.get('keypoints', {})
    pose_engine = keypoints_config.get('pose_engine', 'metrabs')
    frame_budget = keypoints_config.get('frame_budget', 100)
    extract_fps = keypoints_config.get('extract_fps', 'auto')

    # Metric scale: the participant's height, which has to be known here
    height = extrinsics_config_dict.get('project', {}).get('participant_height', 'auto')
    if isinstance(height, (list, tuple)):
        logging.info(f'participant_height is a list: calibrating with the first value, {height[0]} m. The calibration video should show this participant only.')
        height = height[0]
    if not isinstance(height, (int, float)):
        raise ValueError('extrinsics_method = "keypoints" needs the participant\'s height for the metric scale: '
                         'set [project] participant_height to a number in Config.toml (e.g. 1.72), not "auto".')

    vid_files = [Path(f) for f in vid_files if is_video_file(f)]
    if len(vid_files) != len(C):
        raise ValueError(f'extrinsics_method = "keypoints" needs one video per camera in {Path(calib_dir) / "extrinsics"}: '
                         f'found {len(vid_files)} video(s) for {len(C)} camera(s).')

    device = keypoints_config.get('device', extrinsics_config_dict.get('pose', {}).get('device', 'auto'))
    device = 'cpu' if str(device).lower() == 'cpu' else 'cuda'
    if extract_fps == 'auto':   # decimate fast cameras to ~25 Hz: same accuracy, much faster (HumanCalib docs)
        cap = cv2.VideoCapture(str(vid_files[0]))
        extract_fps = 25 if cap.get(cv2.CAP_PROP_FPS) > 50 else None
        cap.release()
    elif extract_fps is False:
        extract_fps = None

    # HumanCalib's inputs: videos named after the cameras, and their intrinsics in Pose2Sim format.
    # Outside calibration/extrinsics, where every folder is counted as a camera.
    work_dir = Path(calib_dir) / 'humancalib'
    videos_dir = work_dir / 'videos'
    shutil.rmtree(videos_dir, ignore_errors=True)
    videos_dir.mkdir(parents=True)
    for cam_name, vid_file in zip(C, vid_files):
        target = videos_dir / f'{cam_name}{vid_file.suffix}'
        try:
            os.link(vid_file, target)        # no copy where the file system allows it
        except OSError:
            shutil.copyfile(vid_file, target)
    intrinsics_path = work_dir / 'Calib_intrinsics.toml'
    toml_write(intrinsics_path, C, S, D, K, [[0.0, 0.0, 0.0]] * len(C), [[0.0, 0.0, 0.0]] * len(C))

    logging.info(f'\nCalibrating extrinsics from a walking person with HumanCalib {humancalib.__version__} '
                 f'({pose_engine}, participant height {height} m). This takes a few minutes per camera.')
    output_dir = work_dir / 'output'
    calib_path = humancalib.calibrate(videos_dir, intrinsics_path, output_dir, height,
                                      pose_engine=pose_engine, device=device,
                                      frame_budget=frame_budget, extract_fps=extract_fps)

    # Back to Pose2Sim: rotations and translations in the order of C, reprojection error per camera
    calib_data = rtoml.load(Path(calib_path))
    R = [np.array(calib_data[cam_name]['rotation'], dtype=float) for cam_name in C]
    T = [np.array(calib_data[cam_name]['translation'], dtype=float) for cam_name in C]
    try:
        with open(output_dir / 'results' / 'summary.json') as f:
            errors = json.load(f).get('cameras_mre_px', {})
        ret = [float(errors.get(cam_name, np.nan)) for cam_name in C]
    except (OSError, ValueError):
        ret = [np.nan] * len(C)
    return ret, R, T

  
def reproj_err_for_focal(f, objp, imgp, size):
    '''
    Compute reprojection error for a given focal length f, assuming 
    fx=fy, centered principal point, zero skew, and no distortion.

    INPUTS:
    - f: focal length in px: float
    - objp: 3D object points (N, 3)
    - imgp: 2D image points (N, 2) or (N, 1, 2)
    - size: image size [w, h]

    OUTPUTS:
    - rms: RMS reprojection error in px (1e9 if solvePnP fails)
    - rvec, tvec: pose from solvePnP (None if it failed)
    - K: 3x3 intrinsic matrix
    '''

    objp = np.asarray(objp, np.float64).reshape(-1, 3)
    imgp = np.asarray(imgp, np.float64).reshape(-1, 2)
    K = np.array([[f, 0, size[0] / 2.0],
                  [0, f, size[1] / 2.0],
                  [0, 0, 1]])
    
    try:
        ret, rvec, tvec = cv2.solvePnP(objp, imgp, K, None)
    except cv2.error:
        ret = False
    if not ret:
        return 1e9, None, None, None
    
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, None)
    proj = proj.reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - imgp) ** 2, axis=1))))
    
    return rms, rvec, tvec, K


def golden_section_search(objp, imgp, size, iter=10, n_grid=50):
    '''
    Estimate focal length (and full calibration) from known 3D points and their corresponding 
    image points, assuming fx=fy, centered principal point, zero skew, and no distortion.
    Log-grid scan to find a plausible valley for f, then 1D golden-section refinement.

    INPUTS:
    - objp: 3D object points (N, 3)
    - imgp: 2D image points (N, 2) or (N, 1, 2)
    - size: image size [w, h]
    - iter: number of golden-section iterations
    - n_grid: number of focal lengths tested in the initial log-grid scan

    OUTPUTS:
    - err: RMS reprojection error in px
    - rvec, tvec: pose from solvePnP (in the unit of objp)
    - K: 3x3 intrinsic matrix
    '''

    # Log grid scan to find a plausible global valley for f
    f_low_init, f_high_init = 0.3 * max(size), 50.0 * max(size)
    logging.info(f'Intrinsic parameters not found. Scanning plausible global valley with focal length spanning [{f_low_init:.2f}, {f_high_init:.2f}] px.')
    fs = np.geomspace(f_low_init, f_high_init, n_grid)
    errs = np.array([reproj_err_for_focal(f, objp, imgp, size)[0] for f in fs])
    if np.all(errs >= 1e9):
        raise ValueError('solvePnP failed for every tested focal length.')
    i = int(np.argmin(errs))
    f_low, f_high = fs[max(i - 1, 0)], fs[min(i + 1, n_grid - 1)]
    logging.info(f'Golden section search around [{f_low:.2f}, {f_high:.2f}] px, starting with a reprojection error of {min(errs):.2f} px.')

    # # Verify f single valley
    # import matplotlib.pyplot as plt
    # plt.semilogx(fs, errs)
    # plt.xlabel('f (px)')
    # plt.ylabel('RMS reproj. error (px)')
    # plt.show()

    # Refine f using golden section search
    golden_ratio = (np.sqrt(5) - 1) / 2
    f_left = f_high - golden_ratio * (f_high - f_low)
    f_right = f_low + golden_ratio * (f_high - f_low)
    err_left, _, _, _ = reproj_err_for_focal(f_left, objp, imgp, size)
    err_right, _, _, _ = reproj_err_for_focal(f_right, objp, imgp, size)
    for _ in range(iter):
        if err_left < err_right:
            f_right, f_high = f_left, f_right
            f_left = f_high - golden_ratio * (f_high - f_low)
            err_right = err_left
            err_left, _, _, _ = reproj_err_for_focal(f_left, objp, imgp, size)
        else:
            f_low, f_left = f_left, f_right
            f_right = f_low + golden_ratio * (f_high - f_low)
            err_left = err_right
            err_right, _, _, _ = reproj_err_for_focal(f_right, objp, imgp, size)

    f_best = (f_low + f_high) / 2
    err, rvec, tvec, K = reproj_err_for_focal(f_best, objp, imgp, size)

    return err, rvec, tvec, K


def calc_extrinsics(objp, imgp, K_i, D_i, img_size):
    '''
    Calculate extrinsics.
    Also estimate intrinsic parameters if they are None, 
    assuming fx=fy, centered principal point, zero skew, and no distortion.

    INPUTS:
    - objp: 3D object points in m (N, 3)
    - imgp: 2D image points in px (N, 2) or (N, 1, 2)
    - K_i: 3x3 intrinsic matrix, or None if to be estimated
    - D_i: distortion coefficients or None
    - img_size: image size (w, h)

    OUTPUTS:
    - estimated: True if intrinsics have been estimated
    - K_i: intrinsic matrix (retrieved or estimated)
    - D_i: distortion coefficients (retrieved or zeros)
    - r: Rodrigues rotation vector
    - t: translation in m
    '''

    objp = np.asarray(objp, np.float64).reshape(-1, 3)
    imgp = np.asarray(imgp, np.float64).reshape(-1, 2)

    # With golden section search on f if unavailable
    if K_i is None or D_i is None:
        if len(objp) < 4:
            raise ValueError('At least 4 point correspondences are needed to estimate intrinsics.')
        if len(objp) < 6:
            logging.warning('Fewer than 6 points: focal length estimate may be unreliable.')
        # objp in mm for numerical conditioning, as for the regular solvePnP call
        err, r, t, K_i = golden_section_search(objp * 1000, imgp, img_size)
        D_i = np.zeros(4)
        if r is None:
            raise ValueError('Could not estimate intrinsic parameters.')
        else:
            r = r.flatten()
            t = t.flatten() / 1000
        logging.info(f'Best estimated focal length: {K_i[0,0]:.1f} px (reprojection error {err:.2f} px). '
                     'Principal point assumed at image center, distortion assumed null.')
        return True, D_i, K_i, r, t

    # With simple solvePnP if intrinsics are available
    K_i, D_i = np.array(K_i), np.array(D_i)
    _, r, t = cv2.solvePnP(objp * 1000, imgp, K_i, D_i)
    r = r.flatten()
    t = t.flatten() / 1000
    return False, D_i, K_i, r, t


def list_extrinsics_files(extrinsics_dir):
    '''
    Images/videos in the extrinsics folder, sorted by camera name.
    Looks in camera subfolders first, then directly in the extrinsics folder.
    '''

    extrinsics_dir = Path(extrinsics_dir)
    img_vid_files = sorted(
        [f for f in extrinsics_dir.glob('*/*') if f.is_file() and (is_image_file(f) or is_video_file(f))],
        key=lambda c: (natural_sort_key(c.parent.name), natural_sort_key(c.name)),
    )
    if not img_vid_files:
        img_vid_files = sorted(
            [f for f in extrinsics_dir.glob('*') if f.is_file() and (is_image_file(f) or is_video_file(f))],
            key=lambda c: [int(n) for n in re.findall(r'\d+', c.name)],
        )
    return img_vid_files


def append_points_to_json(calib_dir, category, cam_name, points, object_points=False, img_name=None):
    '''
    Append points to Image_points.json file incrementally.
    
    INPUTS:
    - calib_dir: calibration directory path
    - category: "intrinsics" or "extrinsics"
    - cam_name: camera name (folder name or video stem)
    - points: array of shape (N, 1, 2) or (N, 2), or list with None for invisible points
    - object_points: bool. If true, points needs to be an array of shape (N, 3)
    - img_name: image file name (intrinsics: several images per camera). None for extrinsics.
    '''

    json_path = Path(calib_dir) / 'Image_points.json'
    
    # Load existing JSON or create new structure
    if json_path.exists():
        with open(json_path, 'r') as f:
            data = json.load(f)
    else:
        data = {"intrinsics": [], "extrinsics": []}
    data.setdefault(category, [])

    # Convert imgpoints to flat list [x1, y1, x2, y2, ...]
    if not object_points:
        if points is None or len(points) == 0:
            image_points_2d = []
        else:
            image_points_2d = []
            for point in points:
                if point is None:
                    # Not visible point
                    image_points_2d.extend([None, None])
                else:
                    # Handle both (1, 2) and (2,) shapes
                    if len(point.shape) == 2:
                        x, y = point[0]
                    else:
                        x, y = point
                    image_points_2d.extend([float(x), float(y)])
    else:
        if points is None or len(points) == 0:
            object_points_3d = []
        else:
            object_points_3d = []
            for point in points:
                x, y, z = point
                object_points_3d.extend([float(x), float(y), float(z)])
    
    # Check if an entry with the same cam_name already exists
    found = False
    for existing_entry in data[category]:
        if existing_entry["cam_name"] == cam_name and existing_entry.get("img_name") == img_name:
            # Overwrite the existing entry
            if not object_points:
                existing_entry['image_points_2d'] = image_points_2d
            else:
                existing_entry['object_points_3d'] = object_points_3d
            found = True
            break
    if not found: # Append new entry
        entry = {"cam_name": cam_name}
        if img_name is not None:
            entry["img_name"] = img_name
        if not object_points:
            entry['image_points_2d'] = image_points_2d
        else:
            entry['object_points_3d'] = object_points_3d
        data[category].append(entry)
    
    # Write back to file
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)


def create_image_labels(img_path, imgpoints, calib_dir, prefix, reprojected_points=None, show=True, save=True):
    '''
    Save image with detected/clicked points drawn on it.
    
    INPUTS:
    - img_path: path to original image
    - imgpoints: array of detected points (N, 1, 2) or (N, 2)
    - calib_dir: calibration directory
    - prefix: "int" or "ext"
    - reprojected_points: optional array of reprojected points for extrinsics (N, 2)
    '''

    img_name = Path(img_path).name
    img = cv2.imread(img_path)
    if img is None:
        cap = cv2.VideoCapture(img_path)
        res, img = cap.read()
        if res == False:
            raise ValueError(f'Could not read image or video: {img_path}')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Draw reprojected points (blue circles) for extrinsics
    if reprojected_points is not None and len(reprojected_points) > 0:
        for point in reprojected_points:
            cv2.circle(img, (int(point[0]), int(point[1])), 8, (0, 0, 255), -1)

    # Draw detected/clicked points (green crosses)
    if imgpoints is not None and len(imgpoints) > 0:
        for point in imgpoints:
            if point is not None:
                if len(point.shape) == 2:
                    x, y = point[0]
                else:
                    x, y = point
                cv2.drawMarker(img, (int(x), int(y)), (0, 255, 0), cv2.MARKER_CROSS, 15, 2)

    cv2.drawMarker(img, (20,25), (0,255,0), cv2.MARKER_CROSS, 15, 2)
    cv2.putText(img, '  Clicked points', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, '  Clicked points', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 2, lineType = cv2.LINE_AA)    
    cv2.circle(img, (20,50), 8, (0,0,255), -1)    
    cv2.putText(img, '  Reprojected object points', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, '  Reprojected object points', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 2, lineType = cv2.LINE_AA)    

    if show:
        from PIL import Image
        im_pil = Image.fromarray(img)
        plt.rcParams['toolbar'] = 'None'
        fig = plt.figure()
        plt.imshow(im_pil)
        plt.axis('off')
        fig.canvas.manager.set_window_title(img_name)
        fig.canvas.manager.window.showMaximized()
        plt.tight_layout()
        plt.show(block=False)

    # Save image
    if save:
        original_filename = img_name
        save_filename = f'{prefix}_{original_filename}'
        save_filename = Path(save_filename).stem + '.png' # if original is .mp4 or other video format
        save_path = Path(calib_dir) / 'debug_images' / save_filename
        os.makedirs(Path(save_path).parent, exist_ok=True)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, img_bgr)
    else:
        save_path = None
    
    return save_path


def draw_charuco_corners_like_chessboard(img, charuco_corners, charuco_ids, board, radius=8, thickness=1):
    '''
    Draws charuco corners styled like cv2.drawChessboardCorners:
    - one color per row, cycling through OpenCV's exact 7-color BGR palette
    - each corner marked with a circle + an X (45°-rotated cross)
    - no squares, no IDs, no connecting lines
    '''

    _LINE_COLORS_BGR = [
        (0, 0, 255),      # red
        (0, 128, 255),    # orange
        (0, 200, 200),    # yellow
        (0, 255, 0),      # green
        (200, 200, 0),    # cyan-ish
        (255, 0, 0),      # blue
        (255, 0, 255),    # magenta
    ]

    if charuco_corners is None or charuco_ids is None:
        return img

    out = img.copy()
    board_size = board.getChessboardSize()   # (squaresX, squaresY)
    n_cols = board_size[0] - 1               # inner-corner columns

    for corner, cid in zip(charuco_corners, charuco_ids.flatten()):
        row = int(cid) // n_cols
        color = _LINE_COLORS_BGR[row % len(_LINE_COLORS_BGR)]

        x, y = corner.ravel()
        cx, cy = int(round(x)), int(round(y))

        # Circle
        cv2.circle(out, (cx, cy), radius, color, thickness, cv2.LINE_AA)

        # 45°-rotated cross (an "X"), sized to fit inside the circle
        d = int(round(radius * 0.7071))  # radius / sqrt(2)
        cv2.line(out, (cx - d, cy - d), (cx + d, cy + d), color, thickness, cv2.LINE_AA)
        cv2.line(out, (cx - d, cy + d), (cx + d, cy - d), color, thickness, cv2.LINE_AA)

    return out


def findCorners(img_path, corner_nb, objp=[], show=True, board_type='charuco', aruco_square_size=0.06, aruco_marker_size=0.045, aruco_marker_resolution=4):
    '''
    Find corners in the photo of a checkerboard or CharUco board.
    Press 'Y' to accept detection, 'N' to dismiss this image, 'C' to click points by hand.
    Left click to add a point, right click to remove the last point.
    Use mouse wheel to zoom in and out and to pan.
    
    Make sure that: 
    - the checkerboard is surrounded by a white border
    - rows != lines, and row is even if lines is odd (or conversely)
    - it is flat and without reflections
    - corner_nb correspond to _internal_ corners
    
    INPUTS:
    - img_path: path to image (or video)
    - corner_nb: [H, W] internal corners in checkerboard or CharUco board: list of two integers [4,7]
    - optional: objp: array [3d corner coordinates]
    - optional: show: choose whether to show corner detections
    - optional: board_type: 'chess' or 'charuco'
    - optional for charuco: aruco_square_size: square size in mm
    - optional for charuco: aruco_marker_resolution: resolution of the marker (e.g. 4 for 'DICT_4X4_50', 'DICT_4X4_100', ...)

    OUTPUTS:
    - imgp_confirmed: array of [[2d corner coordinates]]
    - only if objp!=[]: objp_confirmed: array of [3d corner coordinates]
    '''

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001) # stop refining after 30 iterations or if error less than 0.001px
    
    img_name = Path(img_path).name
    img = cv2.imread(img_path)
    if img is None:
        cap = cv2.VideoCapture(img_path)
        _, img = cap.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Find corners
    if board_type == 'charuco':
        # Test all available dictionaries with the given resolution until one works
        for code_nb, legacy_pattern in [(c, l) for l in [False, True] for c in [50, 100, 250, 1000]]:
            try:
                aruco_dict_name = f'DICT_{aruco_marker_resolution}X{aruco_marker_resolution}_{code_nb}'
                aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, aruco_dict_name))
                board = cv2.aruco.CharucoBoard((corner_nb[1]+1, corner_nb[0]+1), aruco_square_size, aruco_marker_size, aruco_dict)
                if hasattr(board, 'setLegacyPattern'): # OpenCV >= 4.8
                    board.setLegacyPattern(legacy_pattern)
                detector_params = cv2.aruco.DetectorParameters()
                detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                detector = cv2.aruco.CharucoDetector(board, detectorParams=detector_params)
                charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
                if charuco_ids is not None and len(charuco_ids) >= 4:
                    ret = True
                    break
                else:
                    ret = False
            except: # Try next one
                ret = False
                continue

        # If corners are found # Subpixel refinement included in CharUcoDetector
        if ret:
            imgp = charuco_corners  # shape (N, 1, 2)
            objp = board.getChessboardCorners()[charuco_ids.flatten()]  # objp needed because we may detect a partial board
            logging.info(f'{img_name}: {len(charuco_ids)} CharUco corners found.')

            if show:
                # Draw detected CharUco corners
                charuco_corners, charuco_ids = charuco_corners.reshape(-1, 1, 2), charuco_ids.reshape(-1, 1)
                img = draw_charuco_corners_like_chessboard(img, charuco_corners, charuco_ids, board)

                # Add corner index
                ids_flat = charuco_ids.flatten()
                rows = ids_flat // corner_nb[1]
                first_row_idx = np.where(rows == rows.min())[0]
                last_row_idx  = np.where(rows == rows.max())[0]
                first_row_idx = first_row_idx[np.argsort(ids_flat[first_row_idx])]
                last_row_idx  = last_row_idx[np.argsort(ids_flat[last_row_idx])]
                targets = [first_row_idx[0], first_row_idx[-1], last_row_idx[0], last_row_idx[-1]]
                for i in targets:
                    x, y = charuco_corners[i].ravel()
                    label = str(ids_flat[i] + 1)
                    for dx, dy in outline_offsets:
                        cv2.putText(img, label, (int(x)-5+dx, int(y)-5+dy), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                    cv2.putText(img, label, (int(x)-5, int(y)-5), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 1, lineType=cv2.LINE_AA)

                # Visualizer and key press event handler
                for var_to_delete in ['imgp_confirmed', 'objp_confirmed']:
                    if var_to_delete in globals():
                        del globals()[var_to_delete]
                imgp_objp_confirmed = imgp_objp_visualizer_clicker(img, imgp=imgp, objp=objp, img_path=img_path)
            else:
                imgp_objp_confirmed = imgp, objp

    elif board_type == 'chess':
        ret, corners = cv2.findChessboardCorners(gray, corner_nb, None)
        # If corners are found, refine corners
        if ret: 
            imgp = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            logging.info(f'{img_name}: Chessboard corners found.')
            
            if show:
                # Draw corners
                cv2.drawChessboardCorners(img, corner_nb, imgp, ret)
                # Add corner index 
                for i, corner in enumerate(imgp):
                    if i in [0, corner_nb[0]-1, corner_nb[0]*(corner_nb[1]-1), corner_nb[0]*corner_nb[1] -1]:
                        x, y = corner.ravel()
                        for dx, dy in outline_offsets:
                            cv2.putText(img, str(i+1), (int(x)-5+dx, int(y)-5+dy), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                        cv2.putText(img, str(i+1), (int(x)-5, int(y)-5), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,0,0), 1, lineType=cv2.LINE_AA)

                # Visualizer and key press event handler
                for var_to_delete in ['imgp_confirmed', 'objp_confirmed']:
                    if var_to_delete in globals():
                        del globals()[var_to_delete]
                imgp_objp_confirmed = imgp_objp_visualizer_clicker(img, imgp=imgp, objp=objp, img_path=img_path)
            else:
                imgp_objp_confirmed = imgp

    else:
        logging.error(f'Wrong value for board_type: {board_type}. Should be "chess" or "charuco".')
        raise ValueError(f'Wrong value for board_type: {board_type}. Should be "chess" or "charuco".')

    # If corners are not found, dismiss or click points by hand
    if not ret:
        if show:
            # Visualizer and key press event handler
            logging.info(f'{img_name}: Corners not found: please label them by hand.')
            imgp_objp_confirmed = imgp_objp_visualizer_clicker(img, imgp=[], objp=objp, img_path=img_path)
        else:
            logging.info(f'{img_name}: Corners not found. To label them by hand, set "show_detection_intrinsics" to true in the Config.toml file.')
            imgp_objp_confirmed = []

    return imgp_objp_confirmed


def imgp_objp_visualizer_clicker(img, imgp=[], objp=[], img_path=''):
    '''
    Shows image img. 
    If imgp is given, displays them in green
    If objp is given, can be displayed in a 3D plot if 'C' is pressed.
    If img_path is given, just uses it to name the window

    If 'Y' is pressed, closes all and returns confirmed imgp and (if given) objp
    If 'N' is pressed, closes all and returns nothing
    If 'C' is pressed, allows clicking imgp by hand. If objp is given:
        Displays them in 3D as a helper. 
        Left click to add a point, right click to remove the last point.
        Press 'H' to indicate that one of the objp is not visible on image
        Closes all and returns imgp and objp if all points have been clicked
    Allows for zooming and panning with middle click
    
    INPUTS:
    - img: image opened with openCV
    - optional: imgp: detected image points, to be accepted or not. Array of [[2d corner coordinates]]
    - optional: objp: array of [3d corner coordinates]
    - optional: img_path: path to image

    OUTPUTS:
    - imgp_confirmed: image points that have been correctly identified. array of [[2d corner coordinates]]
    - only if objp!=[]: objp_confirmed: array of [3d corner coordinates]
    '''

    global old_image_path
    old_image_path = img_path
    img_name = Path(img_path).name
                                 
    def on_key(event):
        '''
        Handles key press events:
        'Y' to return imgp, 'N' to dismiss image, 'C' to click points by hand.
        Left click to add a point, 'H' to indicate it is not visible, right click to remove the last point.
        '''

        global imgp_confirmed, objp_confirmed, objp_confirmed_notok, scat, ax_3d, fig_3d, events, count
        
        if event.key == 'y':
            # If 'y', close all
            # If points have been clicked, imgp_confirmed is returned, else imgp
            # If objp is given, objp_confirmed is returned in addition
            if 'scat' not in globals() or 'imgp_confirmed' not in globals():
                imgp_confirmed = imgp
                objp_confirmed = objp
            else:
                imgp_confirmed = np.array([imgp.astype('float32') for imgp in imgp_confirmed])
                objp_confirmed = objp_confirmed
            # OpenCV needs at leas 4 correspondance points to calibrate
            if len(imgp_confirmed) < 6:
                objp_confirmed = []
                imgp_confirmed = []
            # close all, del all global variables except imgp_confirmed and objp_confirmed
            plt.close('all')
            if len(objp) == 0:
                if 'objp_confirmed' in globals():
                    del objp_confirmed

        if event.key == 'n' or event.key == 'q':
            # If 'n', close all and return nothing
            plt.close('all')
            imgp_confirmed = []
            objp_confirmed = []

        if event.key == 'c':
            # TODO: RIGHT NOW, IF 'C' IS PRESSED ANOTHER TIME, OBJP_CONFIRMED AND IMGP_CONFIRMED ARE RESET TO []
            # We should reopen a figure without point on it
            img_for_pointing = cv2.imread(old_image_path)
            if img_for_pointing is None:
                cap = cv2.VideoCapture(old_image_path)
                ret, img_for_pointing = cap.read()
            img_for_pointing = cv2.cvtColor(img_for_pointing, cv2.COLOR_BGR2RGB)
            ax.imshow(img_for_pointing)
            # To update the image
            plt.draw()

            if 'objp_confirmed' in globals():
                del objp_confirmed
            # If 'c', allows retrieving imgp_confirmed by clicking them on the image
            scat = ax.scatter([],[],s=100,marker='+',color='g')
            plt.connect('button_press_event', on_click)
            # If objp is given, display 3D object points in black
            if len(objp) != 0 and not plt.fignum_exists(2):
                fig_3d = plt.figure()
                fig_3d.tight_layout()
                fig_3d.canvas.manager.set_window_title('Object points to be clicked')
                ax_3d = fig_3d.add_subplot(projection='3d')
                plt.rc('xtick', labelsize=5)
                plt.rc('ytick', labelsize=5)
                for i, (xs,ys,zs) in enumerate(np.float32(objp)):
                    ax_3d.scatter(xs,ys,zs, marker='.', color='k')
                    ax_3d.text(xs,ys,zs,  f'{str(i+1)}', size=10, zorder=1, color='k') 
                set_axes_equal(ax_3d)
                ax_3d.set_xlabel('X')
                ax_3d.set_ylabel('Y')
                ax_3d.set_zlabel('Z')
                if np.all(objp[:,2] == 0):
                    ax_3d.view_init(elev=90, azim=-90)
                else:
                    ax_3d.view_init(vertical_axis='z')
                # Maintain 3D window on top
                set_always_on_top(fig_3d)
                fig_3d.show()

        if event.key == 'h':
            # If 'h', indicates that one of the objp is not visible on image
            # Displays it in red on 3D plot
            if len(objp) != 0 and 'ax_3d' in globals():
                count = [0 if 'count' not in globals() else count+1][0]
                objp_confirmed_notok = objp[count]
                if 'events' not in globals():
                    # retrieve first objp_confirmed_notok and plot 3D
                    events = [event]
                    # Plot 3D
                    ax_3d.scatter(*objp_confirmed_notok, marker='o', color='r')
                    fig_3d.canvas.draw()

                elif count == len(objp)-1:
                    # Plot 3D
                    ax_3d.scatter(*objp_confirmed_notok, marker='o', color='r')
                    fig_3d.canvas.draw()

                    # Ask for confirmation
                    satisfied = show_qt_message_box(
                        "Confirm labeling", 
                        f"Are you satisfied with your labeling for {img_name}?",
                        question=True
                    )
                    # Disable event picking
                    fig.canvas.callbacks.blocked = True
                    # Confirmed
                    if satisfied == True:
                        plt.close('all')
                        # if all objp have been clicked or indicated as not visible, close all
                        objp_confirmed = np.array([[objp[count]] if 'objp_confirmed' not in globals() else objp_confirmed+[objp[count]]][0])[:-1]
                        imgp_confirmed = np.array(np.expand_dims(scat.get_offsets(), axis=1), np.float32) 
                        for var_to_delete in ['events', 'count', 'scat', 'fig_3d', 'ax_3d', 'objp_confirmed_notok']:
                            if var_to_delete in globals():
                                del globals()[var_to_delete]
                    # Not confirmed
                    else:
                        # remove from plot 
                        ax_3d.collections[-1].remove()
                        fig_3d.canvas.draw()
                        count -= 1
                    # Enable event picking
                    fig.canvas.callbacks.blocked = False

                else:
                    # retrieve other objp_confirmed_notok and plot 3D
                    events.append(event)
                    objp_confirmed_notok = objp[count]
                    ax_3d.scatter(*objp_confirmed_notok, marker='o', color='r')
                    fig_3d.canvas.draw()


    def on_click(event):
        '''
        Detect click position on image
        If right click, last point is removed
        '''
        
        global imgp_confirmed, objp_confirmed, objp_confirmed_notok, events, count, xydata
        
        # Left click in the image: Add clicked point to imgp_confirmed
        # Display it on image and on 3D plot
        if event.button == 1 and event.inaxes == ax: 
            # To remember the event to cancel after right click
            if 'events' in globals():
                events.append(event)
            else:
                events = [event]

            # Add clicked point to image
            xydata = scat.get_offsets()
            new_xydata = np.concatenate((xydata,[[event.xdata,event.ydata]]))
            scat.set_offsets(new_xydata)
            imgp_confirmed = np.expand_dims(scat.get_offsets(), axis=1)    
            plt.draw()

            # Add clicked point to 3D object points if given
            if len(objp) != 0:
                count = [0 if 'count' not in globals() else count+1][0]
                if count==0:
                    # retrieve objp_confirmed
                    objp_confirmed = [objp[count]]
                    # plot 3D
                    ax_3d.scatter(*objp[count], marker='o', color='g')
                    fig_3d.canvas.draw()
                elif count == len(objp)-1:
                    # plot 3D
                    ax_3d.scatter(*objp[count], marker='o', color='g')
                    fig_3d.canvas.draw()
                    # Ask for confirmation
                    satisfied = show_qt_message_box(
                        "Confirm labeling",
                        f"Are you satisfied with your labeling for {img_name}?",
                        question=True
                    )
                    # Disable event picking
                    fig.canvas.callbacks.blocked = True
                    # Confirmed
                    if satisfied == True:
                        plt.close('all')
                        # retrieve objp_confirmed
                        objp_confirmed = np.array([[objp[count]] if 'objp_confirmed' not in globals() else objp_confirmed+[objp[count]]][0])
                        imgp_confirmed = np.array(imgp_confirmed, np.float32)
                        # delete all
                        for var_to_delete in ['events', 'count', 'scat', 'scat_3d', 'fig_3d', 'ax_3d', 'objp_confirmed_notok']:
                            if var_to_delete in globals():
                                del globals()[var_to_delete]
                    # Not confirmed
                    else:
                        # Remove lastpoint from image
                        new_xydata = scat.get_offsets()[:-1]
                        scat.set_offsets(new_xydata)
                        plt.draw()
                        # Remove last point from imgp_confirmed
                        imgp_confirmed = imgp_confirmed[:-1]
                        # remove from plot 
                        ax_3d.collections[-1].remove()
                        fig_3d.canvas.draw()
                        count -= 1
                    # Enable event picking
                    fig.canvas.callbacks.blocked = True                                    

                else:
                    # retrieve objp_confirmed and plot 3D
                    objp_confirmed = [[objp[count]] if 'objp_confirmed' not in globals() else objp_confirmed+[objp[count]]][0]
                    ax_3d.scatter(*objp[count], marker='o', color='g')
                    fig_3d.canvas.draw()
                

        # Right click: 
        # If last event was left click, remove last point and if objp given, from objp_confirmed
        # If last event was 'H' and objp given, remove last point from objp_confirmed_notok
        elif event.button == 3: # right click
            if 'events' in globals():
                # If last event was left click: 
                if 'button' in dir(events[-1]):
                    if events[-1].button == 1: 
                        # Remove lastpoint from image
                        new_xydata = scat.get_offsets()[:-1]
                        scat.set_offsets(new_xydata)
                        plt.draw()
                        # Remove last point from imgp_confirmed
                        imgp_confirmed = imgp_confirmed[:-1]
                        if len(objp) != 0:
                            if count >= 0: 
                                count -= 1
                            # Remove last point from objp_confirmed
                            objp_confirmed = objp_confirmed[:-1]
                            # remove from plot
                            if len(ax_3d.collections) > len(objp):
                                ax_3d.collections[-1].remove()
                                fig_3d.canvas.draw()
                            
                # If last event was 'h' key
                elif events[-1].key == 'h':
                    if len(objp) != 0:
                        if count >= 0: 
                            count -= 1
                        # Remove last point from objp_confirmed_notok
                        objp_confirmed_notok = objp_confirmed_notok[:-1]
                        # remove from plot  
                        if len(ax_3d.collections) > len(objp):
                            ax_3d.collections[-1].remove()
                            fig_3d.canvas.draw()
                
                events = events[:-1]
    

    def set_axes_equal(ax):
        '''
        Make axes of 3D plot have equal scale so that spheres appear as spheres,
        cubes as cubes, etc.
        From https://stackoverflow.com/questions/13685386/how-to-set-the-equal-aspect-ratio-for-all-axes-x-y-z

        Input
        ax: a matplotlib axis, e.g., as output from plt.gca().
        '''

        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()

        x_range = abs(x_limits[1] - x_limits[0])
        x_middle = np.mean(x_limits)
        y_range = abs(y_limits[1] - y_limits[0])
        y_middle = np.mean(y_limits)
        z_range = abs(z_limits[1] - z_limits[0])
        z_middle = np.mean(z_limits)

        # The plot bounding box is a sphere in the sense of the infinity
        # norm, hence I call half the max range the plot radius.
        plot_radius = 0.5*max([x_range, y_range, z_range])

        ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
        ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
        ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])

    # Write instructions
    for dx, dy in outline_offsets:
        cv2.putText(img, 'Type "Y" to accept point detection.', (20+dx, 20+dy), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
        cv2.putText(img, 'If points are wrongfully (or not) detected:', (20+dx, 43+dy), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
        cv2.putText(img, '- Type "N" to dismiss this image,', (20+dx, 66+dy), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
        cv2.putText(img, '- Type "C" to click points by hand (beware of their order).', (20+dx, 89+dy), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
        cv2.putText(img, '   Left click to add a point, Right click to remove it, "H" to indicate it is not visible. ', (20+dx, 112+dy), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
        cv2.putText(img, '   Confirm with "Y", cancel with "N".', (20+dx, 135+dy), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
        cv2.putText(img, 'Use mouse wheel to zoom in and out and to pan.', (20+dx, 158+dy), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, 'Type "Y" to accept point detection.', (20, 20), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, 'If points are wrongfully (or not) detected:', (20, 43), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, '- Type "N" to dismiss this image,', (20, 66), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, '- Type "C" to click points by hand (beware of their order).', (20, 89), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, '   Left click to add a point, Right click to remove it, "H" to indicate it is not visible. ', (20, 112), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, '   Confirm with "Y", cancel with "N".', (20, 135), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 7, lineType = cv2.LINE_AA)
    cv2.putText(img, 'Use mouse wheel to zoom in and out and to pan.', (20, 158), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 7, lineType = cv2.LINE_AA)
    
    # Put image in a matplotlib figure for more controls
    plt.rcParams['toolbar'] = 'None'
    fig, ax = plt.subplots()
    fig = plt.gcf()
    fig.canvas.manager.set_window_title(img_name)
    ax.axis("off")
    for corner in imgp:
        x, y = corner.ravel()
        cv2.drawMarker(img, (int(x),int(y)), (128,128,128), cv2.MARKER_CROSS, 10, 2)
    ax.imshow(img)
    figManager = plt.get_current_fig_manager()
    figManager.window.showMaximized()
    plt.tight_layout()
    
    # Allow for zoom and pan in image
    from mpl_interactions import zoom_factory, panhandler
    zoom_factory(ax)
    ph = panhandler(fig, button=2)

    # Handles key presses to Accept, dismiss, or click points by hand
    cid = fig.canvas.mpl_connect('key_press_event', on_key)
    
    plt.draw()
    plt.show(block=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plt.rcParams['toolbar'] = 'toolmanager'

    for var_to_delete in ['events', 'count', 'scat', 'fig_3d', 'ax_3d', 'objp_confirmed_notok']:
        if var_to_delete in globals():
            del globals()[var_to_delete]

    if 'imgp_confirmed' in globals() and 'objp_confirmed' in globals():
        return imgp_confirmed, objp_confirmed
    elif 'imgp_confirmed' in globals() and not 'objp_confirmed' in globals():
        return imgp_confirmed
    else:
        return


def extract_frames(video_path, extract_every_N_sec=1, overwrite_extraction=False, output_dir=None):
    '''
    Extract frames from video 
    if has not been done yet or if overwrite==True
    
    INPUT:
    - video_path: path to video whose frames need to be extracted
    - extract_every_N_sec: extract one frame every N seconds (can be <1)
    - overwrite_extraction: if True, overwrite even if frames have already been extracted
    - output_dir: directory where extracted frames will be saved (if None, same directory as the video)

    OUTPUT:
    - extracted frames in folder
    '''
    
    video_path = Path(video_path)
    output_dir = Path(output_dir) if output_dir is not None else video_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    if not list(output_dir.glob(f'{video_path.stem}_*.png')) or overwrite_extraction:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = round(cap.get(cv2.CAP_PROP_FPS))
            frame_nb = 0
            logging.info(f'Extracting frames from {video_path} to {output_dir}...')
            while cap.isOpened():
                ret, frame = cap.read()
                if ret == True:
                    if frame_nb % (fps*extract_every_N_sec) == 0:
                        img_path = output_dir / f'{video_path.stem}_{str(frame_nb).zfill(5)}.png'
                        cv2.imwrite(str(img_path), frame)
                    frame_nb+=1
                else:
                    break


def trc_write(object_coords_3d, trc_path):
    '''
    Make Opensim compatible trc file from a dataframe with 3D coordinates

    INPUT:
    - object_coords_3d: list of 3D point lists
    - trc_path: output path of the trc file

    OUTPUT:
    - trc file with 2 frames of the same 3D points
    '''

    #Header
    DataRate = CameraRate = OrigDataRate = 1
    NumFrames = 2
    NumMarkers = len(object_coords_3d)
    keypoints_names = np.arange(NumMarkers)
    header_trc = ['PathFileType\t4\t(X/Y/Z)\t' + Path(trc_path).name, 
            'DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames', 
            '\t'.join(map(str,[DataRate, CameraRate, NumFrames, NumMarkers, 'm', OrigDataRate, NumFrames])),
            'Frame#\tTime\t' + '\t\t\t'.join(str(k) for k in keypoints_names) + '\t\t',
            '\t\t'+'\t'.join([f'X{i+1}\tY{i+1}\tZ{i+1}' for i in range(NumMarkers)])]
    
    # Zup to Yup coordinate system
    object_coords_3d = pd.DataFrame([np.array(object_coords_3d).flatten(), np.array(object_coords_3d).flatten()])
    object_coords_3d = zup2yup(object_coords_3d)
    
    #Add Frame# and Time columns
    object_coords_3d.index = np.array(range(0, NumFrames)) + 1
    object_coords_3d.insert(0, 't', object_coords_3d.index / DataRate)

    #Write file
    with open(trc_path, 'w') as trc_o:
        [trc_o.write(line+'\n') for line in header_trc]
        object_coords_3d.to_csv(trc_o, sep='\t', index=True, header=None, lineterminator='\n')

    return trc_path


def toml_write(calib_path, C, S, D, K, R, T):
    '''
    Writes calibration parameters to a .toml file

    INPUTS:
    - calib_path: path to the output calibration file: string
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of arrays of floats (Rodrigues)
    - T: extrinsic translation: list of arrays of floats

    OUTPUTS:
    - a .toml file cameras calibrations
    '''

    with open(calib_path, 'w+') as cal_f:
        for c in range(len(C)):
            cam=f'[{C[c]}]\n'
            name = f'name = "{C[c]}"\n'
            size = f'size = [ {S[c][0]}, {S[c][1]}]\n' 
            mat = f'matrix = [ [ {K[c][0,0]}, 0.0, {K[c][0,2]}], [ 0.0, {K[c][1,1]}, {K[c][1,2]}], [ 0.0, 0.0, 1.0]]\n'
            dist = f'distortions = [ {D[c][0]}, {D[c][1]}, {D[c][2]}, {D[c][3]}]\n' 
            rot = f'rotation = [ {R[c][0]}, {R[c][1]}, {R[c][2]}]\n'
            tran = f'translation = [ {T[c][0]}, {T[c][1]}, {T[c][2]}]\n'
            fish = f'fisheye = false\n\n'
            cal_f.write(cam + name + size + mat + dist + rot + tran + fish)
        meta = '[metadata]\nadjusted = false\nerror = 0.0\n'
        cal_f.write(meta)


def recap_calibrate(ret, calib_path, calib_full_type):
    '''
    Print a log message giving calibration results. Also stored in User/logs.txt.

    OUTPUT:
    - Message in console
    '''
    
    calib = rtoml.load(Path(calib_path))

    ret_m, ret_px = [], []
    for c, cam in enumerate(calib.keys()):
        if cam != 'metadata':
            f_px = calib[cam]['matrix'][0][0]
            Dm = euclidean_distance(calib[cam]['translation'], [0,0,0])
            if calib_full_type in ['convert_qualisys', 'convert_vicon','convert_opencap', 'convert_biocv', 'convert_nokov']:
                ret_m.append( np.around(ret[c], decimals=3) )
                ret_px.append( np.around(ret[c] / (Dm*1000) * f_px, decimals=3) )
            elif calib_full_type=='calculate':
                ret_px.append( np.around(ret[c], decimals=3) )
                ret_m.append( np.around(ret[c]*Dm*1000 / f_px, decimals=3) )
                
    logging.info(f'\n--> Residual (RMS) calibration errors for each camera are respectively {ret_px} px, \nwhich corresponds to {ret_m} mm.\n')
    logging.info(f'Calibration file is stored at {calib_path}.')


def calibrate_cams_all(config_dict):
    '''
    Either converts a preexisting calibration file, 
    or calculates calibration from scratch (from a board or from points).
    Stores calibration in a .toml file
    Prints recap.
    
    INPUTS:
    - a config_dict dictionary

    OUTPUT:
    - a .toml camera calibration file
    '''

    # Read config_dict
    project_dir = config_dict.get('project', {}).get('session_dir', '.')
    calib_dir = [Path(project_dir) / c for c in os.listdir(project_dir) if ('Calib' in c or 'calib' in c)][0]
    calib_type = config_dict.get('calibration', {}).get('calibration_type', 'convert')

    if calib_type=='convert':
        convert_filetype = config_dict.get('calibration', {}).get('convert', {}).get('convert_from', 'qualisys')
        try:
            if convert_filetype=='qualisys':
                convert_ext = '.qca.txt'
                file_to_convert_path = next(Path(calib_dir).glob(f'*{convert_ext}*'))
                binning_factor = config_dict.get('calibration', {}).get('convert', {}).get('qualisys', {}).get('binning_factor', 1)
            elif convert_filetype=='optitrack':
                file_to_convert_path = ['']
                binning_factor = 1
            elif convert_filetype=='vicon':
                convert_ext = '.xcp'
                file_to_convert_path = next(Path(calib_dir).glob(f'*{convert_ext}'))
                binning_factor = 1
            elif convert_filetype=='nokov':
                convert_ext = '.cal'
                file_to_convert_path = next(Path(calib_dir).glob(f'*{convert_ext}'))
                binning_factor = 1
            elif convert_filetype=='opencap': # all files with .pickle extension
                convert_ext = '.pickle'
                file_to_convert_path = sorted(Path(calib_dir).glob(f'*{convert_ext}'))
                binning_factor = 1
            elif convert_filetype=='easymocap': #intri.yml and intri.yml
                convert_ext = '.yml'
                file_to_convert_path = sorted(Path(calib_dir).glob(f'*{convert_ext}'))
                binning_factor = 1
            elif convert_filetype=='biocv': # all files without extension -> now with .calib extension
                # convert_ext = 'no'
                # list_dir = os.listdir(calib_dir)
                # list_dir_noext = sorted([Path(f).stem for f in list_dir if Path(f).suffix==''])
                # file_to_convert_path = [Path(calib_dir) / f for f in list_dir_noext if Path(calib_dir) / f.is_file()]
                convert_ext = '.calib'
                file_to_convert_path = sorted(Path(calib_dir).glob(f'*{convert_ext}'))
                binning_factor = 1
            elif convert_filetype=='anipose' or convert_filetype=='freemocap' or convert_filetype=='caliscope': # no conversion needed, skips this stage
                logging.info(f'\n--> No conversion needed from Caliscope, AniPose, nor from FreeMocap. Calibration skipped.\n')
                return
            else:
                convert_ext = '???'
                file_to_convert_path = ['']
                raise NameError(f'Calibration conversion from {convert_filetype} is not supported.') from None
            assert file_to_convert_path!=[]
        except:
            raise NameError(f'No file with {convert_ext} extension found in {calib_dir}.')
        
        calib_output_path = Path(calib_dir) / f'Calib_{convert_filetype}.toml'
        calib_full_type = '_'.join([calib_type, convert_filetype])
        args_calib_fun = [file_to_convert_path, binning_factor]
        
    elif calib_type=='calculate':
        intrinsics_config_dict = config_dict.get('calibration', {}).get('calculate', {}).get('intrinsics', {})
        extrinsics_config_dict = config_dict.get('calibration', {}).get('calculate', {}).get('extrinsics', {})
        if extrinsics_config_dict.get('extrinsics_method') == 'keypoints':
            # HumanCalib needs the participant's height and the pose device
            extrinsics_config_dict = dict(extrinsics_config_dict, project=config_dict.get('project', {}),
                                          pose=config_dict.get('pose', {}))
        save_debug_images = config_dict.get('calibration', {}).get('calculate', {}).get('save_debug_images', True)
        extrinsics_method = extrinsics_config_dict.get('extrinsics_method', 'scene')

        calib_output_path = Path(calib_dir) / f'Calib_{extrinsics_method}.toml'
        calib_full_type = calib_type
        args_calib_fun = [calib_dir, intrinsics_config_dict, extrinsics_config_dict, save_debug_images]

    else:
        logging.info('Wrong calibration_type in Config.toml')
    
    # Map calib function
    calib_mapping = {
        'convert_qualisys': calib_qca_fun,
        'convert_optitrack': calib_optitrack_fun,
        'convert_vicon': calib_vicon_fun,
        'convert_nokov': calib_nokov_fun,
        'convert_opencap': calib_opencap_fun,
        'convert_easymocap': calib_easymocap_fun,
        'convert_biocv': calib_biocv_fun,
        'calculate': calib_calc_fun,
        }
    calib_fun = calib_mapping[calib_full_type]

    # Calibrate
    ret, C, S, D, K, R, T = calib_fun(*args_calib_fun)

    # Write calibration file
    toml_write(calib_output_path, C, S, D, K, R, T)
    
    # Recap message
    recap_calibrate(ret, calib_output_path, calib_full_type)
