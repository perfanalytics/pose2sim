#!/usr/bin/env python
# -*- coding: utf-8 -*-


'''
###########################################################################
## OTHER SHARED UTILITIES                                                ##
###########################################################################

Functions shared between modules, and other utilities
'''

## INIT
import os
import sys
import logging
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
import rtoml
import json
import numpy as np
np.set_printoptions(legacy='1.21') # otherwise prints np.float64(3.0) rather than 3.0
import pandas as pd
from scipy import interpolate
from scipy.optimize import linear_sum_assignment
import re
import cv2
import c3d
import itertools as it
from anytree import PreOrderIter
from importlib.metadata import version
from pathlib import Path

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="c3d")


## AUTHORSHIP INFORMATION
__author__ = "David Pagnon"
__copyright__ = "Copyright 2021, Pose2Sim"
__credits__ = ["David Pagnon"]
__license__ = "BSD 3-Clause License"
__version__ = version('pose2sim')
__maintainer__ = "David Pagnon"
__email__ = "contact@david-pagnon.com"
__status__ = "Development"


## CONSTANTS
# 4 points joint angle: between knee and ankle, and toe and heel. Add 90° offset and multiply by -1
# 3 points joint angle: between ankle, knee, hip. -180° offset, multiply by -1
# 2 points segment angle: between horizontal and ankle and knee, 0° offset, multiply by 1 (except trunk and head: -1)
angle_dict = { # lowercase!
    # joint angles
    'right ankle': [['RKnee', 'RAnkle', 'RBigToe', 'RHeel'], 'dorsiflexion', 90, 1],
    'left ankle': [['LKnee', 'LAnkle', 'LBigToe', 'LHeel'], 'dorsiflexion', 90, 1],
    'right knee': [['RAnkle', 'RKnee', 'RHip'], 'flexion', -180, 1],
    'left knee': [['LAnkle', 'LKnee', 'LHip'], 'flexion', -180, 1],
    'right hip': [['RKnee', 'RHip', 'Hip', 'Neck'], 'flexion', 0, -1],
    'left hip': [['LKnee', 'LHip', 'Hip', 'Neck'], 'flexion', 0, -1],
    # 'lumbar': [['Neck', 'Hip', 'RHip', 'LHip'], 'flexion', -180, -1],
    # 'neck': [['Head', 'Neck', 'RShoulder', 'LShoulder'], 'flexion', -180, -1],
    'right shoulder': [['RElbow', 'RShoulder', 'Hip', 'Neck'], 'flexion', 0, -1],
    'left shoulder': [['LElbow', 'LShoulder', 'Hip', 'Neck'], 'flexion', 0, -1],
    'right elbow': [['RWrist', 'RElbow', 'RShoulder'], 'flexion', 180, -1],
    'left elbow': [['LWrist', 'LElbow', 'LShoulder'], 'flexion', 180, -1],
    'right wrist': [['RElbow', 'RWrist', 'RIndex'], 'flexion', -180, 1],
    'left wrist': [['LElbow', 'LIndex', 'LWrist'], 'flexion', -180, 1],

    # segment angles
    'right foot': [['RBigToe', 'RHeel'], 'horizontal', 0, -1],
    'left foot': [['LBigToe', 'LHeel'], 'horizontal', 0, -1],
    'right shank': [['RAnkle', 'RKnee'], 'horizontal', 0, -1],
    'left shank': [['LAnkle', 'LKnee'], 'horizontal', 0, -1],
    'right thigh': [['RKnee', 'RHip'], 'horizontal', 0, -1],
    'left thigh': [['LKnee', 'LHip'], 'horizontal', 0, -1],
    'pelvis': [['LHip', 'RHip'], 'horizontal', 0, -1],
    'trunk': [['Neck', 'Hip'], 'horizontal', 0, -1],
    'shoulders': [['LShoulder', 'RShoulder'], 'horizontal', 0, -1],
    'head': [['Head', 'Neck'], 'horizontal', 0, -1],
    'right arm': [['RElbow', 'RShoulder'], 'horizontal', 0, -1],
    'left arm': [['LElbow', 'LShoulder'], 'horizontal', 0, -1],
    'right forearm': [['RWrist', 'RElbow'], 'horizontal', 0, -1],
    'left forearm': [['LWrist', 'LElbow'], 'horizontal', 0, -1],
    'right hand': [['RIndex', 'RWrist'], 'horizontal', 0, -1],
    'left hand': [['LIndex', 'LWrist'], 'horizontal', 0, -1]
    }

colors = [(255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (0, 0, 0), (255, 255, 255),
            (125, 0, 0), (0, 125, 0), (0, 0, 125), (125, 125, 0), (125, 0, 125), (0, 125, 125), 
            (255, 125, 125), (125, 255, 125), (125, 125, 255), (255, 255, 125), (255, 125, 255), (125, 255, 255), (125, 125, 125),
            (255, 0, 125), (255, 125, 0), (0, 125, 255), (0, 255, 125), (125, 0, 255), (125, 255, 0), (0, 255, 0)]
thickness = 2


## CLASSES
class plotWindow():
    '''
    Display several figures in tabs
    Taken from https://github.com/superjax/plotWindow/blob/master/plotWindow.py
 
    USAGE:
    pw = plotWindow()
    f = plt.figure()
    plt.plot(x1, y1)
    pw.addPlot("1", f)
    f = plt.figure()
    plt.plot(x2, y2)
    pw.addPlot("2", f)
    '''
 
    def __init__(self, parent=None):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
        from PySide6.QtWidgets import QMainWindow, QApplication, QWidget, QTabWidget, QVBoxLayout
 
        self.FigureCanvas = FigureCanvas
        self.NavigationToolbar = NavigationToolbar
        self.QWidget = QWidget
        self.QVBoxLayout = QVBoxLayout
 
        self.app = QApplication.instance()
        if not self.app:
            self.app = QApplication(sys.argv)
        self.MainWindow = QMainWindow()
        self.MainWindow.setWindowTitle("Multitabs figure")
        self.canvases = []
        self.figure_handles = []
        self.toolbar_handles = []
        self.tab_handles = []
        self.current_window = -1
        self.tabs = QTabWidget()
        self.MainWindow.setCentralWidget(self.tabs)
        self.MainWindow.resize(1280, 720)
        self.MainWindow.show()
 
    def addPlot(self, title, figure):
        new_tab = self.QWidget()
        layout = self.QVBoxLayout()
        new_tab.setLayout(layout)
 
        figure.subplots_adjust(left=0.1, right=0.99, bottom=0.1, top=0.91, wspace=0.2, hspace=0.2)
        new_canvas = self.FigureCanvas(figure)
        new_toolbar = self.NavigationToolbar(new_canvas, new_tab)
 
        layout.addWidget(new_canvas)
        layout.addWidget(new_toolbar)
        self.tabs.addTab(new_tab, title)
 
        self.toolbar_handles.append(new_toolbar)
        self.canvases.append(new_canvas)
        self.figure_handles.append(figure)
        self.tab_handles.append(new_tab)
 
    def show(self):
        self.app.exec()
        self.close()
 
    def close(self):
        for figure in self.figure_handles:
            plt.close(figure)
        self.MainWindow.close()
        self.MainWindow.deleteLater()


## FUNCTIONS
def close_plots(pw):
    '''
    Close a plotWindow (show=True) or a list of (title, figure) tuples (show=False).
    '''
    
    if isinstance(pw, list):
        for _, f in pw:
            plt.close(f)
    else:
        pw.close()


def is_video_file(path):
    '''
    Check if the given path is a video file based on its extension.
    
    INPUTS:
    - path (str): The file path to check.

    OUTPUTS:
    - bool: True if the path is a video file, False otherwise.
    '''

    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v', '.mpeg', '.mpg'}
    return Path(path).is_file() and Path(path).suffix.lower() in video_extensions


def is_image_file(path):
    '''
    Check if the given path is an image file based on its extension.
    
    INPUTS:
    - path (str): The file path to check.

    OUTPUTS:
    - bool: True if the path is an image file, False otherwise.
    '''

    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp', '.pdf'}
    return Path(path).is_file() and Path(path).suffix.lower() in image_extensions


def get_max_workers(device='cpu'):
    '''
    Determine the number of parallel workers for pose estimation.
    
    INPUTS:
        device: 'cpu', 'cuda', 'mps', 'rocm', 'gpu', 'npu'
    
    OUTPUTS:
        max_workers: Number of workers (>= 1)
    '''
    
    if device == 'cpu':
        # Half of the CPU cores
        cpu_count = os.cpu_count() or 4
        max_workers = max(1, cpu_count // 2)
    
    else:
        # ~1 GB per worker, 20% headroom
        try: 
            # 'cuda' or 'rocm'
            import torch
            vram_gb = torch.cuda.mem_get_info(0)[0] / 1e9
            max_workers = max(1, int(vram_gb * 0.8)) 
        except Exception: 
            # 'mps' or fallback
            max_workers = 4

    return max_workers


def read_mot(mot_path):
    '''
    Read a .mot file (OpenSim motion file).
    Also reads .sto files.
    
    INPUT:
    - mot_path: path to the .mot file
    
    OUTPUT:
    - data: pandas DataFrame with all data columns, excluding time
    - time_col: pandas Series of time values
    - header: list of header lines
    '''
    
    header_lines = []
    header_end_line = 0
    with open(mot_path, 'r') as f:
        lines = f.readlines()
    
    # Find the end of the header (line after "endheader")
    for i, line in enumerate(lines):
        if line.strip().lower() == 'endheader':
            header_end_line = i
            break
        
    header_lines = lines[:header_end_line + 2]
    
    # Read the data portion
    data = pd.read_csv(mot_path, sep='\t', skiprows=header_end_line + 1)
    
    # Separate time column from data columns
    time_col = data.iloc[:, 0]  # first column is time
    data_cols = data.iloc[:, 1:]  # remaining columns are data
    
    return data_cols, time_col, header_lines


def write_mot(mot_path, mot_data, time_col, header):
    '''
    Write a .mot file (OpenSim motion file).
    
    INPUT:
    - mot_path: path to the output .mot file
    - mot_data: pandas DataFrame of filtered data columns
    - time_col: pandas Series of time values
    - header: list of header lines
    '''
    
    with open(mot_path, 'w') as f:
        for line in header:
            f.write(line)
        
        all_mot_data = pd.concat(
            [pd.Series(time_col, name='time').reset_index(drop=True),
             mot_data.reset_index(drop=True)
            ], axis=1)
        all_mot_data.to_csv(f, sep='\t', index=False, header=None, lineterminator='\n') 


def read_trc(trc_path):
    '''
    Read a .trc file (OpenSim marker trajectory file).

    INPUTS:
    - trc_path (str): The path to the TRC file.

    OUTPUTS:
    - Q_coords (DataFrame): A DataFrame containing the Q coordinates of the markers.
    - frames_col (Series): A Series containing the frame numbers.
    - time_col (Series): A Series containing the time values.
    - markers (list): A list of marker names.
    - header (list): A list of header lines.
    '''

    try:
        with open(trc_path, 'r') as trc_file:
            header = [next(trc_file) for _ in range(5)]
        markers = header[3].split('\t')[2::3]
        markers = [m.strip() for m in markers if m.strip()] # remove last \n character
       
        trc_df = pd.read_csv(trc_path, sep="\t", skiprows=4, encoding='utf-8')
        frames_col, time_col = trc_df.iloc[:, 0], trc_df.iloc[:, 1]
        trc_data = trc_df.drop(trc_df.columns[[0, 1]], axis=1)
        trc_data = trc_data.loc[:, ~trc_data.columns.str.startswith('Unnamed')] # remove unnamed columns
        trc_data.columns = np.array([[m,m,m] for m in markers]).ravel().tolist()

        return trc_data, frames_col, time_col, markers, header
    
    except Exception as e:
        raise ValueError(f"Error reading TRC file at {trc_path}: {e}")
    

def write_trc(trc_path, trc_data, frames_col, time_col, header):
    '''
    Write a .trc file (OpenSim marker trajectory file).
    
    INPUTS:
    - trc_path: path to the output .trc file
    - trc_data: pandas DataFrame of filtered data columns
    - frames_col: pandas Series of frame numbers
    - time_col: pandas Series of time values
    - header: list of header lines
    '''

    try:
        with open(trc_path, 'w') as trc_o:
            for line in header:
                trc_o.write(line)

            all_trc_data = pd.concat(
                [pd.Series(frames_col, name='Frame#').reset_index(drop=True),
                 pd.Series(time_col, name='Time').reset_index(drop=True),
                 trc_data.reset_index(drop=True)
                ], axis=1)
            all_trc_data.to_csv(trc_o, sep='\t', index=False, header=None, lineterminator='\n')

    except Exception as e:
        raise ValueError(f"Error writing TRC file at {trc_path}: {e}")


def extract_trc_data(trc_path):
    '''
    Extract marker names and coordinates from a trc file.

    INPUTS:
    - trc_path: Path to the trc file

    OUTPUTS:
    - marker_names: List of marker names
    - marker_coords: Array of marker coordinates (n_frames, t+3*n_markers)
    '''

    # marker names
    with open(trc_path, 'r') as file:
        lines = file.readlines()
        marker_names_line = lines[3]
        marker_names = marker_names_line.strip().split('\t')[2::3]

    # time and marker coordinates
    trc_data_np = np.genfromtxt(trc_path, skip_header=5, delimiter = '\t')[:,1:] 

    return marker_names, trc_data_np


def add_shoulder_data(trc_data, markers, header):
    '''
    Add shoulder data to trc_data if not present. 
    Defined as the Hip point + 0.53 m in the Y direction + 0.1 m in the Hip to Hip direction.
    Also update header and markers.
    '''

    shoulder_offset = 0.53
    if 'RShoulder' not in markers and 'LShoulder' not in markers:
        markers.append('RShoulder')
        markers.append('LShoulder')

        # Update header
        header[2] = '\t'.join(part if i != 3 else str(len(markers)) for i, part in enumerate(header[2].split('\t')))
        header[3] = header[3].rstrip('\n') + '\tRShoulder\t\t\tLShoulder\t\t\n'
        header[4] = ['\t\t'+'\t'.join([f'X{i+1}\tY{i+1}\tZ{i+1}' for i in range(len(markers))]) + '\t\n'][0]

        # update trc_data
        rhip_data = trc_data['RHip']
        lhip_data = trc_data['LHip']
        rlhip_direction = rhip_data.values - lhip_data.values
        rlhip_direction = rlhip_direction / np.linalg.norm(rlhip_direction, axis=1)[:,None]

        rshoulder_data = pd.DataFrame(rhip_data.values + np.array([0,shoulder_offset,0] + rlhip_direction * 0.1), columns=['RShoulder']*3)
        lshoulder_data = pd.DataFrame(lhip_data.values + np.array([0,shoulder_offset,0] - rlhip_direction * 0.1), columns=['LShoulder']*3)
        trc_data = pd.concat([trc_data, rshoulder_data, lshoulder_data], axis=1)
    
    return trc_data, markers, header


def add_neck_hip_data(trc_data, markers, header):
    '''
    Add neck and midhip data to trc_data if not present.
    Also update header and markers.
    '''

    midpoints = {
        'Neck': ['RShoulder', 'LShoulder'],
        'Hip': ['RHip', 'LHip']}

    for mk_name, r_l_markers in midpoints.items():
        if mk_name in markers:
            continue
        
        try:
            r_l_data = [trc_data[m] for m in r_l_markers]
        except KeyError as e:
            logging.warning(f"Cannot add {mk_name}: missing {e}")
            continue

        # Add marker name
        markers.append(mk_name)
        
        # Update header
        header[2] = '\t'.join(part if i != 3 else str(len(markers)) for i, part in enumerate(header[2].split('\t')))
        header[3] = header[3].rstrip('\n') + f'\t{mk_name}\t\t\n'
        header[4] = '\t\t' + '\t'.join(f'X{i+1}\tY{i+1}\tZ{i+1}' for i in range(len(markers))) + '\t\n'

        # Update trc_data
        mid_values = np.mean(np.stack([d.values for d in r_l_data], axis=0), axis=0)
        mid_data = pd.DataFrame(mid_values, columns=[mk_name] * 3)
        trc_data = pd.concat([trc_data, mid_data], axis=1)

    return trc_data, markers, header


def add_smalltoe_data(trc_data, markers, header):
    '''
    Add small toe data to trc_data if not present.
    Defined as the BigToe point + 0.5*length(BigToe to Heel) in the Hip to Hip direction - 0.2*length(BigToe to Heel) in the BigToe to Heel direction.
    Also update header and markers.
    '''

    if all(col in trc_data.columns for col in ['RBigToe', 'LBigToe', 'RHeel', 'LHeel', 'RHip', 'LHip']):
        if 'RSmallToe' not in markers and 'LSmallToe' not in markers:
            markers.append('RSmallToe')
            markers.append('LSmallToe')

            # Update header
            header[2] = '\t'.join(part if i != 3 else str(len(markers)) for i, part in enumerate(header[2].split('\t')))
            header[3] = header[3].rstrip('\n') + '\tRSmallToe\t\t\tLSmallToe\t\t\n'
            header[4] = ['\t\t'+'\t'.join([f'X{i+1}\tY{i+1}\tZ{i+1}' for i in range(len(markers))]) + '\t\n'][0]

            # update trc_data
            rbigtoe_data, lbigtoe_data = trc_data['RBigToe'], trc_data['LBigToe']
            rheel_data, lheel_data = trc_data['RHeel'], trc_data['LHeel']
            rhip_data, lhip_data = trc_data['RHip'], trc_data['LHip']

            rbigtoe_to_heel_direction = rbigtoe_data.values - rheel_data.values
            rbigtoe_to_heel_direction = rbigtoe_to_heel_direction / np.linalg.norm(rbigtoe_to_heel_direction, axis=1)[:, None]
            lbigtoe_to_heel_direction = lbigtoe_data.values - lheel_data.values
            lbigtoe_to_heel_direction = lbigtoe_to_heel_direction / np.linalg.norm(lbigtoe_to_heel_direction, axis=1)[:, None]
            rbigtoe_to_heel_length = np.linalg.norm(rbigtoe_data.values - rheel_data.values, axis=1)[:, None]
            lbigtoe_to_heel_length = np.linalg.norm(lbigtoe_data.values - lheel_data.values, axis=1)[:, None]

            rlhip_direction = rhip_data.values - lhip_data.values
            rlhip_direction = rlhip_direction / np.linalg.norm(rlhip_direction, axis=1)[:, None]

            rsmalltoe_data = pd.DataFrame(
                rbigtoe_data.values
                + 0.5 * rbigtoe_to_heel_length * rlhip_direction
                - 0.2 * rbigtoe_to_heel_length * rbigtoe_to_heel_direction,
                columns=['RSmallToe'] * 3
            )
            lsmalltoe_data = pd.DataFrame(
                lbigtoe_data.values
                - 0.5 * lbigtoe_to_heel_length * rlhip_direction
                - 0.2 * lbigtoe_to_heel_length * lbigtoe_to_heel_direction,
                columns=['LSmallToe'] * 3
            )
            trc_data = pd.concat([trc_data, rsmalltoe_data, lsmalltoe_data], axis=1)
        
    else:
        logging.warning("Cannot add SmallToe data: some of the following markers are missing: RBigToe, LBigToe, RHeel, LHeel, RHip, LHip.")

    return trc_data, markers, header


def add_shoulder_neck_hip_coords(kpt_name, p_X, p_Y, p_scores, kpt_ids, kpt_names):
    '''
    Adding kpt_name if missing from kpt_names:
    - shoulder: hip + dist(knee,hip) in -Y direction
    - neck: midshoulder
    - hip: midhip
    
    INPUTS:
    - kpt_name: name of the keypoint to add (neck, hip)
    - p_X: list of x coordinates after flipping if needed
    - p_Y: list of y coordinates
    - p_scores: list of confidence scores
    - kpt_ids: list of keypoint ids (see skeletons.py)
    - kpt_names: list of keypoint names (see skeletons.py)
    
    OUTPUTS:
    - p_X: list of x coordinates with added missing coordinate
    - p_Y: list of y coordinates with added missing coordinate
    - p_scores: list of confidence scores with added missing score
    '''

    names, ids = kpt_names.copy(), kpt_ids.copy()
    names.append(kpt_name)
    ids.append(len(p_X))

    if kpt_name in ['RShoulder', 'LShoulder']:
        rknee_coords = (p_X[ids[names.index('RKnee')]], p_Y[ids[names.index('RKnee')]])
        rhip_coords = (p_X[ids[names.index('RHip')]], p_Y[ids[names.index('RHip')]])
        lhip_coords = (p_X[ids[names.index('LHip')]], p_Y[ids[names.index('LHip')]])
        lknee_coords = (p_X[ids[names.index('LKnee')]], p_Y[ids[names.index('LKnee')]])
        knee_hip_dist = np.mean([euclidean_distance(rknee_coords, rhip_coords), euclidean_distance(lknee_coords, lhip_coords)])
        if kpt_name == 'LShoulder':
            lshoulder_X = lhip_coords[0]
            lshoulder_Y = lhip_coords[1] - 1.4 * knee_hip_dist
            lshoulder_score = (p_scores[ids[names.index('LKnee')]] + p_scores[ids[names.index('LHip')]])/2
            new_p_X = np.append(p_X, lshoulder_X)
            new_p_Y = np.append(p_Y, lshoulder_Y)
            new_p_score = np.append(p_scores, lshoulder_score)
        elif kpt_name == 'RShoulder':
            rshoulder_X = rhip_coords[0]
            rshoulder_Y = rhip_coords[1] - 1.4 * knee_hip_dist
            rshoulder_score = (p_scores[ids[names.index('RKnee')]] + p_scores[ids[names.index('LHip')]])/2
            new_p_X = np.append(p_X, rshoulder_X)
            new_p_Y = np.append(p_Y, rshoulder_Y)
            new_p_score = np.append(p_scores, rshoulder_score)

    elif kpt_name == 'Neck':
        new_p_X = (np.abs(p_X[ids[names.index('LShoulder')]]) + np.abs(p_X[ids[names.index('RShoulder')]])) /2
        new_p_Y = (p_Y[ids[names.index('LShoulder')]] + p_Y[ids[names.index('RShoulder')]])/2
        new_p_score = (p_scores[ids[names.index('LShoulder')]] + p_scores[ids[names.index('RShoulder')]])/2

    elif kpt_name == 'Hip':
        new_p_X = (np.abs(p_X[ids[names.index('LHip')]]) + np.abs(p_X[ids[names.index('RHip')]]) ) /2
        new_p_Y = (p_Y[ids[names.index('LHip')]] + p_Y[ids[names.index('RHip')]])/2
        new_p_score = (p_scores[ids[names.index('LHip')]] + p_scores[ids[names.index('RHip')]])/2
    
    else:
        raise ValueError("kpt_name must be 'Neck' or 'Hip'")
    
    p_X = np.append(p_X, new_p_X)
    p_Y = np.append(p_Y, new_p_Y)
    p_scores = np.append(p_scores, new_p_score)

    return p_X, p_Y, p_scores


def common_items_in_list(list1, list2):
    '''
    Do two lists have any items in common at the same index?
    Returns True or False
    '''
    
    for i, j in enumerate(list1):
        if j == list2[i]:
            return True
    return False


def bounding_boxes(js_file, margin_percent=0.1, around='extremities'):
    '''
    Compute the bounding boxes of the people in the json file.
    Either around the extremities (with a margin)
    or around the center of the person (with a margin).

    INPUTS:
    - js_file: json file
    - margin_percent: margin around the person
    - around: 'extremities' or 'center'

    OUTPUT:
    - bounding_boxes: list of bounding boxes [x_min, y_min, x_max, y_max]
    '''

    bounding_boxes = []
    with open(js_file, 'r') as json_f:
        js = json.load(json_f)
        for people in range(len(js['people'])):
            if len(js['people'][people]['pose_keypoints_2d']) < 3: continue
            else:
                x = js['people'][people]['pose_keypoints_2d'][0::3]
                y = js['people'][people]['pose_keypoints_2d'][1::3]
                x_min, x_max = min(x), max(x)
                y_min, y_max = min(y), max(y)

                if around == 'extremities':
                    dx = (x_max - x_min) * margin_percent
                    dy = (y_max - y_min) * margin_percent
                    bounding_boxes.append([x_min-dx, y_min-dy, x_max+dx, y_max+dy])
                
                elif around == 'center':
                    x_mean, y_mean = np.mean(x), np.mean(y)
                    x_size = (x_max - x_min) * (1 + margin_percent)
                    y_size = (y_max - y_min) * (1 + margin_percent)
                    bounding_boxes.append([x_mean - x_size/2, y_mean - y_size/2, x_mean + x_size/2, y_mean + y_size/2])

    return bounding_boxes   


def read_calib(calib_file):
    '''
    Retrieve intrinsic parameters from a Pose2Sim .toml calibration file.
    K=D=None for cameras whose matrix or distortions are missing.

    INPUTS:
    - calib_file: path to .toml calibration file: string
    
    OUTPUTS:
    - ret, C, S, D, K, R, T lists
    '''

    calib_data = rtoml.load(Path(calib_file))

    # Flatten camera names
    if "cameras" in calib_data:
        calib_data = {f"cameras.{k}": v for k, v in calib_data["cameras"].items()}

    # Retrieve data
    ret, C, S, D, K, R, T = [], [], [], [], [], [], []
    for cam, data in calib_data.items():
        if cam == 'metadata':
            continue
        ret.append(0.0)
        C.append(data.get('name', cam.replace('.', '_')))
        S.append(data.get('size'))
        try:
            K_i = np.array(data['matrix'], dtype=float)
            D_i = list(data['distortions'])
            assert K_i.shape == (3, 3) and K_i[0, 0] > 0 and len(D_i) >= 4
        except Exception:
            K_i, D_i = None, None # to be estimated
        K.append(K_i)
        D.append(D_i)
        R.append([0.0, 0.0, 0.0])
        T.append([0.0, 0.0, 0.0])
    if not C:
        raise ValueError('No camera found in file.')

    return ret, C, S, D, K, R, T


def retrieve_calib_params(calib_file):
    '''
    Compute projection matrices from toml calibration file.
    
    INPUT:
    - calib_file: calibration .toml file.
    
    OUTPUT:
    - S: (h,w) vectors as list of 2x1 arrays
    - K: intrinsic matrices as list of 3x3 arrays
    - dist: distortion vectors as list of 4x1 arrays
    - inv_K: inverse intrinsic matrices as list of 3x3 arrays
    - optim_K: intrinsic matrices for undistorting points as list of 3x3 arrays
    - R: rotation rodrigue vectors as list of 3x1 arrays
    - T: translation vectors as list of 3x1 arrays
    '''
    
    calib = rtoml.load(calib_file)

    cal_keys = [c for c in calib.keys() 
                if c not in ['metadata', 'capture_volume', 'charuco', 'checkerboard'] 
                and isinstance(calib[c],dict)]
    S, K, dist, optim_K, inv_K, R, R_mat, T = [], [], [], [], [], [], [], []
    for c, cam in enumerate(cal_keys):
        S.append(np.array(calib[cam]['size']))
        K.append(np.array(calib[cam]['matrix']))
        dist.append(np.array(calib[cam]['distortions']))
        optim_K.append(cv2.getOptimalNewCameraMatrix(K[c], dist[c], [int(s) for s in S[c]], 1, [int(s) for s in S[c]])[0])
        inv_K.append(np.linalg.inv(K[c]))
        R.append(np.array(calib[cam]['rotation']))
        R_mat.append(cv2.Rodrigues(R[c])[0])
        T.append(np.array(calib[cam]['translation']))
    calib_params = {'S': S, 'K': K, 'dist': dist, 'inv_K': inv_K, 'optim_K': optim_K, 'R': R, 'R_mat': R_mat, 'T': T}
            
    return calib_params


def computeP(calib_file, undistort=False):
    '''
    Compute projection matrices from toml calibration file.
    
    INPUT:
    - calib_file: calibration .toml file.
    - undistort: boolean
    
    OUTPUT:
    - P: projection matrix as list of arrays
    '''
    
    calib = rtoml.load(calib_file)
    
    cal_keys = [c for c in calib.keys() 
                if c not in ['metadata', 'capture_volume', 'charuco', 'checkerboard'] 
                and isinstance(calib[c],dict)]
    P = []
    for cam in list(cal_keys):
        K = np.array(calib[cam]['matrix'])
        if undistort:
            S = np.array(calib[cam]['size'])
            dist = np.array(calib[cam]['distortions'])
            optim_K = cv2.getOptimalNewCameraMatrix(K, dist, [int(s) for s in S], 1, [int(s) for s in S])[0]
            Kh = np.block([optim_K, np.zeros(3).reshape(3,1)])
        else:
            Kh = np.block([K, np.zeros(3).reshape(3,1)])
        R, _ = cv2.Rodrigues(np.array(calib[cam]['rotation']))
        T = np.array(calib[cam]['translation'])
        H = np.block([[R,T.reshape(3,1)], [np.zeros(3), 1 ]])
        
        P.append(Kh @ H)
   
    return P


def weighted_triangulation(P_all,x_all,y_all,likelihood_all):
    '''
    Triangulation with direct linear transform,
    weighted with likelihood of joint pose estimation.
    
    INPUTS:
    - P_all: list of arrays. Projection matrices of all cameras
    - x_all,y_all: x, y 2D coordinates to triangulate
    - likelihood_all: likelihood of joint pose estimation
    
    OUTPUT:
    - Q: array of triangulated point (x,y,z,1.)
    '''
    
    A = np.empty((0,4))
    for c in range(len(x_all)):
        P_cam = P_all[c]
        A = np.vstack((A, (P_cam[0] - x_all[c]*P_cam[2]) * likelihood_all[c] ))
        A = np.vstack((A, (P_cam[1] - y_all[c]*P_cam[2]) * likelihood_all[c] ))
        
    if np.shape(A)[0] >= 4:
        S, U, Vt = cv2.SVDecomp(A)
        V = Vt.T
        Q = np.array([V[0][3]/V[3][3], V[1][3]/V[3][3], V[2][3]/V[3][3], 1])
    else: 
        Q = np.array([np.nan,np.nan,np.nan,1])
        
    return Q


def reprojection(P_all, Q):
    '''
    Reprojects 3D point on all cameras.
    
    INPUTS:
    - P_all: list of arrays. Projection matrix for all cameras
    - Q: array of triangulated point (x,y,z,1.)

    OUTPUTS:
    - x_calc, y_calc: list of coordinates of point reprojected on all cameras
    '''
    
    x_calc, y_calc = [], []
    for c in range(len(P_all)):  
        P_cam = P_all[c]
        x_calc.append(P_cam[0] @ Q / (P_cam[2] @ Q))
        y_calc.append(P_cam[1] @ Q / (P_cam[2] @ Q))
        
    return x_calc, y_calc


def euclidean_distance(q1, q2):
    '''
    Euclidean distance between 2 points (N-dim).
    
    INPUTS:
    - q1: list of N_dimensional coordinates of point
         or list of N points of N_dimensional coordinates
    - q2: idem

    OUTPUTS:
    - euc_dist: float. Euclidian distance between q1 and q2
    '''
    
    q1 = np.array(q1)
    q2 = np.array(q2)
    dist = q2 - q1
    
    if len(dist.shape)==1:
        if np.isnan(dist).any():
            return np.inf
        euc_dist = np.sqrt(np.nansum(dist**2))
    else:
        nan_rows = np.isnan(dist).any(axis=1)
        dist[nan_rows] = np.nan
        euc_dist = np.sqrt(np.nansum(dist**2, axis=1))
        euc_dist[nan_rows] = np.nan
        if np.all(np.isnan(euc_dist)):
            return np.inf
    
    return euc_dist


def pad_shape(arr, target_len, fill_value=np.nan):
    '''
    Pads an array to the target length with specified fill values
    
    INPUTS:
    - arr: Input array to be padded.
    - target_len: The target length of the first dimension after padding.
    - fill_value: The value to use for padding (default: np.nan).
    
    OUTPUTS:
    - Padded array with shape (target_len, ...) matching the input dimensions.
    '''

    if len(arr) < target_len:
        pad_shape = (target_len - len(arr),) + arr.shape[1:]
        padding = np.full(pad_shape, fill_value)
        return np.concatenate((arr, padding))
    
    return arr


def trimmed_mean(arr, trimmed_extrema_percent=50):
    '''
    Trimmed mean calculation for an array.

    INPUTS:
    - arr (np.array): The input array.
    - trimmed_extrema_percent (float): The percentage of values to be trimmed from both ends.

    OUTPUTS:
    - float: The trimmed mean of the array.
    '''

    # Sort the array
    sorted_arr = np.sort(arr)
    
    # Determine the indices for the 25th and 75th percentiles (if trimmed_percent = 0.5)
    trimmed_extrema_percent /= 100
    lower_idx = int(len(sorted_arr) * (trimmed_extrema_percent/2))
    upper_idx = int(len(sorted_arr) * (1 - trimmed_extrema_percent/2))
    
    # Slice the array to exclude the 25% lowest and highest values
    trimmed_arr = sorted_arr[lower_idx:upper_idx]
    
    # Return the mean of the remaining values
    if len(trimmed_arr) == 0:
        trimmed_mean_arr = np.nanmean(arr)
    else:
        trimmed_mean_arr = np.nanmean(trimmed_arr)
    
    return trimmed_mean_arr


def world_to_camera_persp(r, t):
    '''
    Converts rotation R and translation T 
    from Qualisys world centered perspective
    to OpenCV camera centered perspective,
    and inversely.

    Qc = RQ+T --> Q = R-1.Qc - R-1.T

    INPUTS:
    - r: rotation matrix (3x3)
    - t: translation vector (3x1)

    OUTPUTS:
    - r: rotation matrix (3x3)
    - t: translation vector (3x1)
    '''

    r = r.T
    t = - r @ t 

    return r, t


def rotate_cam(r, t, ang_x=0, ang_y=0, ang_z=0):
    '''
    Apply rotations around x, y, z in cameras coordinates
    Angle in radians
    '''

    r,t = np.array(r), np.array(t)
    if r.shape == (3,3):
        rt_h = np.block([[r,t.reshape(3,1)], [np.zeros(3), 1 ]]) 
    elif r.shape == (3,):
        rt_h = np.block([[cv2.Rodrigues(r)[0],t.reshape(3,1)], [np.zeros(3), 1 ]])
    
    r_ax_x = np.array([1,0,0, 0,np.cos(ang_x),-np.sin(ang_x), 0,np.sin(ang_x),np.cos(ang_x)]).reshape(3,3) 
    r_ax_y = np.array([np.cos(ang_y),0,np.sin(ang_y), 0,1,0, -np.sin(ang_y),0,np.cos(ang_y)]).reshape(3,3)
    r_ax_z = np.array([np.cos(ang_z),-np.sin(ang_z),0, np.sin(ang_z),np.cos(ang_z),0, 0,0,1]).reshape(3,3) 
    r_ax = r_ax_z @ r_ax_y @ r_ax_x

    r_ax_h = np.block([[r_ax,np.zeros(3).reshape(3,1)], [np.zeros(3), 1]])
    r_ax_h__rt_h = r_ax_h @ rt_h
    
    r = r_ax_h__rt_h[:3,:3]
    t = r_ax_h__rt_h[:3,3]

    return r, t


def quat2rod(quat, scalar_idx=0):
    '''
    Converts quaternion to Rodrigues vector

    INPUT:
    - quat: quaternion. np.array of size 4
    - scalar_idx: index of scalar part of quaternion. Default: 0, sometimes 3

    OUTPUT:
    - rod: Rodrigues vector. np.array of size 3
    '''

    if scalar_idx == 0:
        w, qx, qy, qz = np.array(quat)
    if scalar_idx == 3:
        qx, qy, qz, w = np.array(quat)
    else:
        print('Error: scalar_idx should be 0 or 3')

    rodx = qx * np.tan(w/2)
    rody = qy * np.tan(w/2)
    rodz = qz * np.tan(w/2)
    rod = np.array([rodx, rody, rodz])

    return rod


def quat2mat(quat, scalar_idx=0):
    '''
    Converts quaternion to rotation matrix

    INPUT:
    - quat: quaternion. np.array of size 4
    - scalar_idx: index of scalar part of quaternion. Default: 0, sometimes 3

    OUTPUT:
    - mat: 3x3 rotation matrix
    '''

    if scalar_idx == 0:
        w, qx, qy, qz = np.array(quat)
    elif scalar_idx == 3:
        qx, qy, qz, w = np.array(quat)
    else:
        print('Error: scalar_idx should be 0 or 3')

    r11 = 1 - 2 * (qy**2 + qz**2)
    r12 = 2 * (qx*qy - qz*w)
    r13 = 2 * (qx*qz + qy*w)
    r21 = 2 * (qx*qy + qz*w)
    r22 = 1 - 2 * (qx**2 + qz**2)
    r23 = 2 * (qy*qz - qx*w)
    r31 = 2 * (qx*qz - qy*w)
    r32 = 2 * (qy*qz + qx*w)
    r33 = 1 - 2 * (qx**2 + qy**2)
    mat = np.array([r11, r12, r13, r21, r22, r23, r31, r32, r33]).reshape(3,3).T

    return mat


def sort_stringlist_by_last_number(string_list):
    '''
    Sort a list of strings based on the last number in the string.
    Works if other numbers in the string, if strings after number. Ignores alphabetical order.

    Example: ['json1', 'zero', 'js4on2.b', 'aaaa', 'eypoints_0000003.json', 'ajson0', 'json10']
    gives: ['ajson0', 'json1', 'js4on2.b', 'eypoints_0000003.json', 'json10', 'aaaa', 'zero']
    '''

    def sort_by_last_number(s):
        numbers = re.findall(r'\d+', s)
        if numbers:
            return (False, int(numbers[-1]))
        else:
            return (True, s)
    
    return sorted(string_list, key=sort_by_last_number)


def natural_sort_key(s):
    '''
    Sorts list of strings with numbers in natural order (alphabetical and numerical)
    Example: ['item_1', 'item_2', 'item_10', 'stuff_1']
    '''
    s=str(s)
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]


def zup2yup(Q):
    '''
    Turns Z-up system coordinates into Y-up coordinates
    INPUT:
    - Q: pandas dataframe
    N 3D points as columns, ie 3*N columns in Z-up system coordinates
    and frame number as rows
    OUTPUT:
    - Q: pandas dataframe with N 3D points in Y-up system coordinates
    '''

    # X->Y, Y->Z, Z->X
    cols = list(Q.columns)
    cols = np.array([[cols[i*3+1],cols[i*3+2],cols[i*3]] for i in range(int(len(cols)/3))]).flatten()
    Q = Q[cols]

    return Q
    

def create_c3d_file(c3d_path, marker_names, trc_data_np):
    '''
    Create a c3d file from the data extracted from a trc file.

    INPUTS:
    - c3d_path: Path to the c3d file
    - marker_names: List of marker names
    - trc_data_np: Array of marker coordinates (n_frames, t+3*n_markers)

    OUTPUTS:
    - c3d file
    '''

    # retrieve frame rate
    times = trc_data_np[:,0]
    frame_rate = round((len(times)-1) / (times[-1] - times[0]))

    # Axes permutation to convert from OpenSim (Y-up) to Visual3D (Z-up) # XYZ -> ZXY
    trc_data_np = trc_data_np[:, [0] + [i for j in range(1, len(marker_names)*3, 3) for i in [j+2, j, j+1]]]

    # write c3d file
    writer = c3d.Writer(point_rate=frame_rate, analog_rate=0, point_scale=-1.0, point_units='mm', gen_scale=-1.0)
    writer.set_point_labels(marker_names)
    writer.set_screen_axis(X='+X', Y='+Z')
    
    for frame in trc_data_np:
        residuals = np.full((len(marker_names), 1), 0.0)
        cameras = np.zeros((len(marker_names), 1))
        coords = frame[1:].reshape(-1,3)*1000
        coords = np.where(np.isfinite(coords), coords, 0.0)  # missing points are stored as zeros
        points = np.hstack((coords, residuals, cameras))
        writer.add_frames([(points, np.array([]))])

    writer.set_start_frame(0)
    writer._set_last_frame(len(trc_data_np)-1)

    with open(c3d_path, 'wb') as handle:
        writer.write(handle)


def convert_to_c3d(trc_path):
    '''
    Make Visual3D compatible c3d files from a trc path

    INPUT:
    - trc_path: Path, trc file to convert

    OUTPUT:
    - c3d file
    '''

    trc_path = Path(trc_path)
    c3d_path = trc_path.with_suffix('.c3d')
    marker_names, trc_data_np = extract_trc_data(trc_path)
    create_c3d_file(c3d_path, marker_names, trc_data_np)

    return c3d_path


def interpolate_zeros_nans(col, *args):
    '''
    Interpolate missing points (of value zero),
    unless more than N contiguous values are missing.

    INPUTS:
    - col: pandas column of coordinates
    - args[0] = N: max number of contiguous bad values, above which they won't be interpolated
    - args[1] = kind: 'linear', 'slinear', 'quadratic', 'cubic'. Default: 'cubic'

    OUTPUT:
    - col_interp: interpolated pandas column
    '''

    if len(args)==2:
        N, kind = args
    if len(args)==1:
        N = np.inf
        kind = args[0]
    if not args:
        N = np.inf
    
    # Interpolate nans
    mask = ~(np.isnan(col) | col.eq(0)) # true where nans or zeros
    idx_good = mask.index[mask].tolist()
    if len(idx_good) <= 4:
        return col
    
    if 'kind' not in locals(): # 'linear', 'slinear', 'quadratic', 'cubic'
        f_interp = interpolate.interp1d(idx_good, col[idx_good], kind="linear", bounds_error=False)
    else:
        f_interp = interpolate.interp1d(idx_good, col[idx_good], kind=kind, bounds_error=False)
    col_interp = col.where(mask, f_interp(col.index)) #replace at false index with interpolated values
    
    # Reintroduce nans if length of sequence > N
    idx_notgood = mask.index[~mask].tolist()
    gaps = np.where(np.diff(idx_notgood) > 1)[0] + 1 # where the indices of true are not contiguous
    sequences = np.split(idx_notgood, gaps)
    if sequences[0].size>0:
        for seq in sequences:
            if len(seq) > N: # values to exclude from interpolation are set to false when they are too long 
                col_interp.loc[seq] = np.nan
    
    return col_interp


def points_to_angles(points_list):
    '''
    If len(points_list)==2, computes clockwise angle of ab vector w.r.t. horizontal (e.g. RBigToe, RHeel) 
    If len(points_list)==3, computes clockwise angle from a to c around b (e.g. Neck, Hip, Knee) 
    If len(points_list)==4, computes clockwise angle between vectors ab and cd (e.g. Neck Hip, RKnee RHip)
    
    Points can be 2D or 3D.
    If parameters are float, returns a float between -180.0 and 180.0
    If parameters are arrays, returns an array of floats between -180.0 and 180.0

    INPUTS:
    - points_list: list of arrays of points

    OUTPUTS:
    - ang_deg: float or array of floats. The angle(s) in degrees.
    '''

    if len(points_list) < 2: # if not enough points, return None
        return np.nan
    
    points_array = np.array(points_list)
    dimensions = points_array.shape[-1]

    if len(points_list) == 2:
        vector_u = points_array[0] - points_array[1]
        if dimensions == 2:
            # Segment angle w.r.t. horizontal: atan2(dy, dx) directly
            ang = np.arctan2(vector_u[1], vector_u[0])
            ang_deg = np.degrees(ang)
            return ang_deg
        else:
            if len(points_array.shape)==2:
                vector_v = np.array([1, 0, 0])
            else:
                vector_v = np.array([[1, 0, 0],] * points_array.shape[1])

    elif len(points_list) == 3:
        vector_u = points_array[0] - points_array[1]
        vector_v = points_array[2] - points_array[1]

    elif len(points_list) == 4:
        vector_u = points_array[1] - points_array[0]
        vector_v = points_array[3] - points_array[2]

    else:
        return np.nan

    if dimensions == 2:
        # atan2(cross, dot) gives angle from u to v (CCW positive).
        # Negate to get angle from v to u, matching the old atan2(u)-atan2(v) convention.
        # Range: (-180, 180) instead of (-360, 360), eliminating discontinuities.
        cross = vector_u[0] * vector_v[1] - vector_u[1] * vector_v[0]
        dot = vector_u[0] * vector_v[0] + vector_u[1] * vector_v[1]
        ang = -np.arctan2(cross, dot)
    else:
        cross_product = np.cross(vector_u, vector_v)
        dot_product = np.einsum('ij,ij->i', vector_u, vector_v) # np.dot(vector_u, vector_v) does not work with time series
        ang = np.arctan2(np.linalg.norm(cross_product, axis=-1), dot_product)

    ang_deg = np.degrees(ang)
    
    return ang_deg


def fixed_angles(points_list, ang_name):
    '''
    Compute angle and apply offset and scaling factor.
    Wraps result to (-180, 180] for most angles, or (-90, 90] for pelvis/shoulders.

    INPUTS:
    - points_list: list of arrays of points
    - ang_name: str. The name of the angle to consider.

    OUTPUTS:
    - ang: float. The angle in degrees.
    '''

    ang_params = angle_dict[ang_name]
    ang = points_to_angles(points_list)
    ang = (ang + ang_params[2]) * ang_params[3]
    
    if ang_name in ['pelvis', 'shoulders']:
        ang = (ang + 90) % 180 - 90
    else:
        ang = (ang + 180) % 360 - 180

    return ang


def mean_angles(Q_coords, ang_to_consider = ['right knee', 'left knee', 'right hip', 'left hip']):
    '''
    Compute the mean angle time series from 3D points for a given list of angles.

    INPUTS:
    - Q_coords (DataFrame): The triangulated coordinates of the markers.
    - ang_to_consider (list): The list of angles to consider (requires angle_dict).

    OUTPUTS:
    - ang_mean: The mean angle time series.
    '''

    angs = []
    for ang_name in ang_to_consider:
        ang_params = angle_dict[ang_name]
        ang_mk = ang_params[0]
        if 'Neck' not in Q_coords.columns:
            df_MidShoulder = pd.DataFrame((Q_coords['RShoulder'].values + Q_coords['LShoulder'].values) /2)
            df_MidShoulder.columns = ['Neck']*3
            Q_coords = pd.concat((Q_coords.reset_index(drop=True), df_MidShoulder), axis=1)

        pts_for_angles = []
        for pt in ang_mk:
            # pts_for_angles.append(Q_coords.iloc[:,markers.index(pt)*3:markers.index(pt)*3+3])
            pts_for_angles.append(Q_coords[pt])

        ang = fixed_angles(pts_for_angles, ang_name)
        ang = np.abs(ang)
        angs.append(ang)

    ang_mean = np.mean(angs, axis=0)

    return ang_mean


def best_coords_for_measurements(Q_coords, large_hip_knee_angles=90):
    '''
    Compute the best coordinates for measurements, after removing the
    frames where hip and knee angle are below 45° 
    (coordinates are imprecise when the person is crouching)
    
    INPUTS:
    - Q_coords: pd.DataFrame. The XYZ coordinates of each marker
    - large_hip_knee_angles: int

    OUTPUT:
    - Q_coords_low_angles: pd.DataFrame. The best coordinates for measurements
    '''

    # Remove nans
    Q_coords = Q_coords.dropna(how='all')
    
    # Only keep frames with hip and knee flexion angles below 45% 
    # (if more than 50 of them, else take 50 smallest values)
    try:
        ang_mean = mean_angles(Q_coords, ang_to_consider = ['right knee', 'left knee', 'right hip', 'left hip'])
        Q_coords_low_angles = Q_coords[ang_mean < large_hip_knee_angles]
        if len(Q_coords_low_angles) < 50:
            Q_coords_low_angles = Q_coords.iloc[pd.Series(ang_mean).nsmallest(50).index]
    except:
        Q_coords_low_angles = Q_coords
        logging.warning(f"At least one among the Hip, RAnkle, RKnee, RHip, RShoulder, LAnkle, LKnee, LHip, LShoulder markers is missing for computing the knee and hip angles. Not restricting these angles to be below {large_hip_knee_angles}° as a fallback.")

    if Q_coords_low_angles.empty:
        logging.warning('The selected person might not move, or is crouching for the whole sequence, or is not well detected. Taking all available data instead of filtering them as a fallback.')
        Q_coords_low_angles = Q_coords.copy()
    
    return Q_coords_low_angles


def compute_height(Q_coords, large_hip_knee_angles=90, trimmed_extrema_percent=50):
    '''
    Compute the height of the person from the trc data.
    Adds MidShoulder and Hip columns if not present. 
    If the head or nose markers are missing, approximates height as leg_length/0.485 (Winter, 2009).

    INPUTS:
    - Q_coords: pd.DataFrame. The XYZ coordinates of each marker
    - large_hip_knee_angles: float. Hip and knee angles below this value are considered as imprecise
    - trimmed_extrema_percent: float. Proportion of the most extreme segment values to remove before calculating their mean)
    
    OUTPUT:
    - height: float. The estimated height of the person
    '''
    
    # Retrieve most reliable coordinates, adding MidShoulder and Hip columns if not present
    Q_coords = best_coords_for_measurements(Q_coords, large_hip_knee_angles=large_hip_knee_angles)
    
    # Add MidShoulder column
    if 'MidShoulder' not in Q_coords.columns:
        df_MidShoulder = pd.DataFrame((Q_coords['RShoulder'].values + Q_coords['LShoulder'].values) /2)
        df_MidShoulder.columns = ['MidShoulder']*3
        Q_coords = pd.concat((Q_coords.reset_index(drop=True), df_MidShoulder), axis=1)

    # Add Hip column if not present
    if 'Hip' not in Q_coords.columns:
        df_Hip = pd.DataFrame((Q_coords['RHip'].values + Q_coords['LHip'].values) /2)
        df_Hip.columns = ['Hip']*3
        Q_coords = pd.concat((Q_coords.reset_index(drop=True), df_Hip), axis=1)

    # Automatically compute the height of the person
    feet_pairs = [['RHeel', 'RAnkle'], ['LHeel', 'LAnkle']]
    try:
        rfoot, lfoot = [euclidean_distance(Q_coords[pair[0]], Q_coords[pair[1]]) for pair in feet_pairs]
    except:
        rfoot, lfoot = 0.10, 0.10
        logging.warning('The Heel marker is missing from your model. Considering Foot to Heel size as 10 cm.')

    ankle_to_shoulder_pairs =  [['RAnkle', 'RKnee'], ['RKnee', 'RHip'], ['RHip', 'RShoulder'],
                                ['LAnkle', 'LKnee'], ['LKnee', 'LHip'], ['LHip', 'LShoulder']]
    try:
        rshank, rfemur, rback, lshank, lfemur, lback = [euclidean_distance(Q_coords[pair[0]], Q_coords[pair[1]]) for pair in ankle_to_shoulder_pairs]
    except:
        logging.error('At least one of the following markers is missing for computing the height of the person:\
                            RAnkle, RKnee, RHip, RShoulder, LAnkle, LKnee, LHip, LShoulder.\n\
                            Make sure that the person is entirely visible, or use a calibration file instead, or set "to_meters=false".')
        raise ValueError('At least one of the following markers is missing for computing the height of the person:\
                         RAnkle, RKnee, RHip, RShoulder, LAnkle, LKnee, LHip, LShoulder.\
                         Make sure that the person is entirely visible, or use a calibration file instead, or set "to_meters=false".')

    try:
        try:
            head_pair = [['MidShoulder', 'Head']]
            head = [euclidean_distance(Q_coords[pair[0]], Q_coords[pair[1]]) for pair in head_pair][0]\
                    *1.008
        except:
            head_pair = [['MidShoulder', 'Nose']]
            head = [euclidean_distance(Q_coords[pair[0]], Q_coords[pair[1]]) for pair in head_pair][0]\
                    *1.5
            logging.warning('The Head marker is missing from your model. Considering Neck to Head size as 1.33 times Neck to MidShoulder size.')
        
        heights = (rfoot + lfoot)/2 + (rshank + lshank)/2 + (rfemur + lfemur)/2 + (rback + lback)/2 + head
    
    except:
        logging.warning('Head and Nose markers are missing. Approximating height as leg_length/0.485 (Winter, 2009).')
        leg_lengths = (rfoot + lfoot)/2 + (rshank + lshank)/2 + (rfemur + lfemur)/2
        heights = leg_lengths / 0.485
    
    # Remove the 50% most extreme values
    height = trimmed_mean(heights, trimmed_extrema_percent=trimmed_extrema_percent)

    return height


def compute_leg_length(trc_path, large_hip_knee_angles=90, trimmed_extrema_percent=50):
    '''
    Compute the leg length of the person from the trc data.

    INPUTS:
    - Q_coords: path to the trc file (can be in m or px)
    - large_hip_knee_angles: float. Hip and knee angles below this value are considered as imprecise
    - trimmed_extrema_percent: float. Proportion of the most extreme segment values to remove before calculating their mean)

    OUTPUT:
    - leg_length: float. The estimated leg length of the person
    '''

    Q_coords, frames_col, time_col, markers, header = read_trc(trc_path)

    # Retrieve most reliable coordinates, adding MidShoulder and Hip columns if not present
    Q_coords_low_angles = best_coords_for_measurements(Q_coords, large_hip_knee_angles=large_hip_knee_angles)

    # leg length will be considered as the distance from the hip joint centre to the ankle joint centre
    hip_to_ankle_pairs = [['RAnkle', 'RKnee'], ['LAnkle', 'LKnee'], ['RKnee', 'RHip'], ['LKnee', 'LHip']]

    # calculate the distance between each of the pairs of points
    try:
        rshank, lshank, rthigh, lthigh = [euclidean_distance(Q_coords_low_angles[pair[0]], Q_coords_low_angles[pair[1]]) for pair in hip_to_ankle_pairs]
    except:
        logging.error('At least one of the following markers is missing for computing the leg length of the person:\
                                    RAnkle, RKnee, RHip, LAnkle, LKnee, LHip.')
        raise ValueError('At least one of the following markers is missing for computing the leg length of the person:\
                                 RAnkle, RKnee, RHip, LAnkle, LKnee, LHip.')

    # calculate the average leg length
    lengths = (rshank + lshank)/2 + (rthigh + lthigh)/2

    # Remove the most extreme values
    leg_length = trimmed_mean(lengths, trimmed_extrema_percent)

    return leg_length


def sort_people_sports2d(keyptpre, keypt, scores=None, match_by='bbox', pred_displacement=None, max_dist=None, max_unseen_frames=None, frames_since_last_seen=None):
    '''
    Associate persons across frames, avoiding ID swaps
    A person's ID is matched to a detection in the next frame when they are close to each other
    Both the 2D and 3D cases are supported
    N.B.: Requires the pad_shape function

    Algorithm:
    - By default, sort people based on minimal frame-by-frame keypoint displacement
    - Instead of keypoints, optionally works on bounding boxes or centroids
    - Instead of minimal displacement, optionally predicts positions and minimizes their distances to detections
    - Tracks people through temporary disappearances
    - Sets a maximum number of frames beyond which a non-detected person is forgotten
    - Sets a maximum distance beyond which persons cannot be associated with each other

    Recommendations:
    - Predict displacement: 
               Initialize with np.zeros((n_persons, 2)) in 2D, np.zeros((n_persons, 3)) in 3D, or to None​ for not using it.
               Use when people move in sustained straight lines (eg sprinting, cycling, swimming) or in case of long occlusions or slow framerate. 
               Don't use if there are sudden changes of direction (eg basketball, hopping). 
               Experiment if you are unsure (eg football, ...). 
               
    - Match by Keypoints vs Centroid vs Bbox: 
      - In 2D: Usually favor keypoints, especially if people are passing closely in front of each other with distinct limb positions and limited frame-by-frame limb motion (eg yoga class, ballroom dance, and even wrestling and gymnastics if the framerate is high).
               Favor centroid in crowded scenes where people are very small in the image (eg < 40 pixels). 
               Favor bbox with `predict_displacement=true` with people of different sizes moving in a straight line with fast limb motion and large occlusions (eg sprinting with occlusions).
      - In 3D: Favor keypoints if depth is reliable (eg multiview triangulation), with relatively little frame-by-frame limb motion, and if people are "hugging" each other.
               Favor centroid if depth is unreliable (eg monocular 3D).
               Bboxes are not reliable.

    INPUTS:
    - keyptpre: (K, L, M) array of coordinates for K persons in the previous frame, L keypoints, M 2D/3D coordinates
    - keypt: idem keyptpre, for current frame
    - score: (K, L) array of confidence scores for K persons, L keypoints (optional) 
    - match_by: 'centroid' (default): Euclidean distance between keypoint centroids
                'keypoints': Mean over per-keypoint distances
    - pred_displacements: (K, M) array of M-dimensional displacement for K persons.
                  Initialize with np.zeros((n_persons, 2)) in 2D, np.zeros((n_persons, 3)) in 3D, or None to disable (default).
                  Estimated as prev_centroid_loc - prev_prev_centroid_loc (linear translation), kept if the person has momentarily disappeared.
    - max_dist: Max distance a person can jump from their previous position before being considered as a new one.
                In pixels (eg 50 pixels) or meters (eg 1 meter). Increase if predict_displacement=False. 
                If match_by='bbox', should be interpreted as `1-IoU` (eg 0.7 for a minimum of 30% overlap).
                If None (default), no threshold applied.
                If distance > max_dist, person is treated as new (no association)
    - max_unseen_frames: int or None. Max number of seconds that a person can be unseen before the next person passing by is given a new ID.
                        If None (default), staleness tracking is disabled.
    - frames_since_last_seen: array of shape (K,) tracking how many frames since each previous person
                              was last seen. Required when max_unseen_frames is not None. Updated and returned.
    
    OUTPUTS:
    - tracked_keypoints: (N, L, M) array with N reordered persons with values of previous frame in empty slots (for tracking)
                         Use this as keyptpre in the next frame.
    - sorted_keypoints: (N, L, M) array with N reordered persons with nans in empty slots (actually detected persons)
    - sorted_scores: If scores in inputs: (N, L) array with reordered scores with nans in empty slots
                     Otherwise, (N,) array mapping output index to original curr index (-1 if unmatched)
    - frames_since_last_seen: (N,) updated staleness counter array (only returned when max_unseen_frames is not None)
    - pred_displacements: (N, M) updated velocity array. Only returned when velocities is not None.
    '''

    use_staleness = max_unseen_frames is not None
    use_prediction = pred_displacement is not None

    # Handle empty frames
    n_prev = len(keyptpre)
    n_curr = len(keypt)
    if n_prev == 0 and n_curr == 0:
        if scores is not None:
            ret = (np.array([]), np.array([]), np.array([]))
        else:
            ret = (np.array([]), np.array([]), np.array([], dtype=int))
        if use_staleness: ret += (np.array([], dtype=int),)
        if use_prediction: ret += (pred_displacement,)
        return ret
    if n_prev == 0:
        new_fsls = np.zeros(n_curr, dtype=int)
        if scores is not None:
            ret = (keypt.copy(), keypt, scores)
        else:
            ret = (keypt.copy(), keypt, np.arange(n_curr))
        if use_staleness: ret += (new_fsls,)
        if use_prediction: ret += (np.zeros((n_curr, keypt.shape[2])),)
        return ret
    
    # Initialize frames_since_last_seen if staleness tracking is enabled but not yet started
    if use_staleness and frames_since_last_seen is None:
        frames_since_last_seen = np.zeros(n_prev, dtype=int)

    # Predict positions of previous frame keypoints if prediction is enabled
    keyptpre_orig = keyptpre.copy()
    if use_prediction:
        keyptpre = keyptpre + pred_displacement[:, np.newaxis, :]

    # Broadcasts the computation of distance matrix for all possible associations instead of using euclidean_distance in a loop
    if match_by == 'bbox':
        bboxes_pre = np.stack([
            np.nanmin(keyptpre[..., 0], axis=1),
            np.nanmin(keyptpre[..., 1], axis=1),
            np.nanmax(keyptpre[..., 0], axis=1),
            np.nanmax(keyptpre[..., 1], axis=1)
        ], axis=1)
        bboxes = np.stack([
            np.nanmin(keypt[..., 0], axis=1),
            np.nanmin(keypt[..., 1], axis=1),
            np.nanmax(keypt[..., 0], axis=1),
            np.nanmax(keypt[..., 1], axis=1)
        ], axis=1)
        # IoU matrix
        inter_x1 = np.maximum(bboxes_pre[:, None, 0], bboxes[None, :, 0])
        inter_y1 = np.maximum(bboxes_pre[:, None, 1], bboxes[None, :, 1])
        inter_x2 = np.minimum(bboxes_pre[:, None, 2], bboxes[None, :, 2])
        inter_y2 = np.minimum(bboxes_pre[:, None, 3], bboxes[None, :, 3])
        inter_area = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
        area_pre  = (bboxes_pre[:, 2] - bboxes_pre[:, 0]) * (bboxes_pre[:, 3] - bboxes_pre[:, 1])
        area = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        union_area = area_pre[:, None] + area[None, :] - inter_area
        iou_matrix = np.where(union_area > 0, inter_area / union_area, 0.0)
        dist_matrix = 1.0 - iou_matrix  # cost = 1 − IoU
    
    elif match_by == 'centroid':
        centpre = np.nanmean(keyptpre, axis=1)
        cent = np.nanmean(keypt, axis=1)
        diff = cent[np.newaxis, :, :] - centpre[:, np.newaxis, :]
        dist_matrix = np.sqrt(np.nansum(diff**2, axis=2))
    
    else:  # 'keypoints'
        diff = keypt[None, :, :, :] - keyptpre[:, None, :, :]
        distances_per_keypoint = np.sqrt(np.nansum(diff**2, axis=3))
        dist_matrix = np.nanmean(distances_per_keypoint, axis=2)

    # Inflate distances for stale persons so they won't attract new detections
    if use_staleness:
        stale_mask = frames_since_last_seen >= max_unseen_frames
        dist_matrix[stale_mask, :] = 1e10

    # Hungarian algorithm instead of min_with_single_indices in previous versions (faster when many people)
    # Finds the associations with smallest distances between previous and current frame, each person associated only once, with max distance threshold
    assignment_matrix = dist_matrix
    if max_dist is not None:
        assignment_matrix = np.where(dist_matrix > max_dist, 1e10, dist_matrix)
    pre_ids, curr_ids = linear_sum_assignment(assignment_matrix)
    
    # Filter associations based on max_dist threshold
    valid_associations = []
    if max_dist is not None:
        for pre_id, curr_id in zip(pre_ids, curr_ids):
            if dist_matrix[pre_id, curr_id] <= max_dist:
                valid_associations.append((pre_id, curr_id))
    else:
        valid_associations = list(zip(pre_ids, curr_ids))
    
    # Track non associated people in current frame (new people)
    associated_curr_ids = set([curr_id for _, curr_id in valid_associations])
    unassociated_curr_ids = [i for i in range(n_curr) if i not in associated_curr_ids]

    # Create sorted_keypoints filled with nans (existing slots + truly new persons)
    n_total = n_prev + len(unassociated_curr_ids)
    sorted_keypoints = np.full((n_total,) + keypt.shape[1:], np.nan)
    if scores is not None:
        sorted_scores = np.full((n_total,) + scores.shape[1:], np.nan)
    else:
        sorted_ids = np.full(n_total, -1)

    # Map valid associations to their previous indices
    for prev_idx, curr_idx in valid_associations:
        sorted_keypoints[prev_idx] = keypt[curr_idx]
        if scores is not None:
            sorted_scores[prev_idx] = scores[curr_idx]
        else:
            sorted_ids[prev_idx] = curr_idx
    
    # Add unassociated current detections as new people
    for new_idx, curr_idx in enumerate(unassociated_curr_ids):
        sorted_keypoints[n_prev + new_idx] = keypt[curr_idx]
        if scores is not None:
            sorted_scores[n_prev + new_idx] = scores[curr_idx]
        else:
            sorted_ids[n_prev + new_idx] = curr_idx

    # Keep track of previous values when missing
    keyptpre_padded = pad_shape(keyptpre_orig, n_total, fill_value=np.nan)  # Pad keyptpre to match new size
    tracked_keypoints = np.where(
        np.isnan(sorted_keypoints) & ~np.isnan(keyptpre_padded), 
        keyptpre_padded, 
        sorted_keypoints)
    
    # Update frames_since_last_seen
    if use_staleness:
        updated_fsls = np.full(n_total, 0, dtype=int)
        updated_fsls[:n_prev] = frames_since_last_seen + 1
        for prev_idx, _ in valid_associations:
            updated_fsls[prev_idx] = 0  # reset for matched (including recycled stale slots)
    
    # Update predictions
    if use_prediction:
        updated_predictions = np.zeros((n_total, keyptpre_orig.shape[2]))
        updated_predictions[:n_prev] = pred_displacement # carry forward for unmatched tracks
        if valid_associations:
            pre_va, curr_va = zip(*valid_associations)
            pre_va, curr_va = list(pre_va), list(curr_va)
            updated_predictions[pre_va] = (np.nanmean(keypt[curr_va], axis=1) -
                                        np.nanmean(keyptpre_orig[pre_va], axis=1))

    # Returns
    if use_staleness:
        if scores is not None:
            ret = (tracked_keypoints, sorted_keypoints, sorted_scores, updated_fsls)
        else:
            ret = (tracked_keypoints, sorted_keypoints, sorted_ids, updated_fsls)
    else:
        if scores is not None:
            ret = (tracked_keypoints, sorted_keypoints, sorted_scores)
        else:
            ret = (tracked_keypoints, sorted_keypoints, sorted_ids)
    if use_prediction:
        ret += (updated_predictions,)
    return ret


def sort_people_rtmlib(pose_tracker, keypoints, scores):
    '''
    Associate persons across frames (RTMLib method)

    INPUTS:
    - pose_tracker: PoseTracker. The initialized RTMLib pose tracker object
    - keypoints: array of shape K, L, M with K the number of detected persons,
    L the number of detected keypoints, M their 2D coordinates
    - scores: array of shape K, L with K the number of detected persons,
    L the confidence of detected keypoints

    OUTPUT:
    - sorted_keypoints: array with reordered persons
    - sorted_scores: array with reordered scores
    '''
    
    try:
        desired_size = max(pose_tracker.track_ids_last_frame)+1
        sorted_keypoints = np.full((desired_size, keypoints.shape[1], 2), np.nan)
        sorted_keypoints[pose_tracker.track_ids_last_frame] = keypoints[:len(pose_tracker.track_ids_last_frame), :, :]
        sorted_scores = np.full((desired_size, scores.shape[1]), np.nan)
        sorted_scores[pose_tracker.track_ids_last_frame] = scores[:len(pose_tracker.track_ids_last_frame), :]
    except:
        sorted_keypoints, sorted_scores = keypoints, scores

    return sorted_keypoints, sorted_scores


def sort_people_deepsort(keypoints, scores, deepsort_tracker, frame, frame_count):
    '''
    Associate persons across frames (DeepSort method)

    INPUTS:
    - keypoints: array of shape K, L, M with K the number of detected persons,
    L the number of detected keypoints, M their 2D coordinates
    - scores: array of shape K, L with K the number of detected persons,
    L the confidence of detected keypoints
    - deepsort_tracker: The initialized DeepSort tracker object
    - frame: np.array. The current image opened with cv2.imread

    OUTPUT:
    - sorted_keypoints: array with reordered persons
    - sorted_scores: array with reordered scores
    '''

    try:
        # Compute bboxes from keypoints and create detections (bboxes, scores, class_ids)
        bboxes_ltwh = bbox_ltwh_compute(keypoints, padding=20)
        bbox_scores = np.mean(scores, axis=1)
        class_ids = np.array(['person']*len(bboxes_ltwh))
        detections = list(zip(bboxes_ltwh, bbox_scores, class_ids))

        # Estimates the tracks and retrieve indexes of the original detections
        det_ids = [i for i in range(len(detections))]
        tracks = deepsort_tracker.update_tracks(detections, frame=frame, others=det_ids)
        track_ids_frame, orig_det_ids = [], []
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_ids_frame.append(int(track.track_id)-1)       # ID of people
            orig_det_ids.append(track.get_det_supplementary())  # ID of detections

        # Correspondence between person IDs and original detection IDs
        desired_size = max(track_ids_frame) + 1
        sorted_keypoints = np.full((desired_size, keypoints.shape[1], 2), np.nan)
        sorted_scores = np.full((desired_size, scores.shape[1]), np.nan)
        for i,v in enumerate(track_ids_frame):
            if orig_det_ids[i] is not None:    
                sorted_keypoints[v] = keypoints[orig_det_ids[i]]
                sorted_scores[v] = scores[orig_det_ids[i]]

    except Exception as e:
        sorted_keypoints, sorted_scores = keypoints, scores
        if frame_count > deepsort_tracker.tracker.n_init:
            logging.warning(f"Tracking error: {e}. Sorting persons with DeepSort method failed for this frame.")

    return sorted_keypoints, sorted_scores


def bbox_ltwh_compute(keypoints, padding=0):
    '''
    Compute bounding boxes in (x_min, y_min, width, height) format
    Optionally add padding to the bounding boxes 
    as a percentage of the bounding box size (+padding% horizontally, +padding/2% vertically)

    INPUTS:
    - keypoints: array of shape K, L, M with K the number of detected persons,
                    L the number of detected keypoints, M their 2D coordinates
    - padding: int. The padding to add to the bounding boxes, in perceptage
    '''

    x_coords = keypoints[:, :, 0]
    y_coords = keypoints[:, :, 1]

    x_min, x_max = np.min(x_coords, axis=1), np.max(x_coords, axis=1)
    y_min, y_max = np.min(y_coords, axis=1), np.max(y_coords, axis=1)

    if padding > 0:
        width = x_max - x_min
        height = y_max - y_min
        x_min = x_min - width*padding/100
        y_min = y_min - height/2*padding/100
        width = width + 2*width*padding/100
        height = height + height*padding/100

    bbox_ltwh = np.stack((x_min, y_min, width, height), axis=1)

    return bbox_ltwh


def bbox_xyxy_compute(frame_shape, keypoints, padding=0):
    '''
    Compute bounding boxes in (x_min, y_min, x_max, y_max) format
    Optionally add padding to the bounding boxes 
    as a percentage of the bounding box size (+padding% horizontally, +padding/2% vertically)

    INPUTS:
    - frame_shape: tuple. The shape of the image (height, width, channels)
    - keypoints: array of shape K, L, M with K the number of detected persons,
                    L the number of detected keypoints, M their 2D coordinates
    - padding: int. The padding to add to the bounding boxes, in perceptage
    '''

    x_coords = keypoints[:, :, 0]
    y_coords = keypoints[:, :, 1]

    if not np.isnan(x_coords).all():
        x_min, x_max = np.nanmin(x_coords, axis=1), np.nanmax(x_coords, axis=1)
        y_min, y_max = np.nanmin(y_coords, axis=1), np.nanmax(y_coords, axis=1)

        width = x_max - x_min
        height = y_max - y_min
        x_min = np.clip(x_min, 0, frame_shape[1])
        x_max = np.clip(x_max, 0, frame_shape[1])
        y_min = np.clip(y_min, 0, frame_shape[0])
        y_max = np.clip(y_max, 0, frame_shape[0])
    
        if padding > 0:
            x_min = x_min - width*padding/100
            y_min = y_min - height/2*padding/100
            x_max = x_max + width*padding/100
            y_max = y_max + height/2*padding/100

        bbox_xyxy = np.stack((x_min, y_min, x_max, y_max), axis=1)

    else:
        bbox_xyxy = np.array([[np.nan, np.nan, np.nan, np.nan]]*keypoints.shape[0])

    return bbox_xyxy


def draw_bounding_box(img, X, Y, colors=[(255, 0, 0), (0, 255, 0), (0, 0, 255)], fontSize=0.3, thickness=1):
    '''
    Draw bounding boxes and person ID around list of lists of X and Y coordinates.
    Bounding boxes have a different color for each person.
    
    INPUTS:
    - img: opencv image
    - X: list of list of x coordinates
    - Y: list of list of y coordinates
    - colors: list of colors to cycle through
    
    OUTPUT:
    - img: image with rectangles and person IDs
    '''
   
    color_cycle = it.cycle(colors)

    for i,(x,y) in enumerate(zip(X,Y)):
        color = next(color_cycle)
        if not np.isnan(x).all():
            x_min, y_min = np.nanmin(x).astype(int), np.nanmin(y).astype(int)
            x_max, y_max = np.nanmax(x).astype(int), np.nanmax(y).astype(int)
            if x_min < 0: x_min = 0
            if x_max > img.shape[1]: x_max = img.shape[1]
            if y_min < 0: y_min = 0
            if y_max > img.shape[0]: y_max = img.shape[0]

            # Draw rectangles
            cv2.rectangle(img, (x_min-25, y_min-25), (x_max+25, y_max+25), color, thickness) 
        
            # Write person ID
            cv2.putText(img, str(i), (x_min-30, y_min-30), cv2.FONT_HERSHEY_SIMPLEX, fontSize, color, 2, cv2.LINE_AA) 
    
    return img


def draw_skel(img, X, Y, skeleton_model):
    '''
    Draws keypoints and skeleton for each person.
    Skeletons have a different color for each person.

    INPUTS:
    - img: opencv image
    - X: list of list of x coordinates
    - Y: list of list of y coordinates
    - skeleton_model: Anytree node. Skeleton model (from skeletons.py)
    - colors: list of colors to cycle through
    
    OUTPUT:
    - img: image with keypoints and skeleton
    '''
    
    # Get (unique) pairs between which to draw a line
    id_pairs, name_pairs = [], []
    for data_i in PreOrderIter(skeleton_model.root, filter_=lambda node: node.is_leaf):
        node_branch_ids = [node_i.id for node_i in data_i.path]
        node_branch_names = [node_i.name for node_i in data_i.path]
        id_pairs += [[node_branch_ids[i],node_branch_ids[i+1]] for i in range(len(node_branch_ids)-1)]
        name_pairs += [[node_branch_names[i],node_branch_names[i+1]] for i in range(len(node_branch_names)-1)]
    node_pairs = {tuple(name_pair): id_pair for (name_pair,id_pair) in zip(name_pairs,id_pairs)}

    
    # Draw lines
    for (x,y) in zip(X,Y):
        if not np.isnan(x).all():
            for names, ids in node_pairs.items():
                if not None in ids and not (np.isnan(x[ids[0]]) or np.isnan(y[ids[0]]) or np.isnan(x[ids[1]]) or np.isnan(y[ids[1]])):
                    if any(n.startswith('R') for n in names) and not any(n.startswith('L') for n in names):
                        c = (255,128,0)
                    elif any(n.startswith('L') for n in names) and not any(n.startswith('R') for n in names):
                        c = (0,255,0)
                    else:
                        c = (51, 153, 255)
                    cv2.line(img, (int(x[ids[0]]), int(y[ids[0]])), (int(x[ids[1]]), int(y[ids[1]])), c, thickness)

    return img


def draw_keypts(img, X, Y, scores, cmap_str='RdYlGn'):
    '''
    Draws keypoints and skeleton for each person.
    Keypoints' colors depend on their score.

    INPUTS:
    - img: opencv image
    - X: list of list of x coordinates
    - Y: list of list of y coordinates
    - scores: list of list of scores
    - cmap_str: colormap name
    
    OUTPUT:
    - img: image with keypoints and skeleton
    '''
    
    scores = np.where(np.isnan(scores), 0, scores)
    # scores = (scores - 0.4) / (1-0.4) # to get a red color for scores lower than 0.4
    scores = np.where(scores>0.99, 0.99, scores)
    scores = np.where(scores<0, 0, scores)
    
    cmap = plt.get_cmap(cmap_str)
    try:
        for (x,y,s) in zip(X,Y,scores):
            c_k = np.array(cmap(s))[:,:-1]*255
            [cv2.circle(img, (int(x[i]), int(y[i])), thickness+4, c_k[i][::-1], -1)
                for i in range(len(x))
                if not (np.isnan(x[i]) or np.isnan(y[i]))]
    except:
        pass

    return img


def calculate_display_size(W, H, screen_width, screen_height, margin=100):
    '''
    Calculate the optimal display size for the image
    
    INPUTS:
        W, H: Original image dimensions
        screen_width, screen_height: Screen dimensions
        margin: Margin to leave around the window (pixels)
    
    OUTPUTS:
        tuple: (display_width, display_height)
    '''
    
    # If image fits within screen, use original size
    if W <= screen_width - margin and H <= screen_height - margin:
        return W, H
    
    # Calculate scaling factor to fit within screen while maintaining aspect ratio
    width_ratio = (screen_width - margin) / W
    height_ratio = (screen_height - margin) / H
    scale_factor = min(width_ratio, height_ratio)
    
    # Calculate new dimensions
    new_width = int(W * scale_factor)
    new_height = int(H * scale_factor)
    
    return new_width, new_height


def _import_qt():
    try:
        from PySide6.QtWidgets import QMessageBox, QApplication
        from PySide6.QtCore import Qt
        return QMessageBox, QApplication, Qt
    except Exception as e:
        raise RuntimeError(
            "Qt GUI dependencies are unavailable in this environment. "
            "Install system OpenGL/EGL libraries or run in a desktop environment."
        ) from e


def get_screen_size():
    '''
    Get the screen dimensions

    INPUTS:
    - None

    OUTPUTS:
    - tuple of int: (screen_width, screen_height)
    '''

    _, QApplication, _ = _import_qt()
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    screen = app.primaryScreen()
    screen_width, screen_height = screen.size().width(), screen.size().height()
    
    return screen_width, screen_height


def set_always_on_top(fig):
    '''
    Set a matplotlib figure window to be always on top.
    Works with Tkinter and Qt backends (PySide6, PyQt5, PySide2).
    
    INPUTS:
    - fig: matplotlib figure object
    '''

    try:
        # Tk backend
        fig.canvas.manager.window.wm_attributes("-topmost", True)
    except AttributeError:
        # Qt backend
        try:
            try:
                from PySide6.QtCore import Qt
                hint = Qt.WindowType.WindowStaysOnTopHint
            except ImportError:
                try:
                    from PyQt5.QtCore import Qt
                except ImportError:
                    from PySide2.QtCore import Qt
                hint = Qt.WindowStaysOnTopHint
            window = fig.canvas.manager.window
            window.setWindowFlags(window.windowFlags() | hint)
            window.show()
        except (ImportError, AttributeError):
            pass


def show_qt_message_box(title, message, question=False, parent=None):

    QMessageBox, QApplication, Qt = _import_qt()

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    
    msg_box = QMessageBox(parent)
    msg_box.setWindowTitle(title)
    msg_box.setText(message)
    msg_box.setWindowFlags(msg_box.windowFlags() | Qt.WindowStaysOnTopHint)
    msg_box.setIcon(QMessageBox.Icon.NoIcon)
    if question:
        msg_box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg_box.setDefaultButton(QMessageBox.StandardButton.Yes)
        result = msg_box.exec()
        return result == QMessageBox.StandardButton.Yes
    else:
        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
        msg_box.exec()
        return True


