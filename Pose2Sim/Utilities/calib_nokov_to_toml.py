#!/usr/bin/env python
# -*- coding: utf-8 -*-


'''
    ##################################################
    ## NOKOV CALIBRATION TO TOML CALIBRATION        ##
    ##################################################
    
    Convert a NOKOV XINGYING .cal calibration file 
    to an OpenCV .toml calibration file, in meters.
    You can also write the calibration in OpenCV .yaml format, EasyMocap .yml format, or the decoded setup.txt.

    Usage: 
        from Pose2Sim.Utilities import calib_nokov_to_toml; calib_nokov_to_toml.calib_nokov_to_toml_func(r'<input_cal_file>')
        OR calib_nokov_to_toml -i input_cal_file
        OR calib_nokov_to_toml -i input_cal_file -o output_dir --opencv --easymocap --text

    N.B.: First install cryptography: `uv pip install cryptography`
'''


## INIT
import argparse
import rtoml
import cv2
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation


## AUTHORSHIP INFORMATION
__author__ = ["Mohamed Nkaies", "David Pagnon"]
__copyright__ = "Copyright 2024, Mohamed Nkaies"
__credits__ = ["Mohamed Nkaies"]
__license__ = "BSD 3-Clause License"
from importlib.metadata import version
__version__ = version('pose2sim')
__maintainer__ = "David Pagnon"
__status__ = "Development"


## FUNCTIONS
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_file', required = True, help='NOKOV .cal or plain-text export')
    parser.add_argument('-o', '--output_dir', required = False, help='Output directory (default: input directory)')
    parser.add_argument('--opencv', action = 'store_true', help='Also write Calib.yaml')
    parser.add_argument('--easymocap', action = 'store_true', help='Also write intri.yml and extri.yml')
    parser.add_argument('--text', action = 'store_true', help='Also write the decoded setup.txt')
    args = vars(parser.parse_args())
    
    calib_nokov_to_toml_func(**args)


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


def write_nokov_yaml(output, C, D, K, R, T, kind):
    '''
    Write combined OpenCV or split EasyMocap calibration parameters.
    kind: 'opencv' (intrinsics + extrinsics), 'intri' or 'extri' (EasyMocap).
    '''
    
    storage = cv2.FileStorage(str(output), cv2.FILE_STORAGE_WRITE)
    if not storage.isOpened():
        raise OSError(f'Cannot write {output}.')
    try:
        storage.write('names', list(C))
        if kind == 'opencv':
            storage.write('num_cameras', len(C))
        for i, name in enumerate(C, 1):
            suffix = i if kind == 'opencv' else name
            if kind in ('opencv', 'intri'):
                storage.write(f'K_{suffix}', np.array(K[i-1]))
                storage.write(f'dist_{suffix}', np.append(D[i-1], 0.).reshape(1, 5))
            if kind in ('opencv', 'extri'):
                rvec = np.array(R[i-1]).reshape(3, 1)
                matrix = cv2.Rodrigues(rvec)[0]
                # EasyMocap uses R for the Rodrigues vector and Rot for the matrix.
                storage.write(f'R_{suffix}', matrix if kind == 'opencv' else rvec)
                storage.write(f'Rot_{suffix}', rvec if kind == 'opencv' else matrix)
                storage.write(f'T_{suffix}', np.array(T[i-1]).reshape(3, 1))
    finally:
        storage.release()


def calib_nokov_to_toml_func(input_file, output_dir=None, opencv=False, easymocap=False, text=False):
    '''
    Write Calib_nokov.toml and the selected additional formats.

    Usage: 
        import calib_nokov_to_toml; calib_nokov_to_toml.calib_nokov_to_toml_func(r'<input_cal_file>')
        OR calib_nokov_to_toml -i input_cal_file
        OR calib_nokov_to_toml -i input_cal_file -o output_dir --opencv --easymocap --text
    '''
    
    input_file = Path(input_file)
    folder = Path(output_dir) if output_dir else input_file.parent
    if input_file.suffix.lower() not in ('.cal', '.txt'):
        raise ValueError('Expected a NOKOV .cal file or a plain-text .txt export.')

    # Decode once, then parse the decoded text
    cal_text = read_nokov_text(input_file)
    ret, C, S, D, K, R, T = calib_nokov_fun(cal_text)

    folder.mkdir(parents=True, exist_ok=True)
    toml_path = folder / 'Calib_nokov.toml'
    cameras = {name: dict(name=name, size=S[i], matrix=K[i].tolist(),
                          distortions=D[i].tolist(), rotation=R[i].tolist(),
                          translation=T[i].tolist(), fisheye=False)
               for i, name in enumerate(C)}
    calibration = dict(cameras, metadata=dict(adjusted=False, error=0.0))
    with toml_path.open('w', encoding='utf-8') as stream:
        rtoml.dump(calibration, stream)
    if opencv:
        write_nokov_yaml(folder / 'Calib.yaml', C, D, K, R, T, 'opencv')
    if easymocap:
        write_nokov_yaml(folder / 'intri.yml', C, D, K, R, T, 'intri')
        write_nokov_yaml(folder / 'extri.yml', C, D, K, R, T, 'extri')
    text_path = folder / 'setup.txt'
    if text and input_file.resolve() != text_path.resolve():
        text_path.write_text(cal_text, encoding='utf-8')

    print(f'Calibration file generated at {toml_path}.\n')


if __name__ == '__main__':
    main()