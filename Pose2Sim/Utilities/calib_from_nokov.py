#!/usr/bin/env python
# -*- coding: utf-8 -*-

'''
Convert a NOKOV XINGYING .cal file to Calib_nokov.toml, in meters.

Usage:
    calib_from_nokov -i setup.cal
    python calib_from_nokov.py -i setup.cal -o output --opencv --easymocap --text

Requires numpy, scipy, opencv-python and rtoml. Encrypted files also require
cryptography. Camera names follow the order in the NOKOV file.
'''

import argparse
from pathlib import Path

import cv2
import numpy as np
import rtoml
from scipy.spatial.transform import Rotation


__author__ = "Mohamed Nkaies"
__license__ = "BSD 3-Clause License"


def read_nokov_text(cal_path):
    '''Read a plain-text export or an encrypted XINGYING calibration.'''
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
    return (decoder.update(data) + decoder.finalize()).rstrip(b'\0').decode('utf-8-sig')


def read_nokov_cameras(text):
    '''Return cameras in acquisition order, with world-to-camera extrinsics in meters.'''
    sections = {}
    section = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('['):
            section = line[1:-1] if line.endswith(']') else None
            if section in ('Camera', 'Width', 'Height', 'InExKK'):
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

    cameras = {}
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
        name = f'cam_{i}'
        cameras[name] = dict(name=name, size=[w, h],
                             matrix=[[f/dx, 0., cx], [0., f/dy, cy], [0., 0., 1.]],
                             distortions=[k1*f**2, k2*f**4, p1*f, p2*f],
                             rotation=rotation.as_rotvec().tolist(),
                             translation=translation.tolist(), fisheye=False)
    return cameras


def write_nokov_yaml(output, cameras, kind):
    '''Write combined OpenCV or split EasyMocap calibration parameters.'''
    storage = cv2.FileStorage(str(output), cv2.FILE_STORAGE_WRITE)
    if not storage.isOpened():
        raise OSError(f'Cannot write {output}.')
    try:
        storage.write('names', list(cameras))
        if kind == 'opencv':
            storage.write('num_cameras', len(cameras))
        for i, (name, cam) in enumerate(cameras.items(), 1):
            suffix = i if kind == 'opencv' else name
            if kind in ('opencv', 'intri'):
                storage.write(f'K_{suffix}', np.array(cam['matrix']))
                storage.write(f'dist_{suffix}', np.array([cam['distortions'] + [0.]]))
            if kind in ('opencv', 'extri'):
                rvec = np.array(cam['rotation']).reshape(3, 1)
                matrix = cv2.Rodrigues(rvec)[0]
                # EasyMocap uses R for the Rodrigues vector and Rot for the matrix.
                storage.write(f'R_{suffix}', matrix if kind == 'opencv' else rvec)
                storage.write(f'Rot_{suffix}', rvec if kind == 'opencv' else matrix)
                storage.write(f'T_{suffix}', np.array(cam['translation']).reshape(3, 1))
    finally:
        storage.release()


def calib_from_nokov_func(input_file, output_dir=None, opencv=False, easymocap=False, text=False):
    '''Write Calib_nokov.toml and the selected additional formats.'''
    input_file = Path(input_file)
    folder = Path(output_dir) if output_dir else input_file.parent
    if input_file.suffix.lower() not in ('.cal', '.txt'):
        raise ValueError('Expected a NOKOV .cal file or a plain-text .txt export.')
    source = read_nokov_text(input_file)
    cameras = read_nokov_cameras(source)
    folder.mkdir(parents=True, exist_ok=True)
    toml_path = folder / 'Calib_nokov.toml'
    calibration = dict(cameras, metadata=dict(adjusted=False, error=0.0))
    with toml_path.open('w', encoding='utf-8') as stream:
        rtoml.dump(calibration, stream)
    if opencv:
        write_nokov_yaml(folder / 'Calib.yaml', cameras, 'opencv')
    if easymocap:
        write_nokov_yaml(folder / 'intri.yml', cameras, 'intri')
        write_nokov_yaml(folder / 'extri.yml', cameras, 'extri')
    text_path = folder / 'setup.txt'
    if text and input_file.resolve() != text_path.resolve():
        text_path.write_bytes(source.encode('utf-8'))
    return toml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--input_file', required=True, help='NOKOV .cal or plain-text export')
    parser.add_argument('-o', '--output_dir', help='Output directory (default: input directory)')
    parser.add_argument('--opencv', action='store_true', help='Also write Calib.yaml')
    parser.add_argument('--easymocap', action='store_true', help='Also write intri.yml and extri.yml')
    parser.add_argument('--text', action='store_true', help='Also write the decoded setup.txt')
    print(f'Calibration file generated at {calib_from_nokov_func(**vars(parser.parse_args()))}')


if __name__ == '__main__':
    main()
