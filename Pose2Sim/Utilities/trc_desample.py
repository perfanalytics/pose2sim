#!/usr/bin/env python
# -*- coding: utf-8 -*-


'''
    ##################################################
    ## Undersample a trc file                       ##
    ##################################################
    
    Undersample a trc file
    
    Usage: 
    trc_desample -i input_trc_file -f <output_frequency>
    trc_desample -i input_trc_file -f <output_frequency> -o output_trc_file
    from Pose2Sim.Utilities import trc_desample; trc_desample.trc_desample_func(r'input_trc_file', output_frequency, r'output_trc_file')
'''


## INIT
import pandas as pd
import argparse
from pathlib import Path


## AUTHORSHIP INFORMATION
__author__ = "David Pagnon"
__copyright__ = "Copyright 2021, Pose2Sim"
__credits__ = ["David Pagnon"]
__license__ = "BSD 3-Clause License"
from importlib.metadata import version
__version__ = version('pose2sim')
__maintainer__ = "David Pagnon"
__email__ = "contact@david-pagnon.com"
__status__ = "Development"


## FUNCTIONS
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_file', required = True, help='trc input file')
    parser.add_argument('-f', '--output_frequency', required = True, help='positive output frequency that evenly divides the input rate')
    parser.add_argument('-o', '--output_file', required=False, help='trc desampled output file')
    args = vars(parser.parse_args())
    
    trc_desample_func(args)


def trc_desample_func(*args):
    '''
    Undersample a trc file

    Usage: 
    trc_desample -i input_trc_file -f <output_frequency>
    trc_desample -i input_trc_file -f <output_frequency> -o output_trc_file
    import trc_desample; trc_desample.trc_desample_func(r'input_trc_file', output_frequency, r'output_trc_file')
    '''
    
    try:
        trc_path = str(args[0]['input_file']) # invoked with argparse
        f_out = int(args[0]['output_frequency'])
        if args[0]['output_file'] == None:
            trc_desampled_path = trc_path.replace('.trc', f'_{f_out}fps.trc')
        else:
            trc_desampled_path = args[0]['output']
    except:
        trc_path = args[0] # invoked as a function
        f_out = int(args[1])
        trc_desampled_path = trc_path.replace('.trc', f'_{f_out}fps.trc')
    
    # A case-sensitive suffix replacement can leave e.g. trial.TRC pointing at the source.
    if Path(trc_desampled_path).resolve() == Path(trc_path).resolve():
        source = Path(trc_path)
        trc_desampled_path = source.with_name(f'{source.stem}_{f_out}fps.trc')

    # header
    with open(trc_path, 'r') as trc_file:
        header = [next(trc_file) for line in range(5)]
    params = dict(zip(header[1].strip().split('\t'), header[2].strip().split('\t')))
    f_in = float(params['DataRate'])
    if f_in <= 0 or f_out <= 0 or f_in % f_out != 0:
        raise ValueError('The output frequency must be positive and divide the input rate evenly.')

    # Use the marker count, since a trailing tab on the XYZ header can add a spurious column.
    ncols = 2 + 3 * int(params['NumMarkers'])
    Q = pd.read_csv(trc_path, sep='\t', skiprows=5, header=None, usecols=range(ncols))
    Q = Q.iloc[::int(f_in / f_out)].copy()
    first_frame = int(Q.iloc[0, 0])
    Q.iloc[:, 0] = range(first_frame, first_frame + len(Q))

    # Keep the source camera rate and original recording metadata.
    params['DataRate'] = str(f_out)
    params['NumFrames'] = str(len(Q))
    header[2] = '\t'.join(params.values()) + '\n'

    # write trc
    with open(trc_desampled_path, 'w') as trc_o:
        [trc_o.write(line) for line in header]
        Q.to_csv(trc_o, sep='\t', index=False, header=None, lineterminator='\n')

    print(f"trc file desampled at {f_out} fps: {trc_desampled_path}")
    

if __name__ == '__main__':
    main()