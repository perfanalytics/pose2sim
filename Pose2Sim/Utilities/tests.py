#! /usr/bin/env python
# -*- coding: utf-8 -*-


'''
    ########################################
    ## Pose2Sim tests                     ##
    ########################################
    
    SINGLE-PERSON, MULTI-PERSON, BATCH PROCESSING:
        - calibration
        - pose estimation
        - synchronization
        - person association
        - triangulation
        - filtering
        - marker augmentation
        - opensim scaling and inverse kinematics
        - run all

    Display of images and plots deactivated for testing purposes. Synchronization deactivated in multi_person mode.
    Testing single person, multi person, and batch processing.
    Testing stage by stage or all at once (runAll).
    Testing openvino backend and cpu device in lightweight and balanced modes, automatic backend and device selection with body pose model in RTMO mode.
    Testing overwritting pose or not.
    Testing with det_frequency
    Testing automatic and manual participant height estimation, frame_rate detection.
    Testing det_frequency 1 and 10.
    Testing synchronization with all markers or only ['RWrist'].
    Testing with and without marker augmentation.
    
    N.B.: Calibration from scene dimensions is not tested, as it requires the 
    user to click points on the image. 
    Not all possible configuration parameters are extensively tested.
    
    Usage: 
    tests_pose2sim
        OR
    cd Pose2Sim/Utilities
    python tests.py
        OR
    from Pose2Sim.Utilities.tests import TestWorkflow; TestWorkflow.test_workflow(mock_input='no')
'''

## INIT
import os
import sys
import rtoml
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch
import unittest

from Pose2Sim import Pose2Sim


## AUTHORSHIP INFORMATION
__author__ = "David Pagnon"
__copyright__ = "Copyright 2021, Pose2Sim"
__credits__ = ["David Pagnon"]
__license__ = "BSD 3-Clause License"
__version__ = version('pose2sim')
__maintainer__ = "David Pagnon"
__email__ = "contact@david-pagnon.com"
__status__ = "Development"


class TestTRCUtilities(unittest.TestCase):
    def test_trc_metadata(self):
        import tempfile
        from Pose2Sim.Utilities.trc_combine import combine_trc_headerdata, trc_from_header_data
        from Pose2Sim.Utilities.trc_desample import trc_desample_func

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = [root / 'left.trc', root / 'right.trc']
            for path, marker in zip(inputs, ['hand_left', 'hand_right']):
                path.write_text(
                    'PathFileType\t4\t(X/Y/Z)\ttest.trc\n'
                    'DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n'
                    '100\t100\t5\t1\tm\t100\t1\t5\n'
                    f'Frame#\tTime\t{marker}\t\t\n'
                    '\t\tX1\tY1\tZ1\t\n'
                    + ''.join(f'{i+1}\t{i/100}\t{i}\t2\t3\n' for i in range(5)))

            combined = root / 'combined.trc'
            header, data = combine_trc_headerdata(*inputs)
            trc_from_header_data(header, data, str(combined))
            with self.subTest(stage='combine'):
                labels = combined.read_text().splitlines()[3].split('\t')[2::3]
                self.assertEqual(labels, ['hand_left', 'hand_right'])

            with self.subTest(stage='downsample'):
                trc_desample_func(str(inputs[0]), 50)
                lines = (root / 'left_50fps.trc').read_text().splitlines()
                self.assertEqual(lines[2], '50\t100\t3\t1\tm\t100\t1\t5')
                rows = [line.split('\t') for line in lines[5:]]
                self.assertTrue(all(len(row) == 5 for row in rows))
                self.assertEqual([int(row[0]) for row in rows], [1, 2, 3])
                self.assertEqual([float(row[1]) for row in rows], [0., 0.02, 0.04])
                self.assertEqual([float(row[2]) for row in rows], [0., 2., 4.])

            with self.subTest(stage='uppercase extension'):
                source = root / 'trial.TRC'
                original = inputs[0].read_bytes()
                source.write_bytes(original)
                trc_desample_func(str(source), 50)
                self.assertEqual(source.read_bytes(), original)
                self.assertTrue((root / 'trial_50fps.trc').is_file())

            with self.subTest(stage='non-integral stride'):
                with self.assertRaises(ValueError):
                    trc_desample_func(str(inputs[0]), 30)
                self.assertFalse((root / 'left_30fps.trc').exists())


## FUNCTIONS
class TestWorkflow(unittest.TestCase):
    @patch('builtins.input', return_value='no')  # Mock input() to return 'no'
    def test_workflow(self, mock_input):
        '''
        SINGLE-PERSON, MULTI-PERSON, BATCH PROCESSING:
                - calibration
                - pose estimation
                - synchronization
                - person association
                - triangulation
                - filtering
                - marker augmentation
                - opensim scaling and inverse kinematics
                - run all

            Display of images and plots deactivated for testing purposes. Synchronization deactivated in multi_person mode.
            Testing single person, multi person, and batch processing.
            Testing stage by stage or all at once (runAll).
            Testing openvino backend and cpu device in lightweight and balanced modes, automatic backend and device selection with body pose model in RTMO mode.
            Testing overwritting pose or not.
            Testing with det_frequency
            Testing automatic and manual participant height estimation, frame_rate detection.
            Testing det_frequency 1 and 10.
            Testing synchronization with all markers or only ['RWrist'].
            Testing with and without marker augmentation.
            Testing filtering trc files or IK mot files.
            
            N.B.: Calibration from scene dimensions is not tested, as it requires the 
            user to click points on the image. 
            Not all possible configuration parameters are extensively tested.
            
            Usage: 
            cd Pose2Sim/Utilities
            python tests.py
                OR
            from Pose2Sim.Utilities.tests import TestWorkflow; TestWorkflow.test_workflow(mock_input='no')
            '''

        root_dir = Path(__file__).resolve().parent
        os.chdir(root_dir)

        ###################
        # SINGLE-PERSON   #
        ###################

        # 1. Run step by step
        # lightweight, openvino, cpu
        project_dir = root_dir.parent / 'Demo_SinglePerson'
        os.chdir(project_dir)
        config_dict = rtoml.load(Path(project_dir) / 'Config.toml')
        config_dict.get("project").update({"project_dir":project_dir})
        config_dict.get("pose").update({"mode":'lightweight'})
        config_dict.get("pose").update({"display_detection":False})
        config_dict.get("pose").update({"run_pose_editor":False})
        config_dict.get("pose").update({"backend":'openvino'})
        config_dict.get("pose").update({"device":'cpu'})
        config_dict.get("synchronization").update({"synchronization_gui":False})
        config_dict.get("synchronization").update({"display_sync_plots":False})
        config_dict.get("synchronization").update({"save_sync_plots":False})
        config_dict.get("filtering").update({"display_figures":False})
        config_dict.get("filtering").update({"save_filt_plots":False})
        config_dict.get("filtering").get('butterworth').update({"cut_off_frequency":10})
        config_dict.get('kinematics').update({'filter_ik':True})
        config_dict.get('kinematics').update({'ik_filter_type':'acc_minimizing'})
        config_dict.get("filtering").get('acc_minimizing').update({"cut_off_frequency":5})
        Pose2Sim.calibration(config_dict)
        Pose2Sim.poseEstimation(config_dict)
        Pose2Sim.synchronization(config_dict)
        Pose2Sim.personAssociation(config_dict)
        Pose2Sim.triangulation(config_dict)
        Pose2Sim.filtering(config_dict)
        Pose2Sim.markerAugmentation(config_dict)
        Pose2Sim.kinematics(config_dict)


        # 2. Run all in one go
        # overwrite pose, lower_body, no parallel pose estimation
        config_dict.get("project").update({"participant_height":1.7})
        config_dict.get("project").update({"frame_rate":60})
        config_dict.get("pose").update({"det_frequency":10})
        config_dict.get("pose").update({"pose_model":'lower_body'})
        config_dict.get("pose").update({"mode":'balanced'})
        config_dict.get("pose").update({"parallel_workers_pose":2})
        config_dict.get("pose").update({"overwrite_pose":True})
        config_dict.get("pose").update({"save_video":'none'})
        config_dict.get('synchronization').update({'keypoints_to_consider':['RWrist']})
        config_dict.get('kinematics').update({'use_simple_model':True})
        config_dict.get('kinematics').update({'make_bvh':False})
        Pose2Sim.runAll(config_dict)
        

        ####################
        # MULTI-PERSON     #
        ####################
        
        # 1. Run step by step
        # multi-person, ViTPose
        project_dir = root_dir.parent / 'Demo_MultiPerson'
        os.chdir(project_dir)
        config_dict = rtoml.load(Path(project_dir) / 'Config.toml')
        config_dict.get("project").update({"project_dir":project_dir})
        config_dict.get("pose").update({"device":'cpu'})
        config_dict.get("pose").update({"backend":'onnxruntime'})
        config_dict.get("pose").update({"pose_model":'Body'})
        config_dict.get("pose").update({"mode":"""{'det_class':'YOLOX',
                                            'det_model':'https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx',
                                            'det_input_size':[640, 640],
                                            'pose_class':'ViTPose',
                                            'pose_model':'https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/coco_25/vitpose-s-coco_25.onnx',
                                            'pose_input_size':[192,256]}"""})
        # # body model with RTMO
        # config_dict.get("pose").update({"mode":"""{'pose_class':'RTMO',
        #                                         'pose_model':'https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.onnx', 
        #                                         'pose_input_size':[640, 640]}"""})
        config_dict.get("pose").update({"display_detection":False})
        config_dict.get("pose").update({"run_pose_editor":False})
        config_dict.get("pose").update({"save_video":'none'})
        config_dict.get("synchronization").update({"synchronization_gui":False})
        config_dict.get("synchronization").update({"display_sync_plots":False})
        config_dict.get("synchronization").update({"save_sync_plots":False})
        config_dict.get("filtering").update({"filter_ik":True})
        config_dict.get("filtering").update({"display_figures":False})
        config_dict.get("filtering").update({"save_filt_plots":False})
        config_dict.get('kinematics').update({'use_simple_model':True})
        config_dict.get('kinematics').update({'make_bvh':False})
        Pose2Sim.calibration(config_dict)
        Pose2Sim.poseEstimation(config_dict)
        # Pose2Sim.synchronization(config_dict) # No test for synchronization for multi-person
        Pose2Sim.personAssociation(config_dict)
        Pose2Sim.triangulation(config_dict)
        # Pose2Sim.markerAugmentation(config_dict) # Marker augmentation requires markers that are not provided by RTMO: ['RHeel', 'RBigToe', 'RSmallToe', 'LSmallToe', 'LHeel', 'LBigToe']
        Pose2Sim.kinematics(config_dict)
        Pose2Sim.filtering(config_dict) # on IK mot files instead of trc files

        # 2. Run all in one go
        # No filtering, no marker augmentation
        # config_dict.get("pose").update({"tracking_mode":'deepsort'})
        # config_dict.get("pose").update({"deepsort_params":"""{'max_age':30, 'n_init':3, 'nms_max_overlap':0.8, 'max_cosine_distance':0.3, 'nn_budget':200, 'max_iou_distance':0.8, 'embedder':None}"""})
        config_dict.get('kinematics').update({'use_simple_model':True})
        Pose2Sim.runAll(config_dict, do_synchronization=False, do_markerAugmentation=False, do_filtering=False)


        ####################
        # BATCH PROCESSING #
        ####################

        project_dir = '../Demo_Batch'
        os.chdir(project_dir)
        Pose2Sim.runAll(do_synchronization=False, do_filtering=False, do_kinematics=False)


def main():
    '''
    Entry point for running Pose2Sim tests.
    Can be called from command line or as a console script.
    '''

    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout, buffer=False)
    result = runner.run(suite)
    sys.exit(not result.wasSuccessful())


if __name__ == '__main__':
    main()
