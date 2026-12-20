# Visit the website!

Please visit the website! (after leaving a **⭐star⭐**! 😇)

[https://perfanalytics.github.io/pose2sim](https://perfanalytics.github.io/pose2sim/)


<br>

---

<br>

[![Continuous integration](https://github.com/perfanalytics/pose2sim/actions/workflows/continuous-integration.yml/badge.svg?branch=main)](https://github.com/perfanalytics/pose2sim/actions/workflows/continuous-integration.yml)
[![PyPI version](https://badge.fury.io/py/Pose2Sim.svg)](https://badge.fury.io/py/Pose2Sim) \
[![Downloads](https://static.pepy.tech/badge/pose2sim)](https://pepy.tech/project/pose2sim)
[![Stars](https://img.shields.io/github/stars/perfanalytics/pose2sim)](https://github.com/perfanalytics/pose2sim/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/perfanalytics/pose2sim)](https://GitHub.com/perfanalytics/pose2sim/forks)
[![GitHub issues](https://img.shields.io/github/issues/perfanalytics/pose2sim)](https://github.com/perfanalytics/pose2sim/issues)
[![GitHub issues-closed](https://img.shields.io/github/issues-closed/perfanalytics/pose2sim)](https://GitHub.com/perfanalytics/pose2sim/issues?q=is%3Aissue+is%3Aclosed)
\
[![status](https://joss.theoj.org/papers/a31cb207a180f7ac9838d049e3a0de26/status.svg)](https://joss.theoj.org/papers/a31cb207a180f7ac9838d049e3a0de26)
[![DOI](https://zenodo.org/badge/501642916.svg)](https://zenodo.org/doi/10.5281/zenodo.10658947)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
\
[![Discord](https://img.shields.io/discord/1183750225471492206?logo=Discord&label=Discord%20community)](https://discord.com/invite/4mXUdSFjmt)
[![Sponsor](https://img.shields.io/static/v1?label=Sponsor&message=%E2%9D%A4&logo=GitHub&color=%23fe8e86)](https://github.com/sponsors/davidpagnon)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/perfanalytics/pose2sim)


# Pose2Sim

https://github.com/user-attachments/assets/51a9c5a1-a168-4747-9f99-b0670927df95

**`Pose2Sim` is a collaborative 3D markerless motion capture tool for human and animal movement, made for clinicians, researchers, 3D animators, and sports coaches alike.**

**Pose2Sim** is free and open-source, requiring low-cost hardware while achieving research-grade accuracy and robust performance. It offers extensive control over clearly documented parameters. It also respects data privacy and GDPR rules by running locally. Any combination of phones, webcams, or consumer cameras can be used with fully clothed subjects, making it particularly adapted to the sports field, the doctor's office, or for outdoor 3D animation capture. It is continuously improved through community contributions.

<br>

<img src="Content/Pose2Sim_workflow.jpg" width="760">

<br>

> [!TIP]
> For real-time analysis with a single camera, please consider **[Sports2D](https://github.com/davidpagnon/Sports2D)** (note that the motion must lie in the sagittal or frontal plane). 

> [!NOTE]
> **Features:**
> 
> - 🎯 Research-Grade Accuracy (2-6° joint angle error, validated by peer-reviewed studies)
> - 📹 Any Cameras (phones, webcams, GoPros...)
> - 👥 Multi-Person Support  (track multiple people simultaneously)
> - 🤸 Full 3D kinematics (complete OpenSim skeletal analysis with joint angles)
> 
> **Use cases:**
> 
> - 🏀 Sports Analysis (field-based 3D motion capture)
> - 🏥 Clinical Assessment (gait analysis in doctor's office)
> - 🎭 Animation (outdoor 3D capture with fully clothed subjects)
> - 🔬 Research (biomechanics studies with multiple participants)
> 
>  --> **See [Validation studies here](https://perfanalytics.github.io/pose2sim/#validation-studies)**


> [!NOTE]
> *Fun fact:* Pose2Sim stands for "OpenPose to OpenSim", as it originally used *OpenPose* inputs (2D keypoints coordinates) and led to an OpenSim result (full-body 3D joint angles). Pose estimation is now performed with more recent models from [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose), and custom models (from [DeepLabCut](https://www.mackenziemathislab.org/deeplabcut), for example) can also be used.

<br>

> [!IMPORTANT]
> This project is completely free and open-source: it you like it and find it useful, please consider supporting it!\
> You can help make it more visible and sustainable by ⭐ [Giving us a star](https://github.com/perfanalytics/pose2sim) ⭐ or ❤️ [Becoming a sponsor](https://github.com/sponsors/davidpagnon). ❤️

> [!IMPORTANT]
> If you want to contribute to Sports2D or Pose2Sim, please see [How to contribute](#how-to-contribute-and-to-do-list) or join the Discord community! [![Discord](https://img.shields.io/discord/1183750225471492206?logo=Discord&label=Discord%20community)](https://discord.com/invite/4mXUdSFjmt)

<!-- GitHub Star Button -->
<!-- 
<a class="github-button" href="https://github.com/perfanalytics/pose2sim" data-color-scheme="no-preference: light; light: light; dark: dark;" data-icon="octicon-star" data-show-count="true" aria-label="Star perfanalytics/pose2sim on GitHub">Star</a>
<script async defer src="https://buttons.github.io/buttons.js"></script>
-->

</br>

# Contents
1. [Installation and Demonstration](#installation-and-demonstration)
   1. [Installation](#installation)
   2. [Demonstration Part-1: End to end video to 3D joint angle computation](#demonstration-part-1-end-to-end-video-to-3d-joint-angle-computation)
   3. [Demonstration Part-2: Visualize your results with OpenSim or Blender](#demonstration-part-2-visualize-your-results-with-opensim-or-blender)
   4. [Demonstration Part-3: Try multi-person and batch analyses](#demonstration-part-3-try-multi-person-and-batch-analyses)
   5. [Demonstration Part-4: Go further](#demonstration-part-4-go-further)
   6. [Too slow for you?](#too-slow-for-you)
2. [Use on your own data](#use-on-your-own-data)
   1. [Start filming](#start-filming)
   2. [Set up your project](#set-up-your-project)
   3. [Estimate 2D pose](#estimate-2d-pose)
      1. [With RTMPose (default)](#with-rtmpose-default)
      3. [With DeepLabCut](#with-deeplabcut)
      5. [With Mediapipe BlazePose](#with-mediapipe-blazepose)
      2. [With MMPose (coming soon)](#with-mmpose-coming-soon)
      4. [With OpenPose (legacy)](#with-openpose-legacy)
      6. [With AlphaPose (legacy)](#with-alphapose-legacy)
   4. [Synchronize your cameras](#synchronize-your-cameras)
   5. [Calibrate your cameras](#calibrate-your-cameras)
      1. [Convert from Caliscope, AniPose, FreeMocap, Qualisys, Optitrack, Vicon, OpenCap, EasyMocap, or bioCV](#convert-from-caliscope-anipose-freemocap-qualisys-optitrack-vicon-opencap-easymocap-or-biocv)
      2. [Calculate from scratch](#calculate-from-scratch)
         1. [Calculate intrinsic parameters with a board](#calculate-intrinsic-parameters-with-a-board)
         2. [Calculate extrinsic parameters with scene landmarks, a static or a moving board, or pose estimation keypoints](#calculate-extrinsic-parameters-with-scene-landmarks-a-static-or-a-moving-board-or-pose-estimation-keypoints)
   6. [Associate persons across cameras](#associate-persons-across-cameras)
   7. [Triangulate keypoints](#triangulate-keypoints)
   8. [Filter 3D coordinates](#filter-3d-coordinates)
   9. [Augment markers](#augment-marker)
   10. [OpenSim kinematics](#opensim-kinematics)
      1. [Within Pose2Sim](#within-pose2sim)
      2. [Within OpenSim GUI](#within-opensim-gui)
      3. [Command line](#command-line)
3. [All the parameters](#all-the-parameters)
4. [Utilities](#utilities)
5. [Cite, Contribute, Validate](#cite-contribute-validate)
   1. [How to cite](#how-to-cite)
   2. [How to contribute and to-do list](#how-to-contribute-and-to-do-list)
   3. [Validation studies](#validation-studies)

</br>

# Installation and Demonstration

## Installation

> **Let's get started!**

<br>

> [!NOTE]
> If you'd rather use conda, you can still use the old [installation procedure](https://github.com/perfanalytics/pose2sim/tree/b1a8b84a59759946b321f8f243d19dcc31f7b5d6#installation). Still works fine but not recommended, since uv is faster, lighter, better at handling dependencies, and generally more modern. 

#### 1. Set up a uv environment:

Open a terminal (conda, powershell, bash, or zsh).

*On Windows:*

```powershell
# Install uv
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# Create uv environment
uv venv "$env:USERPROFILE\.venv\pose2sim" --python 3.13 # or 3.11, or 3.12 
# Activate the uv environment
. "$HOME\.venv\pose2sim\Scripts\Activate.ps1"
```

<br>

*On Linux or MacOS:*

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
# Create uv environment
uv venv ~/.venv/pose2sim --python 3.13 # or 3.11, or 3.12 
# Activate the uv environment
source ~/.venv/pose2sim/bin/activate
```

> [!TIP]
> #### Activate your environment
> Remembering the command for activating the uv environment can be a pain. Just type **Ctrl+R** in your terminal and start typing `activate` to find it.
> 
> Alternatively, if you want the environment to be activated by default:\
> *On Windows:*\
> `ni $PROFILE -Force; ac $PROFILE -Value '. "$HOME\.venv\pose2sim\Scripts\Activate.ps1"'`\
> *On Linux:*\
> `echo 'source ~/.venv/pose2sim/bin/activate' >> ~/.bashrc`\
> *On MacOS:*\
> `echo 'source ~/.venv/pose2sim/bin/activate' >> ~/.zshrc`\
> --> And restart your terminal.

<br>

#### 2. Install Pose2Sim:

Open a terminal (*conda, powershell, bash, or zsh*).\
[Activate your environment](#activate-your-environment).

- OPTION 1: **Latest stable version:** 

  ```cmd
  uv pip install pose2sim --upgrade
  ```

- OPTION 2: **For developers who want to test and edit the bleeding edge version:**

  ```cmd
  git clone --depth 1 https://github.com/perfanalytics/pose2sim.git
  cd pose2sim
  uv pip install -e .
  ```

<br>

#### 3. *Optional:*
*For faster inference, you can run on the GPU.* \
Be aware that GPU support takes almost 5 GB more on disk.

Open a terminal, [activate your environment](#activate-your-environment), and run `nvidia-smi`. If this results in an error, your GPU is probably not compatible with CUDA. If not, note the "CUDA version": it is the latest version your driver is compatible with (more information [on this post](https://stackoverflow.com/questions/60987997/why-torch-cuda-is-available-returns-false-even-after-installing-pytorch-with)).

Then go to the [ONNXruntime requirement page](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements), note the latest compatible CUDA and cuDNN requirements. Next, go to the [pyTorch website](https://pytorch.org/get-started/previous-versions/) and install the latest version that satisfies these requirements (beware that torch 2.4 ships with cuDNN 9, while torch 2.3 installs cuDNN 8). For example:

```cmd
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Finally, install ONNX Runtime with GPU support:

```cmd
uv pip uninstall onnxruntime
uv pip install onnxruntime-gpu
```

Check that everything went well within Python with these commands:

```python
import torch; import onnxruntime as ort
print(torch.cuda.is_available(), ort.get_available_providers())
# Should print "True ['CUDAExecutionProvider', ...]"
```  

<!-- print(f'torch version: {torch.__version__}, cuda version: {torch.version.cuda}, cudnn version: {torch.backends.cudnn.version()}, onnxruntime version: {ort.__version__}') -->

> [!TIP]
> #### Note on storage use:
>  A full installation takes up to 14 GB of storage space. HoweveGPU and GUI supports are not mandatory and take about 5 GB. Tcache can be cleared to save space if you don't care for futuinstallations to be instantaneous.
> A minimal installation with carefully chosen pose models and without GPU support **would take less than 2 GB**. \
> <img src="Content/Storage.png" width="760">

</br>

## Demonstration Part-1: End to end video to 3D joint angle computation

> **Test the full pipeline!**

<br>

- Open a terminal (*conda, powershell, bash, or zsh*) and [activate your environment](#activate-your-environment).
- Find the Demo folder under `<pose2sim_path>\Pose2Sim\Demo_SinglePerson`:

  ```powershell
  uv pip show pose2sim # to find <pose2sim_path>
  ``` 

- Copy-paste the Demo folder wherever you like, and rename it as you wish (manually or using the `cp` command).\
  Go to the Demo_SinglePerson folder and start python:

  ```powershell
  cd <Demo_SinglePerson_path>
  ipython
  ```

- Try the following code:

  ```python
  from Pose2Sim import Pose2Sim
  Pose2Sim.calibration()
  Pose2Sim.poseEstimation()
  Pose2Sim.synchronization()
  Pose2Sim.personAssociation()
  Pose2Sim.triangulation()
  Pose2Sim.filtering()
  Pose2Sim.markerAugmentation()
  Pose2Sim.kinematics()
  ```

> [!NOTE]
> **3D marker trajectories** are stored as .trc files in each trial folder in the `pose-3d` directory.\
> **3D joint angles** are stored as .mot files in the `kinematics` directory. Scaled .osim models are also stored in the same directory.\
> **Processing details and statistics** are stored in `logs.txt`.

</br>


## Demonstration Part-2: Visualize your results with OpenSim or Blender

> _**Visualize your results and look in detail for potential areas of improvement.**_ 

### Basic visualization with the OpenSim GUI


- **Install OpenSim GUI:**\
  Download the executable [there](https://simtk.org/projects/opensim).
- **Visualize results:**
  - `File > Open Model`: Open your scaled .osim model in the `kinematics` folder.
  - `File > Load Motion`: Open your joint angle .mot file in the `kinematics` folder.
  - `File > Preview Experimental Data`: Open your 3D marker .trc file in the `pose-3d` folder.

  <img src="Content/OpenSim.JPG" width="380">

<br>

### Further investigation with the Pose2Sim Blender add-on

- **Install the add-on:**\
  Follow instructions on the [Pose2Sim_Blender](https://github.com/davidpagnon/Pose2Sim_Blender) add-on page.

- **Visualize results:**\
  Just play with the buttons!\
  Visualize camera positions, videos, triangulated keypoints, OpenSim skeleton, video overlay your results on videos, ... or let your creativity flow and create your own animations!

https://github.com/user-attachments/assets/53bfd9e2-f542-410f-8e9f-7b70229d598b
  
> [!NOTE]
> The OpenSim skeleton is not rigged yet. **[Feel free to contribute!](https://github.com/perfanalytics/pose2sim/issues/40)** [![Discord](https://img.shields.io/discord/1183750225471492206?logo=Discord&label=Discord%20community)](https://discord.com/invite/4mXUdSFjmt)


<br/>


## Demonstration Part-3: Try multi-person and batch analyses

> **Try multi-person and batch analyses**

<br>

Open a terminal (*conda, powershell, bash, or zsh*) and [activate your environment](#activate-your-environment).

### Multi person analysis

> Discover another person, hidden all along!

Similarly to [Part-1](#demonstration-part-1-end-to-end-video-to-3d-joint-angle-computation), find the Multi-Person Demo folder under `<pose2sim_path>\Pose2Sim\Demo_MultiPerson`, and move it and rename it if you like. Make sure you set `multi_person = true` in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_MultiPerson/Config.toml) file. Go to the <Demo_MultiPerson> folder and start python:

```python
cd <Demo_MultiPerson_path>
ipython
from Pose2Sim import Pose2Sim
Pose2Sim.runAll()
```

<br>

<img src="Content/Demo_multi.png" width="380">

> [!NOTE]
> Pose2Sim uses sophisticated algorithms to Match people across views, Track IDs over time, Handle occlusions.

<br>

### Batch processing

> Scale from research studies to production pipelines!\
> Run numerous analyses with different parameters and minimal friction.

Find the Batch Demo folder under `<pose2sim_path>\Pose2Sim\Demo_Batch`, and move it and rename it if you like. Go to the <Demo_Batch> folder and start python:

```python
cd <Demo_Batch_path>
ipython
from Pose2Sim import Pose2Sim
Pose2Sim.runAll()
```

> [!NOTE]
> This lets you run entire sessions with consistent calibration and global settings across trials.\
> Trial-specific customization is possible when needed

> [!TIP]
> The batch processing structure requires a root `Config.toml` file, as well as one in each of the trial directories. Global parameters are given in the root one. Any trial can override specific parameters by uncommenting keys and their values in the trial-specific `Config.toml` files.
> 
> For example, try uncommenting `[project]` and set `frame_range = [10,99]` in the root `Config.toml`, and uncomment `[pose]` and set `mode = 'lightweight'` in the `Trial_2` one.
> 
> Run Pose2Sim from the <Demo_Batch_path> folder if you want to batch process the whole session, or from a subfolder if you only want to process a specific trial. 
> 
> | SingleTrial     | BatchSession       |
> |-----------------|--------------------|
> | <pre><b>SingleTrial</b>                    <br>├── <b>calibration</b><br>├── <b>videos</b><br>└── <i><b>Config.toml</i></b></pre> |  <pre><b>BatchSession</b>                     <br>├── <b>calibration</b> <br>├── Trial_1   <br>│   ├── <b>videos</b> <br>│   └── <i><b>Config.toml</i></b> # Trial specific parameters<br>├── Trial_2 <br>│   ├── <b>videos</b> <br>│   └── <i><b>Config.toml</i></b> # Different trial parameters<br>└── <i><b>Config.toml</i></b> # Global parameters</pre>  | 

<br/>

## Demonstration Part-4: Go further

> **Playing with parameters and try different features!**

> **Default parameters are provided in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) but can be edited.**\
> All of them are clearly documented: feel free to play with them!

<br>

- **Try the calibration tool:**\
 Set `calibration_type` to `calculate` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) and follow the process (more info [there](#calculate-from-scratch)).

  ```python
  Pose2Sim.calibration()
  ```

  Then try again without any information on intrinsic parameters, by deleting your `intrinsics` folder and your existing calibration file!

   ```python
   Pose2Sim.calibration()
   ```

SEE HOW TRIANGULATION RESULTS AND ERRORS CHANGE USING QUALISYS, CHARUCO, STATIC SCENE, AND STATIC SCENE WITHOUT INTRINSICS. ERRORS SHOULD BE ... 
VIDEO WITH OVERLAID SKELETONS WITH DIFFERENT COLORS

<br>

- **Pass an updated config dictionary** instead of editing Config.toml, and test whole_body pose estimation:

  ```python
  import toml
  config_dict = toml.load("<Demo_SinglePerson_path>/Config.toml")
  config_dict.get("project").update({"project_dir":"<Demo_SinglePerson_path>"})
  config_dict.get("pose").update({"pose_model": "whole_body","overwrite_pose": True})
  Pose2Sim.poseEstimation(config_dict)

  # Or even simpler, just pass the updated parameters
  config_dict = {"project": {"project_dir": "<Demo_SinglePerson_path>"}, 
                 "pose": {"pose_model": "whole_body", "overwrite_pose": True}}
  Pose2Sim.poseEstimation(config_dict)

  # Or else, you can simply pass the path to a .toml file
  Pose2Sim.poseEstimation("<Custom_path>/your_config.toml")
  ```

<br>

- **Run all stages at once:** 

  ```python
  from Pose2Sim import Pose2Sim
  Pose2Sim.runAll()
  # or: 
  # Pose2Sim.runAll(do_calibration=True, do_poseEstimation=True, do_synchronization=True, do_personAssociation=True, do_triangulation=True, do_filtering=True, do_markerAugmentation=True, do_kinematics=True)
  ```

</br>




## Too slow for you?

> **Pose2Sim can probably run 10 - 20 times faster with a few tweaks!**

**Project set up:**

- Set `multi_person = True` in your `Config.toml` file, and remove all the detections other than the ones of interest. It works as well as the single person mode, and is much faster. In the future, I plan to add a person selection feature (like on Sports2D) and to remove the old single person mode.
- Limit `frame_range` to only process a subset of frames.

**Pose2Sim.calibration():**\
Run it only when your cameras are moved or changed. If they are not, just copy a previous calibration.toml file into your new calibration folder.

**Pose2Sim.poseEstimation():**

- **Use your GPU**: This makes pose estimation significantly faster, without any impact on accuracy. See [Installation](#3-optional) section for more information.\
*1 min 23 s -> 38 s on my average laptop*
- Set `display_detection = false`. Do not display results in real time.\
*38 s -> 30 s*
- Set `parallel_workers_pose = 'auto'` or an integer (number of threads). 'auto': one thread per video (ie 4 on the Demo data). This requires `display_detection = false`. No impact on accuracy either.\
*30 s -> 19 s*
- Set `det_frequency = 100` in Config.toml. Run the bounding box detector and the pose estimator on the first frame; for all subsequent frames, only run pose estimation. No impact on accuracy but may miss detection or swap some person IDs if several persons are in the scene.\
*19 s -> 9 s*
- Use `mode = 'lightweight'`: Will use a lighter version of RTMPose, which is faster but less accurate.\
*9 s -> 6.5 s*
- Set `save_video = 'none'`. Do not save images and videos\
*6.5 s -> 5 s*
- Set `tracking_mode = 'sports2d'` or `tracking_mode = 'none'`. If several persons are in the scene, use the sports2d tracker or no tracker at all, but not 'deepsort' (sports2d tracking is almost instantaneous though).

**Pose2Sim.synchronization():**\
Do not run if your cameras are natively synchronized.

**Pose2Sim.personAssociation()**:\
Do not run if there is only one person in the scene.

**Pose2Sim.triangulation()**:\
Not much to do here.

**Pose2Sim.filtering()**:\
You can skip this step, but it is quite fast already.

**Pose2Sim.markerAugmentation()**:\
Very fast, too. Note that marker augmentation won't necessarily improve results so you can consider skipping it.

**Pose2Sim.kinematics()**:

- Set `use_simple_model = true`. Use a simpler OpenSim model, without muscles and constraints. Note that the spine will be stiff and shoulders will be a simple ball joint, but this is accurate enough for most gait-related tasks\
*9 s -> 0.7 s*
- Set `parallel_workers_kinematics = 'auto'` or an integer (number of processes). Only works in multi-person mode.

</br>

# Use on your own data

## Start filming

> Start right away!

Film your participant(s) from at least 2 points of view.

> [!TIP]
> #### Camera placement:
> 
> - **With 2 cameras, one person:** According to [Samani et al, 2026](https://link.springer.com/article/10.1186/s13104-026-07886-4), best results are achieved with a moderate angular separation (one camera in front, the other at 45° to the side at hip level). Acceptable results are achieved when the side camera is at 90°, or if it is replaced by a camera at eye level. They caution against larger camera separations. [Zhao et al, 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13402369/) recommend front and back configurations with 69 to 81° separation. They caution against camera separation below 30°. Most importantly, foot and ankle visibility across the whole range of movement is key.\
> **With 2 cameras, multiple people**: Try to place cameras in a way that minimizes occlusions.
> - **With multiple cameras:** Make sure the cameras see the subjects from as many different angles as possible and with minimal occlusions. Note that top views right above the subjects do not yield good results.
> - **In difficult settings with limited space and obstacles:** consider using the [Lab Camera Optimizer](https://github.com/flodelaplace/lab-camera-optimizer).
> 
> <img src="Content/Lab_cam_optimizer.png" width="760">

> [!NOTE]
> - **Synchronization:** If your cameras are not natively synchronized, you will need one of the participants to do a sharp vertical movement.\
> More on it in the [Synchronization](#synchronize-your-cameras) section.
> 
> - **Calibration:** If your cameras are not natively calibrated, you will need to film a chessboard or a charucoboard (once in the camera's lifetime) and to retrieve the coordinates of some object in the scene (everytime you move the camera).\
> More on it in the [Calibration](#calibrate-your-cameras) section.

> [!NOTE]
> Uncluttered background and good lighting conditions will help you get better results. Note that tripods may sometimes be mistaken for people. 


> [!TIP]
> #### Minimize storage use:
> 
> The main drawback of working with videos is the size of the files. Here are some example settings (inspired by [Hardy et al, 2026](https://cvbw2026.github.io/assets/papers/4.pdf)) to significantly reduce storage use with little impact on accuracy:
> 
> - **Compress videos:** Increasing crf from 20 to 30 has virtually no impact on accuracy, and *decreases storage use by up to 10 times*.
> - **Decrease resolution:** Decreasing from HD (1080 x 1920) to SD (720 x 1280) or even further has little impact, and *decreases storage use by about 8 times*.
> - **Audio does not matter:** Audio tracks take between 1 and (rarely) 10% of the file size.
> - **Camera number:** 6 is generally a good camera number. Going from 8 to 4 cameras cost only about 1.5° of MAE. Of course, complex motions and occlusions require more cameras, and gait requires fewer.
> - **Face blurring:** Preserves privacy with little impact on accuracy (none if done with `blur_faces=True` since faces are blurred after pose estimation).
> - **Keep high framerate:** Framerates below 60 Hz lead to accuracy drops, especially for fast motions.
> 
> In practice, here is how you can compress your video and decrease its resolution with ffmpeg:
> ```cmd
> ffmpeg -i original_vid.MP4 `
>   -vcodec libx264 -crf 30 -preset fast `
>   -vf "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease" 
>   -movflags +faststart `
>   lighter_vid.mp4
> ```

<br>

## Set up your project
> _**Get yourself comfy!**_

> [!TIP]
> If any of the following steps is not relevant for your use case (synchronization, person association, marker augmentation...), you can just skip it.

1. Open a terminal, enter `uv pip show pose2sim`, report package location. \
    Copy this path and do `cd <path>\pose2sim`.
2. Copy the appropriate Demo folder as your project template (*Demo_SinglePerson*, *Demo_MultiPerson*, or *Demo_Batch*). \
Paste it to your preferred location and rename as desired. 
3. Edit the parameters in the `[project]` section of [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml), e.g. `project_dir`, `participant_height`, `participant_mass`, etc.
4. Add your videos to the `videos` folder. We recommend renaming them for clarity.
4. The rest of the tutorial will explain to you how to populate the `Calibration` and `videos` folders, run each Pose2Sim step, and edit the `Config.toml` file.

Initial project structure:

> | SingleTrial     | BatchSession       |
> |-----------------|--------------------|
> | <pre><b>SingleTrial</b>                    <br>├── <b>calibration</b><br>├── <b>videos</b><br>└── <i><b>Config.toml</i></b></pre> |  <pre><b>BatchSession</b>                     <br>├── <b>calibration</b> <br>├── Trial_1   <br>│   ├── <b>videos</b> <br>│   └── <i><b>Config.toml</i></b> # Trial specific parameters<br>├── Trial_2 <br>│   ├── <b>videos</b> <br>│   └── <i><b>Config.toml</i></b> # Different trial parameters<br>└── <i><b>Config.toml</i></b> # Global parameters</pre>  | 

</br>

## Estimate 2D pose

### Table of Contents
1. [With RTMPose (default), ViTPose, or RTMO](#with-rtmpose-default-vitpose-or-rtmo)
  1. [Run pose estimation](#run-pose-estimation)
  2. [Use custom detection and pose models](#use-custom-detection-and-pose-models)
  3. [Filter pose](#filter-pose)
  4. [Pose editor](#pose-editor)
2. [With DeepLabCut](#with-deeplabcut)
3. [With Mediapipe BlazePose](#with-mediapipe-blazepose)
4. [With MMPose (coming soon)](#with-mmpose-coming-soon)
5. [With OpenPose (legacy)](#with-openpose-legacy)
6. [With AlphaPose (legacy)](#with-alphapose-legacy)

---

<br>

> _**Estimate 2D pose from images with RTMPose or another pose estimation solution.**_ 

### With RTMPose *(default)*, ViTPose, or RTMO:
> [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) is a state-of-the-art, CNN-based pose estimation solution that is fast and accurate, but weaker under occlusions.\
> [ViTPose](https://github.com/vitae-transformer/vitpose) is transformer-based and is often (not always) more accurate and robust to occlusions, but slower. See [here](#use-custom-detection-and-pose-models) to use it.\
> [RTMO](https://github.com/open-mmlab/mmpose/discussions/3135) does detection and pose estimation in one single stage. It is faster in crowded scenes, but less accurate and feet points are not detected.

#### Run pose estimation

Open a terminal in your project folder, [activate your environment](#activate-your-environment), and run `ipython`:

```python
from Pose2Sim import Pose2Sim
Pose2Sim.poseEstimation()
```

This will run pose estimation on your videos and save the results in the `pose` folder. They are provided in the OpenPose format, with one .json file per frame per camera, containing keypoint coordinates and confidence scores.

<img src="Content/P2S_poseestimation.png" width="760">

<img src="Content/Pose2D.png" width="760">

</br>

#### Filter pose

If your pose estimation results are noisy, you can optionally run automatic post-processing by setting `postprocess_pose = true` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml). This will interpolate small gaps, reject outliers, and filter the 2D keypoints of each person in each camera. Plots can optionally be displayed and saved. Everything is configurable in Config.toml. 

<br>

#### Pose editor
You can optionally correct the 2D keypoints produced by pose estimation.
If you trust the results, you can skip this step by setting `run_pose_editor = false` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml). You can always come back to it by running `pose_editor` in the command line from any location.

This tool helps you flag suspect points based on low confidence, jumps, or disagreements with the other cameras. You can edit their locations by manually dragging them, placing them where the other cameras see them, swapping them with the other side, or swapping them with another person. An edit can be propagated over the neighboring frames by increasing their weight.

https://github.com/user-attachments/assets/12b0f970-2b8f-4b63-8a17-e196ed164c27

<br>

> [!TIP]
> **See the [Too slow for you?](#too-slow-for-you) section to make it faster** by deactivating real-time display, running parallel pose estimation, using your GPU, increasing the detection frequency, and using a lighter model.

> [!TIP]
> #### Other available models
> - **Whole body:** Use 'Whole_body' `pose_model` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) to track 133 keypoints on the body, face, and hands. Note that it is slower and slightly less accurate than the default 'Body_with_feet' model on body keypoints.\
> **IMPORTANT:** *This model is retricted to non-commercial use only, due to one of its training datasets.*
> - **Wrist motion:** Use 'Whole_body_wrist' `pose_model`.\
> *Effectively runs the 'whole_body' model but ignores all face and finger keypoints, except 2 per hand.*
> - **Lower body:** Use 'Lower_body' `pose_model`.\
> *Effectively runs the 'body_with_feet' model but ignores all upper body keypoints.* 
> - **Others:** You can also use the `Hand`, `Face`, `Animal`, or any other RTMlib model (see next tip).

> [!TIP]
> #### Use custom detection and pose models
> - Other than 'lightweight', 'balanced', or 'performance' modes, you can use any other pose estimation models through [RTMLib](https://github.com/Tau-J/rtmlib) (hand, face, animal, or any custom trained models) with an RTMPose, ViTPose, or RTMO architecture.
> - The (optional) detection model, pose model, and input sizes can be written in a dictionary (**within triple quotes**) as shown below. Models can be local paths or URLs, with .onnx or .zip extensions. Make sure the input_sizes are **within square brackets**. 
> 
> ```
> # Equivalent to mode='balanced', with body_with_feet pose model
> mode = """{'det_class':'YOLOX',
> 'det_model':'https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx',
> 'det_input_size':[640, 640],
> 'pose_class':'RTMPose',
> 'pose_model':'https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx',
> 'pose_input_size':[192,256]}"""
> 
> # With ViTPose, Body_with_feet, balanced:
> mode = """{'det_class':'YOLOX',
> 'det_model':'https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx',
> 'det_input_size':[640, 640],
> 'pose_class':'ViTPose',
> 'pose_model':'https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/coco_25/vitpose-b-coco_25.onnx',
> 'pose_input_size':[192,256]}"""
>
> # With one-stage RTMO model 
> # Requires pose_model = 'Body'. Marker augmentation won't work, Kinematic analysis will
> mode = """{'pose_class':'RTMO', 
> 'pose_model':'https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.onnx', 
> 'pose_input_size':[640, 640]}"""
> 
> # With animal pose estimation:
> # Marker augmentation won't work, and you will need to create your owOpenSim skeleton for kinematic analysis.
> mode = """{'pose_class':'RTMPose',
> 'pose_model':'https://huggingface.co/datasets/DavidPagnon/rtmlib_models/resolve/main/mmpose/rtmposev1/onnx_sdk/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.onnx',
> 'pose_input_size':[256,256]}"""
> 
> # Same approach for hand or face pose estimation, check the RTMLib domentation for more information.
> ```

> [!WARNING]
> Note that it does not currently work well for acrobatic movements where the person is upside down. We are working on a solution but in the meantime, you can try MediaPipe BlazePose (see [here](#with-mediapipe-blazepose)).

</br>

### With DeepLabCut:
> If you need to detect specific points on a human being, an animal, or an object, you can also train your own model with [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut). In this case, Pose2Sim is used as an alternative to [AniPose](https://github.com/lambdaloop/anipose).

1. Train your DeepLabCut model and run it on your images or videos (more instruction on their repository)
2. Translate the h5 2D coordinates to json files (with `DLC_to_OpenPose.py` script, see [Utilities](#utilities)). Note that the names of your camera folders must follow the same order as in the calibration file, and end with '_json': 
``` cmd
DLC_to_OpenPose -i input_h5_file
```

3. Edit `pose.CUSTOM` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml), and edit the node IDs so that they correspond to the column numbers of the 2D pose file, starting from zero. Make sure you also changed the `pose_model` and the `tracked_keypoint`.\
  N.B.: You can rename CUSTOM or create as many custom skeletons as you want.\
  You can visualize your skeleton's hierarchy by changing pose_model to `CUSTOM` and writing these lines: 

  ```python
  config_path = r'path_to_Config.toml'
  import rtoml, anytree
  from pathlib import Path
  from anytree.importer import DictImporter
  config = rtoml.load(Path(config_path))
  pose_model = config.get('pose').get('pose_model')
  model = DictImporter().import_(config.get('pose').get(pose_model)[0])
  for pre, _, node in anytree.RenderTree(model): 
      print(f'{pre}{node.name} id={node.id}')
  ```

4. Create an OpenSim model if you need inverse kinematics.

</br>

### With MediaPipe BlazePose:
> [!WARNING]
> RTMlib is more accurate than Mediapipe, except for acrobatic movements.

[Mediapipe BlazePose](https://google.github.io/mediapipe/solutions/pose.html) is very fast, fully runs under Python, handles upside-down postures and wrist movements (but no subtalar ankle angles). \
However, it is less robust and accurate than OpenPose, and can only detect a single person.

* Use the script `Mediapipe_to_pose_or_trc.py` (see [Utilities](#utilities)) to run Mediapipe under Python, and store the detected coordinates in OpenPose (json) or DeepLabCut (h5 or csv) format: 
  ```cmd
  Mediapipe_to_pose_or_trc -i input_file -dJs
  ```
  Type in `Mediapipe_to_pose_or_trc -h` for explanation on parameters.
* Make sure you changed the `pose_model` and the `tracked_keypoint` in the [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file.

</br>

### With MMPose *(coming soon)*:

> Coming soon

</br>

### With OpenPose *(legacy)*:
> [!WARNING]
> RTMlib is faster, more accurate, and easier to install than OpenPose. This is a legacy option.

> [!WARNING]
> OpenPose model files are apparently not available on their website anymore. Send me an email at contact@david-pagnon.com if you want me to forward them to you!

The accuracy and robustness of Pose2Sim have been thoroughly assessed only with OpenPose, BODY_25B model. Consequently, we recommend using this 2D pose estimation solution. See [OpenPose repository](https://github.com/CMU-Perceptual-Computing-Lab/openpose) for installation and running. *Windows portable demo is enough.*

* Open a command prompt in your **OpenPose** directory. \
  Launch OpenPose for each `videos` folder: 

  ```cmd
  bin\OpenPoseDemo.exe --model_pose BODY_25B --video <PATH_TO_TRIAL_DIR>\videos\cam01.mp4 --write_json <PATH_TO_TRIAL_DIR>\pose\pose_cam01_json
  ```

* The [BODY_25B model](https://github.com/CMU-Perceptual-Computing-Lab/openpose_train/tree/master/experimental_models) has more accurate results than the standard BODY_25 one and has been extensively tested for Pose2Sim. \
You can also use the [BODY_135 model](https://github.com/CMU-Perceptual-Computing-Lab/openpose_train/tree/master/experimental_models), which allows for the evaluation of pronation/supination, wrist flexion, and wrist deviation.\
All other OpenPose models (BODY_25, COCO, MPII) are also supported.\
Make sure you modify the [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file accordingly.
* Use one of the `json_display_with_img.py` or `json_display_with_img.py` scripts (see [Utilities](#utilities)) if you want to display 2D pose detections.

</br>

### With AlphaPose *(legacy)*:
> [!WARNING]
> RTMlib is faster, more accurate, and easier to install than AlphaPose. This is also a legacy option.

[AlphaPose](https://github.com/MVIG-SJTU/AlphaPose) is one of the main competitors of OpenPose, and its accuracy is comparable. As a top-down approach (unlike OpenPose which is bottom-up), it is faster on single-person detection, but slower on multi-person detection.\
All AlphaPose models are supported (HALPE_26, HALPE_68, HALPE_136, COCO_133, COCO, MPII). For COCO and MPII, AlphaPose must be run with the flag "--format cmu".

* Install and run AlphaPose on your videos (more instruction on their repository)
* Translate the AlphaPose single json file to OpenPose frame-by-frame files (with `AlphaPose_to_OpenPose.py` script, see [Utilities](#utilities)): 
   ```cmd
   AlphaPose_to_OpenPose -i input_alphapose_json_file
   ```
* Make sure you changed the `pose_model` and the `tracked_keypoint` in the [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file.

</br>

## Synchronize your cameras

> _**2D points can be triangulated only if they represent the same body position across all cameras: therefore, views need to be synchronized. This module helps you do it.**_\
For each camera, the algorithm computes mean vertical speed for the chosen keypoints, and synchronizes by finding the time offset for which the correlation is highest.

> [!TIP]
> Skip this step if your cameras are natively synchronized.

Open a terminal in your project folder, [activate your environment](#activate-your-environment), and run `ipython`:

```python
from Pose2Sim import Pose2Sim
Pose2Sim.synchronization()
```

<img src="Content/P2S_synchronization.png" width="760">

<br> 

You can choose the keypoints to synchronize on, the reference person, and the time window for analysis. You can either tune these parameters in the GUI (set `synchronization_gui = true`) or set them in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file.

<img src="Content/synchro_multi.jpg" width="760">

<img src="Content/synchro.jpg" width="760">

> [!TIP]
> Works best when:
> 
> - the participant does not move towards or away from the cameras
> - they perform a clear vertical movement
> - the capture lasts at least 5 seconds, so that there is enough data to synchronize on
> - the capture lasts a few minutes maximum, so that cameras are less likely to [drift with time](https://github.com/mprib/caliscope/discussions/496)

> [!NOTE]
> Alternatively, synchronize cameras using a flashlight, a clap, or a clear visual or audio event. The speed of sound being lesser than the speed of light, visual events should be preferred.

> [!TIP]
> GoPro cameras can also be synchronized [with a timecode](https://community.gopro.com/s/article/HERO12-Black-Timecode-Sync?language=en_US) or [by GPS](https://gopro.github.io/labs/control/gpssync/) (outdoors).

</br>

## Calibrate your cameras

### Table of Contents
1. [Convert from Caliscope, AniPose, FreeMocap, Qualisys, Optitrack, Vicon, OpenCap, EasyMocap, or bioCV](#convert-from-caliscope-anipose-freemocap-qualisys-optitrack-vicon-opencap-easymocap-or-biocv)
2. [Calculate from scratch](#calculate-from-scratch)
   1. [Calculate intrinsic parameters with a board](#calculate-intrinsic-parameters-with-a-board)
   2. [Calculate extrinsic parameters with scene landmarks, a static or a moving board, or pose estimation keypoints](#calculate-extrinsic-parameters-with-scene-landmarks-a-static-or-a-moving-board-or-pose-estimation-keypoints)

---

<br>

> _**Calculate camera intrinsic properties (lens characteristics) and extrinsic parameters (positions and orientations).\
> Convert a preexisting calibration file, or calculate intrinsic and extrinsic parameters from scratch.**_

Open a terminal in your project folder, [activate your environment](#activate-your-environment), and run `ipython`:

```python
from Pose2Sim import Pose2Sim
Pose2Sim.calibration()
```


<img src="Content/P2S_calibration.png" width="760">

</br>
Output file:

<img src="Content/CalibFile.png" width="760">

</br>

---


</br>

### Convert from Caliscope, AniPose, FreeMocap, Qualisys, Optitrack, Vicon, OpenCap, EasyMocap, or bioCV

If you already have a calibration file, set `calibration_type` type to `convert` in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file, follow the instructions below for your specific calibration type, and run `Pose2Sim.calibration()`.

> [!NOTE]
> If the original calibration file does not provide any residual errors, they will be logged as NaN. This is not an error and can be ignored.

- **From [Caliscope](https://mprib.github.io/caliscope/)** (recommended *if your cameras are synchronized*), **[HumanCalib](https://github.com/flodelaplace/HumanCalib)** (based on keypoints, not a board! Also available directly as `extrinsics_method = 'keypoints'`, [see below](#with-keypoints)), **[AniPose](https://github.com/lambdaloop/anipose)**, or **[FreeMocap](https://github.com/freemocap/freemocap):**  
  - Copy your `.toml` calibration file to the Pose2Sim `Calibration` folder.
  - Calibration can be skipped since these formats are natively supported by Pose2Sim.
  - **Note:** It seems like the FreeMoCap calibration is in millimeters rather than in meters. Just open your calibration.toml file and multiply all the translation values by 1000.
- **From [Qualisys](https://www.qualisys.com):**
  - Export calibration to `.qca.txt` within QTM (see [there](https://github.com/perfanalytics/pose2sim/issues/56#issuecomment-1855933754)).
  - Copy it in the `Calibration` Pose2Sim folder.
  - set `convert_from` to 'qualisys' in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file. Change `binning_factor` to 2 if you film in 540p.
  - If you set your cameras vertically and the videos are rendered sideways, you need to rotate them and the calibration file before running pose estimation. [Use this script](https://github.com/perfanalytics/pose2sim/issues/235#issuecomment-60365568651).
- **From [Optitrack](https://optitrack.com/):** Exporting calibration will be available in Motive 3.2. In the meantime:
  - Calculate intrinsics with a board (see next section).
  - Use their C++ API [to retrieve extrinsic properties](https://docs.optitrack.com/developer-tools/motive-api/motive-api-function-reference#tt_cameraxlocation). Translation can be copied as is in your `Calib.toml` file, but TT_CameraOrientationMatrix first needs to be [converted to a Rodrigues vector](https://docs.opencv.org/3.4/d9/d0c/group__calib3d.html#ga61585db663d9da06b68e70cfbf6a1eac) with OpenCV. See instructions [here](https://github.com/perfanalytics/pose2sim/issues/28).
  - Use the `Calib.toml` file as is and do not run Pose2Sim.calibration()
- **From [Nokov Xingying](https://en.nokov.com/products/motion-capture-software/xingying.html):**
  - Copy your `.cal` Nokov calibration file to the Pose2Sim `Calibration` folder.
  - Run `pip install "pose2sim[nokov]"`
  - set `convert_from` to 'nokov' in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file. 
- **From [Vicon](http://www.vicon.com/Software/Nexus):**  
  - Copy your `.xcp` Vicon calibration file to the Pose2Sim `Calibration` folder.
  - set `convert_from` to 'vicon' in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file. No other setting is needed.
- **From [OpenCap](https://www.opencap.ai/):**  
  - Copy your `.pickle` OpenCap calibration files to the Pose2Sim `Calibration` folder.
  - set `convert_from` to 'opencap' in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file. No other setting is needed.
- **From [EasyMocap](https://github.com/zju3dv/EasyMocap/):**  
  - Copy your `intri.yml` and `extri.yml` files to the Pose2Sim `Calibration` folder.
  - set `convert_from` to 'easymocap' in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file. No other setting is needed.
- **From [bioCV](https://github.com/camera-mc-dev/.github/blob/main/profile/mocapPipe.md):**  
  - Copy your bioCV calibration files (no extension) to the Pose2Sim `Calibration` folder.
  - set `convert_from` to 'biocv' in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file. No other setting is needed.

---

</br>

### Calculate from scratch

> _**Calculate calibration parameters with a chessboard or a charucoboard, with known scene coordinates, or automatically with pose estimation keypoints.**_\
> Take heart, it is not that complicated once you get the hang of it!

> [!TIP]
> - Try the calibration tool on the Demo data by changing `calibration_type` to `calculate` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml).
> - Then try again after changing `[calibration.calculate.extrinsics.extrinsics_method]` to `charuco`, then `keypoints`.
> 
> For the sake of practicality, there are voluntarily few board images for intrinsic calibration in our Demo, and few points to click for extrinsic calibration. In spite of this, your reprojection error should be under 1-2 cm, which [does not hinder the quality of kinematic results in practice](https://www.mdpi.com/1424-8220/21/19/6530/htm#:~:text=Angle%20results%20were,Table%203).

---

</br>

#### Calculate intrinsic parameters with a board

> [!NOTE]
> #### Intrinsic parameters:
> 
> Camera properties (focal length, optical center, distortion), stored in the matrix and distortion arrays of a Calib.toml file.
> 
> They usually need to be calculated only once in their lifetime. In theory, cameras with the same model and settings will have identical intrinsic parameters, so they can be copied from one Calib.toml file to another. In practice, small variations can occur.\
> **Warning:** This does not hold true if you zoom in or out. In this case, you will need to recalculate intrinsic parameters.

> [!TIP]
> If you are working with historical videos and cannot film a board, you can still estimate the camera intrinsic parameters, assuming no distortion, a centered optical center, and squared and unskewed pixels. Camera distances may be slightly inaccurate, but this is generally compensated by the focal length and does not hurt triangulation.\

- For each camera, film a chessboard or a charucoboard. You can either move the board in front of the camera, or move the camera around the board.\
  ***N.B.:*** Make sure you film from multiple angles and cover most of frame.
- Create a folder for each camera in your `Calibration\intrinsics` directory and copy your images or videos in them.
- Adjust `corners_nb`, `square_size`, and `marker_resolution` in the `[calibration.calculate.intrinsics]` section of [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml).
- Run `Pose2Sim.calibration()`. 
  - For each image, if you are satisfied with the detection, press `Y`.
  - If you want to dismiss a specific image, press `N`.
  - If you want to improve the detection by clicking the points, press `C`. Right click to undo a click, and `H` to label a point as hidden. Use the mouse whell to zoom and pan.

<img src="Content/Calib_int.png" width="600">

> [!TIP]
> If you are confident in your corner detections, you can set `show_detection_intrinsics` to false. If you already calculated intrinsic parameters earlier, you can skip this step altogether by setting `overwrite_intrinsics` to false. 

> [!TIP]
> #### Chess or ChArUco board requirements:
> 
> Generate a chess or charuco board at [calib.io](https://calib.io/pages/camera-calibration-pattern-generator). 
> A ChArUco board is more robust to occlusions or orientation ambiguities than a chessboard.
>
> - ***Intrinsics:*** Many corners, e.g. [5x8 corners on A4/US-letter format](Content/intrinsic_charuco_5_8_25.pdf)\
>   ***Extrinsics (static):*** Large squares with several corners, e.g. [3x6 on A0 format](Content/extrinsic_charuco_3_6_150.pdf)\
>   ***Extrinsics (dynamic):*** Large squares, e.g. [1x2 corners on A3/US-ledger format](Content/extrinsic_charuco_1_2_125.pdf),
> - Asymmetric: Rows ≠ Columns (or rows should be odd if columns is even)
> - Border: Wide white border around the pattern
> - Flat: The board must be completely flat
> - Focus: Sharp, in-focus images
> - No glare: Avoid reflections
>
> <img src="Content/charuco_help.png" width="380">

> [!IMPORTANT]
> Common errors:
> 
> - Specifying the external, instead of the internal number of corners. Specifically, `corners_nb = rows-1, cols-1` (compare with [calib.io](https://calib.io/pages/camera-calibration-pattern-generator)). 
> - Taking photos from the scene instead of extracting frames from a video. The photo image format is often different from the video one, which skews intrinsic calibration.

> [!IMPORTANT]
> Intrinsic calibration error should be close to or below 0.5 px.

---

<br>

#### Calculate extrinsic parameters with scene landmarks, a static or a moving board, or pose estimation keypoints

> [!NOTE]
> #### Extrinsic parameters:
> 
> Camera positions and orientations in space, stored in the rotation and translation arrays of a Calib.toml file.
>
> They need to be recalculated every time a camera is moved. Several methods are available, using known scene coordinates, a static board or a moving board, or pose estimation keypoints.

> [!IMPORTANT]
> Extrinsic calibration error should be below 1 cm, but depending on your application, results will still be potentially acceptable up to 2.5 cm. Note that what ultimately matters is the triangulation error. If you calibrate a large volume, your calibration errors may be relatively large; but as long as the resulting triangulation errors are low, this is all you need to care about.

</br>

##### With scene coordinates

- Manually measure the 3D coordinates of 10 or more points in the scene (tiles, wall lines, boxes, treadmill dimensions...). These points should be as spread out as possible.
- Set `extrinsics_method = 'scene'` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml).
- Replace `object_coords_3d` by your coordinates in the `[calibration.calculate.extrinsics.scene]` section. 
- Once your cameras are in place, make a quick recording of the raw scene with all cameras. Only one frame is needed, but do not just take a photo unless you are sure it does not change the image format. 
- Copy your videos into the `calibration/extrinsics` folder.
- Run `Pose2Sim.calibration()`. You will be prompted to click on the corresponding image points for each view.

<img src="Content/Calib_ext.png" width="920">

> [!TIP]
> - Works even on unsynchronized cameras
> - Very accurate if the landmark coordinates are sufficiently spread out
> - If there is no measurable item in the scene, you can temporarily bring something in (a table, for example), perform calibration, and then remove it before starting to capture motion
> - Providing that scene coordinates can be retrieved later on, it can be used on old, forgotten video files

</br>

##### With a static board

- Put a large chess or charuco board in the field of view. See [board requirements here](#chess-or-charuco-board-requirements).
  - If laid horizontally on the ground: The cameras must be high enough to correctly detect the board.
  - If laid vertically (`board_position = 'vertical'`): The cameras can only be on one side of the board.
- Set `extrinsics_method = 'charuco_static'` or `'chess_static'` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml).
- Adjust `corners_nb`, `square_size`, and `marker_resolution` in the `[calibration.calculate.extrinsics.static]` section.
- Once your cameras are in place, make a quick recording of the raw scene with all cameras. Only one frame is needed, but do not just take a photo unless you are sure it does not change the image format. 
- Copy your videos into the `calibration/extrinsics` folder.
- Run `Pose2Sim.calibration()`. Once it is done, you can remove the board from the scene.

> [!TIP]
> - Works even on unsynchronized cameras
> - Simpler but not recommended since it is the least accurate method

</br>

##### With a moving board

**COMING SOON!**

- Generate and print a ChArUco board. See [board requirements here](#chess-or-charuco-board-requirements).
- Set `extrinsics_method = 'charuco'` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml).
- Adjust `corners_nb`, `square_size`, and `marker_resolution` in the `[calibration.calculate.extrinsics.charuco]` section.
- Once your cameras are in place, start recording and wave the board across the scene, making sure it is visible to at least 2 cameras at the same time. Finally, lay it horizontally or vertically on the ground, making sure it is still visible.
- If your cameras are not natively synchronized, [synchronize them](#synchronize-your-cameras).
- Copy your videos into the `calibration/extrinsics` folder.
- Run `Pose2Sim.calibration()`. Once it is done, you can remove the board from the scene.

> [!TIP]
> - Usually slightly more accurate ***BUT*** requires synchronized cameras.
> - Only ChArUco boards are supported (not chessboards)

</br>

##### With keypoints

For a more automatic calibration, you can calibrate your cameras just by walking across the scene: no board, no measurements. This uses [HumanCalib](https://github.com/flodelaplace/HumanCalib), which estimates the pose of the walking person in every view, calibrates the cameras from it, and recovers the metric scale from the participant's height and the vertical from the walk.

- Install HumanCalib in your Pose2Sim environment:
  ``` cmd
  pip install "humancalib[gpu]"
  ```
  The pose model (~700 MB) is downloaded on the first calibration.

  <details><summary>On native Windows</summary>

  MeTRAbs runs on the GPU with TensorFlow 2.10, the last version with native Windows GPU support, which needs Python 3.10 while Pose2Sim needs 3.11 or later. Give it its own environment, and tell HumanCalib where it is:
  ``` cmd
  conda create -n humancalib-metrabs -c conda-forge python=3.10 cudatoolkit=11.8 cudnn=8.9
  conda run -n humancalib-metrabs pip install "humancalib[gpu]"
  ```
  Then, in your Pose2Sim environment, install HumanCalib and point it to that environment's Python (`conda env list` shows where it is):
  ``` cmd
  pip install humancalib
  set HUMANCALIB_METRABS_PYTHON=C:\Users\<you>\miniconda3\envs\humancalib-metrabs\python.exe -u
  ```
  `pose_engine = 'rtmpose'` needs no second environment: `pip install "humancalib[rtmpose]"` in the Pose2Sim environment. To run it on the GPU without PyTorch's CUDA libraries:
  ``` cmd
  pip uninstall -y onnxruntime
  pip install "onnxruntime-gpu[cuda,cudnn]<1.27" "nvidia-cudnn-cu12==9.10.*"
  ```
  (with the latest cuDNN, 9.27, onnxruntime-gpu 1.26 falls back to the CPU).
  </details>
- Set `extrinsics_method = 'keypoints'` in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml), and `participant_height` to the height of the walking person, in meters (e.g. `1.72`, not `'auto'`).
- Once your cameras are in place, start recording and walk across the whole capture volume, a few passes, making sure you are visible to every camera for a good part of the walk.
- If your cameras are not natively synchronized, [synchronize them](#synchronize-your-cameras).
- Copy your videos into the `calibration/extrinsics` folder, one per camera (as for the other methods: in one subfolder per camera, or directly in the folder).
- Run `Pose2Sim.calibration()`.

The calibration is in meters, gravity-aligned (Z up), with its origin on the floor under the participant. In `[calibration.calculate.extrinsics.keypoints]`, `pose_engine = 'rtmpose'` uses the RTMPose models already installed with Pose2Sim instead (`pip install "humancalib[rtmpose]"`), slightly less accurate, with one failed calibration out of 77 trials (none with MeTRAbs). Evaluated against the laboratory calibrations of five public datasets (77 trials): median relative rotation error between cameras of 0.95°, no failed calibration, and joint angles from the Pose2Sim chain within about half a degree of those obtained with the laboratory calibration.

> [!TIP]
> - Much simpler than any of the other methods, but
> - Requires synchronized cameras, and known intrinsic parameters
> - The pose models are for non-commercial use only


</br>

## Associate persons across cameras

> _**If `multi_person` is set to `false`, the algorithm chooses the person for whom the reprojection error is smallest.\
  If `multi_person` is set to `true`, it associates persons across views by measuring how closely the 3D rays from cameras to keypoints intersect. In the triangulation stage, people are then associated across frames according to their displacement speed.**_ 

> [!TIP]
> Skip this step if only one person is visible during the capture.

Open a terminal in your project folder, [activate your environment](#activate-your-environment), and run `ipython`:

```python
from Pose2Sim import Pose2Sim
Pose2Sim.personAssociation()
```

<img src="Content/P2S_personassociation.png" width="760">
   
</br>

> [!TIP]
> **If persons are frequently lost**, raise `reconstruction_error_threshold`, lower `min_affinity`, or lower `min_cameras_for_triangulation` ([triangulation] section) in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file.\
> **If persons are wrongly associated**, change the same parameters in the opposite direction.

> [!NOTE]
> Pose2Sim is robust to the losses of persons in some camera views (e.g., due to occlusions or to the person entering/leaving the scene). 

</br>

## Triangulate keypoints
> _**Robustly triangulate your 2D coordinates:**_
> 
> - The triangulation is **weighted** by the likelihood of each detected 2D keypoint, provided that their likelihood is above `likelihood_threshold_triangulation`.
> - If the reprojection error is above `reproj_error_threshold_triangulation`, cameras are progressively excluded until the threshold is met. If more cameras are removed than `min_cameras_for_triangulation`, triangulation is skipped for this point and this frame.
> - A person is given a new ID if they are not seen within `max_distance_m` m of their previous position and lost for more than `max_unseen_frames` frames.
> - In the end, gaps smaller than `interp_if_gap_smaller_than` frames are interpolated.
> See Config.toml file for more triangulation parameters.

Open a terminal in your project folder, [activate your environment](#activate-your-environment), and run `ipython`:

```python
from Pose2Sim import Pose2Sim
Pose2Sim.triangulation()
```

<img src="Content/P2S_triangulation.png" width="760">

</br>

The logs provide detailed statistics:

- For each keypoint, their mean reprojection error (mm and px), the average number of cameras excluded, and the interpolated frames.
- For the full keypoint set, the grand mean reprojection error (mm and px), the grand mean number of cameras excluded, and the percentage of exclusion for each camera.

> [!TIP]
> Visualize your output trc files in the Blender add-on or in OpenSim: `File -> Preview experimental data`.

> [!TIP]
> If results are not satisfactory, primarily increase `min_cameras_for_triangulation` in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file.\
> Then try increasing `likelihood_threshold_triangulation` or decreasing `reproj_error_threshold_triangulation`.

</br>

## Filter 3D coordinates

> _**Filter your 3D coordinates.**_ Available filters:
> 
> - **Butterworth**: Most intuitive and standard filter in biomechanics
> - **Acceleration minimizing**: Whittaker-Henderson filter, produces smooth velocities and accelerations, which is important for force estimations but blunts the peaks. 
> - **Kalman**: Used in countless applications, especially real-time. This simplified Kalman filter assumes constant acceleration with Gaussian process noise.
> - **OneEuro**: Simpler and even faster alternative to Kalman filter for real-time, but tends to blunt RoM. Analog to a 1st order Butterworth but with adaptive cut-off frequency. Zero-phase in our case
> - **GCV spline**: Automatically determines optimal cut-off frequency for each point, which is good when some move faster than others (eg fingers vs hips). The cut-off frequency determination can be buggy if the signal is a triangular wave + drift, for vertical hip coordinates in uphill gait for example. 
> - **LOESS**: Local low-degree polynomial smoothing.
> - **Gaussian**: Weighted moving average, with more weight on central points.
> - **Median**: Removes outliers (but not as well as the Hampel filter).
> - **Butterworth on speed**: Signal is differenciated, filtered, then integrated back. Preserves sharp movements, but can introduce an offset in the original signal.
> They can all be tuned with the parameters in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file.

> A **Hampel filter** can optionally be applied by setting `reject_outliers` to true. Rejects outliers that are outside of a 95% confidence interval from the median in a sliding window of size 7.

> [!TIP]
> Instead of, or in addition to filtering triangulated trc coordinates, you can also filter angle .mot files after inverse kinematics by setting `filter_ik = true` in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file.

Open a terminal in your project folder, [activate your environment](#activate-your-environment)., and run `ipython`:

```python
from Pose2Sim import Pose2Sim
Pose2Sim.filtering()
```

<img src="Content/P2S_filtering.png" width="760">




</br>

Check your filtration with the displayed figures, and visualize your .trc file in OpenSim. If your filtering is not satisfying, try and change the parameters in the [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file.

Output:\
<img src="Content/FilterPlot.png" width="760">

</br>

## Augment markers

> _**Use the [Stanford LSTM model](https://github.com/antoinefalisse/marker-augmentation) to estimate the position of 47 virtual markers.**_

> [!TIP]
> Marker augmentation tends to give a more stable, but less precise output. In practice, it is mostly beneficial when using fewer than 4 cameras. Skip if inverse kinematic results are not convincing.

> [!IMPORTANT]
> - Make sure that `participant_height` is correct in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file
> - `participant_mass` is mostly optional for IK
> - Only works with models estimating at least the following keypoints (e.g., not COCO):`[RHip, LHip, RKnee, LKnee, RAnkle, LAnkle, RHeel, LHeel, RSmallToe, LSmallToe, RBigToe, LBigToe]`
> - Will not work properly if missing values are not interpolated (i.e., if there are NaN values in the .trc file)

Open a terminal in your project folder, [activate your environment](#activate-your-environment)., and run `ipython`:

```python
from Pose2Sim import Pose2Sim
Pose2Sim.markerAugmentation()
```

<img src="Content/P2S_markeraugmentation.png" width="760">

</br>

## OpenSim kinematics
> _**Scale an OpenSim skeletal model to your participant and compute biomechanically accurate 3D joint angles using inverse kinematics.**_

> [!TIP]
> If you are not interested in muscles or having a flexible spine, set `use_simple_model` to true. This will make inverse kinematics at least 10 times faster.

This can be either done fully automatically within Pose2Sim, or manually within OpenSim GUI.

### Within Pose2Sim
> *Scaling and inverse kinematics are performed in a fully automatic way for each trc file.*\
> ***No need for a static trial!***
> 
> ​
> 
> Model scaling is done according to the mean of the segment lengths, across a subset of frames. We remove the frames where the average knee and hip flexion angles are above 90° (pose estimation is not precise when the person is crouching) and the 50% most extreme segment values (potential outliers).\
> Note: If the participant is mostly crouching or sitting, manually scale on a standing trial (see [next section](#within-opensim-gui)).
> 
> ​
> 
> The Pose2Sim OpenSim model is adapted from the Lifting Full-Body model with flexible spine by [Beaucage-Gauvreau (2019)](https://pubmed.ncbi.nlm.nih.gov/30714401/), including knee constraints by [Rajagopal (2016)](https://pubmed.ncbi.nlm.nih.gov/27392337/). 6 contact spheres per foot were added, a ball joint between the head and the torso was included, and joint limits were relaxed to allow for more extreme postures.\
> The optional simple model is identical, but computation is made much faster by using a rigid spine, no patella, and no muscles.


> [!TIP]
> In your Config.toml file:
> 
> - Set `use_simple_model = true` if you want IK to run 10-40 times faster. No muscles, no constraints (eg stiff spine and shoulders, no patella).
> - Set `filter_ik = true` if you want to filter angle results after IK with the parameters defined in the [filtering] section. Useful for force estimations if results are noisy.
> - set `use_augmentation = false` is you don't want to use the results with augmented marker (this is sometimes better).
> - Set `right_left_symmetry = false` if you have good reasons to think the participant is not symmetrical (e.g. if they wear a prosthetic limb).

Open a terminal in your project folder, [activate your environment](#activate-your-environment), and run `ipython`:

```python
from Pose2Sim import Pose2Sim
Pose2Sim.kinematics()
```

<img src="Content/P2S_kinematics.png" width="760">

<img src="Content/OpenSim_logs.png" width="760">

<img src="Content/OpenSim.JPG" width="380">

> [!NOTE]
> At that point, you should have produced the following files:
> 
> ```
> Pose2Sim_Project/
> ├── Config.toml
> ├── videos/
> ├── calibration/
> │   └── Calib.toml     # Calibration file, either converted or calculated
> ├── pose/              # 2D pose files
> ├── pose-sync/         # Synchronized 2D pose files
> ├── pose-3d/           # 3D marker trajectories, unfiltered and filtered (.trc files)
> ├── kinematics/        # OpenSim results
> │   ├── *_scaled.osim      # Scaled OpenSim model for each person
> │   ├── *.mot              # Joint angles for each trial, unfiltered and filtered (open with Excel or│OpenSim)
> │   └── opensim_logs.txt
> └── logs.txt          # Detailed logs of all the steps
> ```

> [!TIP]
> Visualize your animated skeleton in the Blender add-on or in OpenSim: `File -> Preview experimental data`.

Once you have the scaled model and the joint angles, you are free to go further!\
Ground reaction force estimation, inverse dynamics, muscle analysis, Moco optimization, etc.

<br>

### Within OpenSim GUI
If you are not fully satisfied with the results or on sitting or crouching trials, you can perform scaling and inverse kinematics in a more traditional way, with (or without) a static trial.

**Scaling**

1. Choose a time range where the 3D keypoints are particularly well reconstructed, or capture a static pose, typically an A-pose...
2. Open OpenSim.
3. **File -> Open Model:** Open the provided `Model_Pose2Sim_LSTM.osim` model from `Pose2Sim/OpenSim_Setup`.\
  ***Note:*** Here and below, replace 'LSTM' by any other model if needed, e.g. HALPE_26
4. **Tools -> Scale model -> Load:** Load the provided `Scaling_Setup_Pose2Sim_LSTM.xml` scaling file.
5. Replace the example .trc file with your own data.
6. Run
7. **File > Save Model:** Save the new scaled OpenSim model.

**Inverse kinematics**

1. **Tools -> Inverse kinematics -> Load:** Load the provided `IK_Setup_Pose2Sim_LSTM.xml` scaling file from `Pose2Sim/OpenSim_Setup`. 
2. Replace the example .trc file with your own data, and specify the path to your angle kinematics output file.
3. Run.
4. **Right click on the Model->Motions->Coordinates > Save As:** Save angle results


</br>

### Command line
Alternatively, you can use command-line tools:

<!-- - Take advantage of the full the OpenSim Python API. Run `ipython`:

See [there](https://simtk-confluence.stanford.edu:8443/display/OpenSim/Scripting+in+Python) for installation instructions (conda install may take a while).
Make sure to replace `py38np120` with your Python version (3.8 in this case) and with your numpy version (1.20 here).
```cmd
conda install -c opensim-org opensim-moco=4.4=py38np120 -y
```
If you run into a DLL error while importing opensim, open the file `<Pose2Sim-env>\Lib\opensim\__init__.py` and replace `conda`by `conda-meta` line 4. `<Pose2Sim-env>` location can be found with `conda env list`.\ -->

```python
import opensim
opensim.ScaleTool("<PATH TO YOUR SCALING OR IK SETUP FILE>.xml").run()
opensim.InverseKinematicsTool("<PATH TO YOUR SCALING OR IK SETUP FILE>.xml").run()
```

**N.B.:** You'll need to adjust the `time_range`, `output_motion_file`, and enter the absolute path (NOT the relative path) to the input and output `.osim`, `.trc`, and `.mot` files in your setup file.

You can also run other API commands. See [there](https://simtk-confluence.stanford.edu:8443/display/OpenSim/Common+Scripting+Commands#CommonScriptingCommands-UsingtheTools) for more instructions on how to use it.

<!--
- Open an Anaconda terminal in your OpenSim/bin directory, typically `C:\OpenSim <Version>\bin`.\
  ```cmd
  opensim-cmd run-tool <PATH TO YOUR SCALING OR IK SETUP FILE>.xml
  ```

- You can also run OpenSim directly in Python:
  ```python
  import subprocess
  subprocess.call(["opensim-cmd", "run-tool", r"<PATH TO YOUR SCALING OR IK SETUP FILE>.xml"])
  ```
-->

</br>

# All the parameters

> **All the Pose2Sim parameters**

> [!TIP]
> All the parameters are defined and documented in your [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml) file. You can also pass a dictionary to any Pose2Sim function to override the config parameters (see [Demonstration Part-4](#demonstration-part-4-go-further)).

<br>

<details>
   <summary><b>Project</b> (CLICK TO SHOW)</summary>

| Parameter | Default | Description |
|-----------|---------|-------------|
| `multi_person` | `false` | If `true`, all persons in the scene are analyzed. If `false`, only the person with the lowest reprojection error is kept. |
| `participant_height` | `'auto'` | Height of the participant(s) in meters. `'auto'`, a float (e.g. `1.72`), or a list of floats (e.g. `[1.72, 1.40]`). Only used for marker augmentation. |
| `participant_mass` | `70.0` | Mass of the participant(s) in kg. A float or a list of floats. Only used for marker augmentation and scaling; no impact on results unless you need to compute forces. |
| `frame_rate` | `'auto'` | Frame rate in fps. `'auto'` reads from video metadata, or defaults to 60 fps when working with images. |
| `frame_range` | `'auto'` | `'auto'`, `'all'`, or a range like `[10, 300]`. `'auto'` trims around frames with low reprojection error. If cameras are not synchronized, designates the frame range of the camera with the shortest recording. |
| `exclude_from_batch` | `[]` | List of trial paths to exclude from batch analysis, e.g. `['S00_P00_Participant/S00_P00_T00_StaticTrial']`. |

</details>


<br>

<details>
   <summary><b>Pose</b> (CLICK TO SHOW)</summary>

Pose estimation parameters.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `pose_model` | `'Body_with_feet'` | Skeleton model to use.<br>**With RTMLib:**<br> - `'Body_with_feet'` (HALPE_26, default), <br>- `'Whole_body_wrist'` (COCO_133_WRIST: body+feet+ 2 hand keypoints), <br>- `'Whole_body'` (COCO_133), <br>- `'Lower_body'` (Effectively runs HALPE_26. Later Pose2Sim stages ignore upper-body keypoints, recreate shoulder points: Hip + 0.53 m (Y direction) + 0.1 m (Hip-to-Hip direction), <br>- `'Body'` (COCO_17, Marker augmentation won't work, Kinematic analysis will), <br>- `'Hand'` (Hand_21), <br>- `'Face'` (FACE_106), <br>- `'Animal'` (ANIMAL2D_17). <br>⚠️ Only RTMPose is natively embeded in Pose2Sim. For all other pose estimation methods, you will have to run them yourself, and then refer to the documentation to convert the output files if needed<br>⚠️ For Face and Animal, use mode="""{dictionary}""", and find the corresponding .onnx model there https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose<br><br>**With MMPose:** `HALPE_26`, `COCO_133`, `COCO_17`, `CUSTOM`. See CUSTOM example at the end of the Config.toml file. <br>**With OpenPose:** `BODY_25B`, `BODY_25`, `BODY_135`, `COCO`, `MPII`. <br>**With MediaPipe:** `BLAZEPOSE`. <br>**With AlphaPose:** `HALPE_26`, `HALPE_68`, `HALPE_136`, `COCO_133`. <br>**With DeepLabCut:** `CUSTOM`. |
| `mode` | `'balanced'` | `'lightweight'`, `'balanced'`, or `'performance'`.<br>Can also be a `"""{dictionary}"""` to manually select detection and pose models (see [rtmlib](https://github.com/Tau-J/rtmlib)). Models can be local paths or URLs. Make sure `input_sizes` are within square brackets and in the **opposite order** from the model path (e.g. `[192,256]` for a `256x192` model). If your `pose_model` is not in `skeletons.py`, you may need to create your own.<br><br>**Examples:**<br>*Equivalent to `mode='balanced'`:*<br>`` """{'det_class':'YOLOX', 'det_model':'https://…/yolox_m_8xb8-300e_humanart-c2c7a14a.zip', 'det_input_size':[640,640], 'pose_class':'RTMPose', 'pose_model':'https://…/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip', 'pose_input_size':[192,256]}""" ``<br><br>*One-stage RTMO (requires `pose_model = 'Body'`):*<br>`` """{'pose_class':'RTMO', 'pose_model':'https://…/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip', 'pose_input_size':[640,640]}""" ``<br><br>*Animal pose estimation (marker augmentation won't work; custom OpenSim skeleton needed for IK):*<br>`` """{'pose_class':'RTMPose', 'pose_model':'https://…/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip', 'pose_input_size':[256,256]}""" `` |

| Parameter | Default | Description |
|-----------|---------|-------------|
| `det_frequency` | `4` | Run person detection only every N frames; bounding boxes are tracked in between. Higher values are faster but may miss detections. Can be as high as you want in simple uncrowded scenes, must be ≥ 1. |
| `device` | `'auto'` | Inference device: `'auto'`, `'CPU'`, `'CUDA'`, `'MPS'`, or `'ROCM'`. |
| `backend` | `'auto'` | Inference backend: `'auto'`, `'openvino'`, `'onnxruntime'`, or `'opencv'`. |
| `parallel_workers_pose` | `'auto'` | `'auto'`, an integer, or `false`. Spawns one worker per video, uses GPU if available. Requires `display_detection = false`, otherwise falls back to sequential. |
| `display_detection` | `true` | Show real-time pose estimation overlay. Set to `false` for parallel processing. |
| `overwrite_pose` | `false` | If `false`, skips pose estimation when results already exist. |
| `save_video` | `'to_video'` | `'to_video'`, `'to_images'`, `'none'`, or `['to_video', 'to_images']`. |
| `blur_faces` | `false` | Blur faces in saved videos/images. Ignored if `save_video` is `'none'`. |
| `output_format` | `'openpose'` | `'openpose'`, `'mmpose'`, `'deeplabcut'`, `'none'`, or a list. Only `'openpose'` is fully supported downstream. |
| `average_likelihood_threshold` | `0.5` | Detections are dropped when their average keypoint likelihood is below this threshold. |

| Parameter | Default | Description |
|-----------|---------|-------------|
| `tracking_mode` | `'sports2d'` | Person tracker used between frames: `'sports2d'` (fast, recommended) or `'deepsort'` (slower, harder to parametrize). |
| `predict_displacement` | `false` | If `true`, predicts each person's next position by linear extrapolation. Use for sustained straight-line motion (sprinting, cycling) or long occlusions. Avoid for sudden direction changes (basketball, hopping). |
| `match_by` | `'keypoints'` | How persons are matched across frames: `'keypoints'` (mean per-keypoint distance), `'centroid'` (distance between keypoint centroids), or `'bbox'` (1 − IoU of bounding boxes).<br>- Favor `'keypoints'` when people pass close to each other with distinct limb positions and limited frame-to-frame motion.<br>- Favor `'centroid'` in crowded scenes where people are very small (< 40 px).<br>- Favor `'bbox'` with `predict_displacement=true` for people of different sizes moving in a straight line with fast limb motion and large occlusions. |
| `max_distance_px` | `250` | Pixels. Maximum distance a person can jump from their previous position before being considered a new individual. Only used when `match_by` is `'keypoints'` or `'centroid'`. Increase if `predict_displacement=false`. |
| `min_iou` | `0.2` | Minimum IoU overlap between consecutive bounding boxes for two detections to be associated. Only used when `match_by='bbox'`. Lower it if `predict_displacement=false`. |
| `max_unseen_frames` | `100` | Maximum number of frames a person can be absent before the next detection passing by is assigned a new ID. |
| `deepsort_params` | `"""{'max_age':30, 'n_init':3, 'max_cosine_distance':0.3, 'max_iou_distance':0.8, 'embedder_gpu': True, 'embedder':'torchreid'}"""` | DeepSort hyperparameters as a `"""{dictionary}"""`. See [DeepSort docs](https://github.com/levan92/deep_sort_realtime) for details. Requires `uv pip install torch torchvision torchreid gdown tensorboard`. |
| `handle_LR_swap` | `false` | Not implemented yet. Will swap left/right labels if needed. |
| `undistort_points` | `false` | Not implemented yet. Undistorts 2D points before triangulation. |

</details>

<br>

<details>
   <summary><b>Synchronization</b> (CLICK TO SHOW)</summary>

| Parameter | Default | Description |
|-----------|---------|-------------|
| `synchronization_gui` | `true` | If `true`, opens an interactive player to set synchronization parameters manually. |
| `display_sync_plots` | `true` | Display cross-correlation plots. |
| `save_sync_plots` | `true` | Save cross-correlation plots to disk. |
| `keypoints_to_consider` | `'all'` | `'all'` to use every keypoint, or a list such as `['RWrist', 'RElbow']` to focus on points with a clear vertical motion. |
| `approx_time_maxspeed` | `'auto'` | `'auto'` to search the whole recording (might be slow), or a list of times in seconds (one per camera, eg `[10.0, 2.0, 8.0, 11.0] `) indicating when the sharpest vertical event occurs. |
| `time_range_around_maxspeed` | `2.0` | Seconds. Search window is `[approx_time_maxspeed ± time_range_around_maxspeed]`. |
| `likelihood_threshold_synchronization` | `0.4` | Keypoints with likelihood below this value are ignored during synchronization. |
| `filter_cutoff` | `6` | Low-pass filter cut-off frequency (Hz) applied before computing cross-correlation. |
| `filter_order` | `4` | Order of the low-pass filter applied before cross-correlation. |

</details>

<br>

<details>
   <summary><b>Calibration</b> (CLICK TO SHOW)</summary>

Take heart, calibration is not that complicated once you get the hang of it!

| Parameter | Default | Description |
|-----------|---------|-------------|
| `calibration_type` | `'convert'` | `'convert'` to import an existing calibration file, or `'calculate'` to compute from scratch. |

**[calibration.convert]**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `convert.convert_from` | `'qualisys'` | Source format: `'nokov'`, `'caliscope'`, `'qualisys'`, `'optitrack'`, `'vicon'`, `'opencap'`, `'easymocap'`, `'biocv'`, `'anipose'`, or `'freemocap'`. |
| `binning_factor` *(qualisys only)* | `1` | Usually `1`; set to `2` when filming at 540p with Qualisys. |

**[calibration.calculate]**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `save_debug_images` | `true` | Save images with clicked points (and their reprojections for extrinsic calibration). |

**[calibration.calculate.intrinsics]**

Camera properties, theoretically need to be calculated only once in a camera lifetime. Recommendations: 20 corners/markers minimum, but the board can be as small as A4/US-letter

| Parameter | Default | Description |
|-----------|---------|-------------|
| `board_type` | `'charuco'` | `'charuco'` or `'chess'`. Charuco is more robust to occlusions but very slightly less accurate (expect 0.5 px error instead of 0.2). |
| `corners_nb` | `[4, 7]` | `[rows-1, cols-1]` of *internal* corners on the checkerboard. |
| `square_size` | `60` | Size of one checkerboard square in mm. |
| `marker_resolution` *(charuco only)* | `5` | Resolution of the aruco marker (e.g. 4 for `'DICT_5X5_50'`, `'DICT_5X5_100'`, ...). |
| `show_detection_intrinsics` | `true` | Display detected corners during intrinsic calibration. |
| `overwrite_intrinsics` | `true` | If `false`, skips intrinsic calculation when results already exist. |
| `extract_every_N_sec` | `1` | If a video is provided, extract one frame every N seconds (can be < 1). |

**[calibration.calculate.extrinsics]**

Camera placements, need to be done before every session

| Parameter | Default | Description |
|-----------|---------|-------------|
| `extrinsics_method` | `'scene'` | `'scene'` OR `'chess_static'` OR `'charuco_static'` → Single-image calibration. OR `'charuco'` OR `'keypoints'` → Multi-image calibration, requires synchronized cameras. |
| `show_reprojection_error` | `true` | Display reprojection error after extrinsic calibration. |
| `calculate_extrinsics` | `true` | Set to `false` to skip extrinsic calculation. |
| `moving_cameras` | `false` | Not implemented yet. |

**[calibration.calculate.extrinsics.scene]**

Manually click on any point of know coordinates in the scene. Usually more accurate if points are spread out.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `object_coords_3d` | `[[-2.0, 0.3, 0.0], [-2.0, 0.0, 0.0], [-2.0, 0.0, 0.05], [-2.0, -0.3, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.05], [0.0, -0.3, 0.0]]` | List of `[X, Y, Z]` 3D coordinates (in **metres**, unlike intrinsics which are in mm!) of the points you will click on each camera image. Spread points as widely as possible for best accuracy. `[X,Y,Z]` becomes `[Z,X,Y]` in the TRC reference frame, and `[-Y,X,Z]` in the Blender one. |

**[calibration.calculate.extrinsics.static]** *(for `'chess_static'` OR `'charuco_static'`)*

Recommendations: Not recommended. The board needs to be seen by all cameras: if 'vertical', cameras can't circle around the scene; if 'horizontal', they need to be high enough to detect it. 

| Parameter | Default | Description |
|-----------|---------|-------------|
| `board_position` | `'vertical'` | `'vertical'` or `'horizontal'`. Not recommended: the board needs to be seen by all cameras; if `'vertical'`, cameras can't circle around the scene; if `'horizontal'`, they need to be high enough to detect it. |
| `corners_nb` | `[4, 7]` | `[H,W]` rather than `[w,h]`. |
| `square_size` | `60` | mm. `[h,w]` if square is actually a rectangle. |
| `marker_resolution` *(charuco only)* | `5` | Resolution of the aruco marker (e.g. 4 for `'DICT_5X5_50'`, `'DICT_5X5_100'`, ...). |

**[calibration.calculate.extrinsics.charuco]** *(Coming soon!)*

Requires synchronized camera. Uses a moving charuco board. Recommendations: The markers need to be large, but don't need to be numerous. Even a single one works.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `corners_nb` | `[4, 7]` | `[H,W]` rather than `[w,h]`. |
| `square_size` | `60` | mm. `[h,w]` if square is actually a rectangle. |
| `marker_resolution` | `5` | Resolution of the aruco marker (e.g. 4 for `'DICT_5X5_50'`, `'DICT_5X5_100'`, ...). |

**[calibration.calculate.extrinsics.keypoints]** *(Coming soon!)*

Requires synchronized cameras. Uses pose estimation of a person freely walking and waving arms in the scene.

</details>

<br>

<details>
   <summary><b>Person Association</b> (CLICK TO SHOW)</summary>

**Single person**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `likelihood_threshold_association` | `0.3` | Keypoints with likelihood below this value are ignored. |
| `reproj_error_threshold_association` | `20` | px. Maximum acceptable reprojection error for a person to be selected. |
| `tracked_keypoint` | `'Neck'` | Keypoint used to track the person of interest. Choose a stable point visible in all cameras (e.g. `'Neck'`, `'RShoulder'`). |

**Multi person**

If reconstruction_error_threshold too low or min_affinity too high: no correspondences will be found.\n
If reconstruction_error_threshold too high or min_affinity too low: wrong correspondences will be found. If one person is associated to several ones on a different view, only the first is kept

| Parameter | Default | Description |
|-----------|---------|-------------|
| `reconstruction_error_threshold` | `0.1` | metres. Maximum 3D reconstruction error for two detections to be considered the same person across cameras. |
| `min_affinity` | `0.2` | Correspondences with affinity below this value are discarded. Affinity is high when reconstruction error ≪ threshold. |

</details>

<br>

<details>
   <summary><b>Triangulation</b> (CLICK TO SHOW)</summary>

For each frame, each keypoint: if results are not good, we remove a camera and try again

| Parameter | Default | Description |
|-----------|---------|-------------|
| `reproj_error_threshold_triangulation` | `15` | px. Triangulated points with reprojection error above this threshold are rejected and a camera is removed for retry. |
| `likelihood_threshold_triangulation` | `0.3` | 2D detections with likelihood below this value are ignored for triangulation. |
| `min_cameras_for_triangulation` | `2` | Minimum number of cameras required to attempt triangulation. Triangulation is skipped for a given frame/keypoint if fewer cameras remain after filtering. |

| Parameter | Default | Description |
|-----------|---------|-------------|
| `predict_displacement` | `false` | If `true`, predicts each person's next 3D position by linear extrapolation before matching. Use for sustained straight-line motion or long occlusions; avoid for sudden direction changes. |
| `match_by` | `'keypoints'` | How persons are matched across frames in 3D: `'keypoints'` (mean per-keypoint distance) or `'centroid'` (distance between keypoint centroids).<br>- Favor `'keypoints'` when depth is reliable (multiview triangulation) and people may be close together.<br>- Favor `'centroid'` when depth is unreliable (monocular 3D, not yet supported in Pose2Sim). |
| `max_distance_m` | `1.0` | metres. Maximum distance a person can move between frames before being considered a new individual. |
| `max_unseen_frames` | `100` | Maximum number of consecutive frames a person can be absent before the next detection is assigned a new ID. |
| `interp_if_gap_smaller_than` | `20` | frames. Gaps smaller than this are interpolated; larger gaps are left as-is (or filled with `fill_large_gaps_with`). |
| `interpolation` | `'linear'` | Interpolation method for missing points: `'linear'`, `'slinear'`, `'quadratic'`, `'cubic'`, or `'none'`. |

| Parameter | Default | Description |
|-----------|---------|-------------|
| `remove_incomplete_frames` | `false` | If `true`, a frame is only kept when *all* keypoints have been successfully triangulated. |
| `sections_to_keep` | `'all'` | Which valid sections to retain: `'all'`, `'largest'`, `'first'`, or `'last'`. |
| `min_chunk_size` | `10` | frames. Minimum length of a consecutive valid section for it to be retained. |
| `fill_large_gaps_with` | `'last_value'` | How to fill gaps larger than `interp_if_gap_smaller_than`: `'last_value'`, `'nan'`, or `'zeros'`. |

| Parameter | Default | Description |
|-----------|---------|-------------|
| `show_interp_indices` | `true` | Print the frame indices that were interpolated for each keypoint. |
| `make_c3d` | `true` | Also save triangulated data as a `.c3d` file alongside the `.trc` file. |

</details>

<br>

<details>
   <summary><b>Filtering</b> (CLICK TO SHOW)</summary>

| Parameter | Default | Description |
|-----------|---------|-------------|
| `reject_outliers` | `true` | Apply a Hampel filter before any other filter. Rejects points outside a 95 % confidence interval from the median in a sliding window of 7 frames. Can be slow on long recordings. |
| `filter` | `true` | Apply the filter selected by `type` after outlier rejection. |
| `type` | `'butterworth'` | Filter to apply: `'butterworth'`, `'acc_minimizing'`, `'kalman'`, `'one_euro'`, `'gcv_spline'`, `'gaussian'`, `'LOESS'`, `'median'`, or `'butterworth_on_speed'`. |
| `display_figures` | `true` | Show filtering results as matplotlib figures. |
| `save_filt_plots` | `true` | Save filtering plots to disk. |
| `make_c3d` | `true` | Also save filtered data as a `.c3d` file. |

**[filtering.butterworth]** 

Most intuitive, standard biomechanics filter

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cut_off_frequency` | `6` | 3-6 Hz: Walking, slow movements; 6-15 Hz: Running, fast movements; 15+ Hz: Very fast and impulsive movements |
| `order` | `4` | Filter order. |

**[filtering.kalman]** 

Used in countless applications, especially real-time. This simplified Kalman filter assumes constant acceleration with Gaussian process noise

| Parameter | Default | Description |
|-----------|---------|-------------|
| `trust_ratio` | `500` | Ratio of measurement trust to process trust (≈ process noise / measurement noise). Higher values follow the data more closely. |
| `smooth` | `true` | Apply Kalman smoother (non-causal). Set to `false` for true real-time filtering. |

**[filtering.one_euro]** 

Simpler and even faster alternative to Kalman filter for real-time, but tends to blunt RoM. Analog to a 1st order Butterworth but with adaptive cut-off frequency. This one is zero-phase

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cut_off_frequency` | `4` | Hz. Base cut-off frequency, adapted by velocity. |
| `beta` | `1.5` | Velocity adaptation coefficient: `f_c = cut_off_frequency + beta × velocity`. |
| `d_cut_off_frequency` | `1.0` | Hz. Cut-off frequency for the derivative signal. |

**[filtering.gcv_spline]** 

Automatically determines optimal parameters for each point, which is good when some move faster than others (eg fingers vs hips)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cut_off_frequency` | `'auto'` | `'auto'` or an integer (behaves like Butterworth). `'auto'` is usually better unless the signal is too short or you got a triangular wave + drift (eg pelvis Y coordinates of a subject walking uphill) |
| `smoothing_factor` | `1.0` | ≥ 0. Values > 1 produce more smoothing; values < 1 follow the data more closely. Ignored when `cut_off_frequency != 'auto'`. |

**[filtering.acc_minimizing]** 

Whittaker-Henderson filter (acceleration-minimizing), produces smooth velocities and accelerations, which is important for force estimations but blunts the peaks; recommended for IK output

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cut_off_frequency` | `6` | Hz. |

**[filtering.loess]** 

Local low-degree polynomial smoothing

| Parameter | Default | Description |
|-----------|---------|-------------|
| `nb_values_used` | `5` | Number of neighbouring frames used in the local regression. |

**[filtering.gaussian]** 

Weighted moving average, with more weight on central points

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sigma_kernel` | `1` | Standard deviation of the Gaussian kernel in frames. |

**[filtering.median]** — Removes outliers (but not as well as the Hampel filter: see reject_outliers)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `kernel_size` | `3` | Size of the median filter window in frames (must be odd). |

**[filtering.butterworth_on_speed]** 

Signal is differenciated, filtered, then integrated back. Preserves sharp movements, but can introduce an offset in the original signal

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cut_off_frequency` | `10` | Hz. Cut-off frequency applied to the velocity signal. |
| `order` | `4` | Filter order. |

</details>

<br>

<details>
   <summary><b>Marker Augmentation</b> (CLICK TO SHOW)</summary>

> Requires at least the following markers: `[RHip, LHip, RKnee, LKnee, RAnkle, LAnkle, RHeel, LHeel, RSmallToe, LSmallToe, RBigToe, LBigToe]`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `feet_on_floor` | `false` | If `true`, markers are translated so that the feet touch the floor plane. Useful for ground reaction force or joint load estimation. |
| `make_c3d` | `true` | Also save augmented marker data as a `.c3d` file. |

</details>

<br>

<details>
   <summary><b>Kinematics</b> (CLICK TO SHOW)</summary>

Run OpenSim scaling and inverse kinematics

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_augmentation` | `true` | If `true`, uses the model with augmented markers. Set to `false` if augmentation did not improve results. |
| `use_simple_model` | `false` | If `true`, uses a simplified OpenSim model (no muscles, no constraints). More than 10× faster; stiff spine and ball-joint shoulders, suitable for most gait tasks. |
| `filter_ik` | `false` | If `true`, filters joint angle results after IK using the method defined in `[filtering]`. Recommended when force estimation is intended. |
| `ik_filter_type` | `'acc_minimizing'` | Filter type for IK output. Any type from `[filtering]` is accepted. |
| `make_bvh` | `true` | Save kinematics in bvh format in addition to osim and mot (for motion capture software). |


| Parameter | Default | Description |
|-----------|---------|-------------|
| `right_left_symmetry` | `true` | Set to `false` if the participant is not bilaterally symmetrical (e.g. if they wear a prosthetic limb). |
| `default_height` | `1.7` | metres. Fallback height used for model scaling if automatic height estimation fails. |
| `parallel_workers_kinematics` | `'auto'` | `'auto'`, an integer, or `false`. One worker per person (CPU only). Available in multi-person mode only. |
| `remove_individual_scaling_setup` | `true` | If `true`, per-person scaling setup XML files are deleted after use to avoid clutter. |


| Parameter | Default | Description |
|-----------|---------|-------------|
| `remove_individual_ik_setup` | `true` | If `true`, per-person IK setup XML files are deleted after use to avoid clutter. |
| `large_hip_knee_angles` | `90` | degrees. Hip and knee angles above this value are considered unreliable and excluded from scaling. |
| `trimmed_extrema_percent` | `50` | Percentage of the most extreme segment-length values removed before computing the mean for scaling. |

</details>

<br>

<details>
   <summary><b>Logging</b> (CLICK TO SHOW)</summary>

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_custom_logging` | `false` | Set to `true` when Pose2Sim is embedded in an application that already configures Python logging. |

</details>

<br>

# Utilities

> **A list of useful standalone tools**

We provide a list of standalone tools (see [Utilities](https://github.com/perfanalytics/pose2sim/tree/main/Pose2Sim/Utilities)), which can be either run as scripts, or imported as functions. Check usage in the docstring of each Python file. The figure below shows how some of these tools can be used to further extend Pose2Sim usage.

Open a terminal in your project folder, [activate your environment](#activate-your-environment), and try any of these. Type in `name_of_script.py -h` for more instructions on how to use them.

<img src="Content/Pose2Sim_workflow_utilities.jpg" width="760">

</br>

<details>
   <summary><b>Editing tools</b> (CLICK TO SHOW)</summary>
     <pre>
     
- [pose_editor.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/pose_editor.py)
Correct 2D keypoints produced by pose estimation. Flag suspect points based on low confidence, jumps, or disagreements with the other cameras. Edit their locations by manually dragging them, placing them where the other cameras see them, swapping them with the other side, or swapping them with another person. An edit can be propagated over the neighboring frames by increasing their weight. Can be run on a Pose2Sim folder or a single trial (in this case, flagging by disagreement with other cameras won't be available). See [this video](#pose-editor).

- [face_blurring.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/face_blurring.py)
Blurs or masks faces on a video.
    </pre>
</details>
 
<details>
  <summary><b>Converting pose files</b> (CLICK TO SHOW)</summary>
    <pre>

- [Mediapipe_to_pose_or_trc.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/Mediapipe_to_pose_or_trc.py)
Runs Mediapipe BlazePose on a video or a webcam stream, and saves coordinates in OpenPose (json), DeepLabCut (h5 or csv), or 3D trc format.

- [DLC_to_OpenPose.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/DLC_to_OpenPose.py)
Converts a DeepLabCut (h5) 2D pose estimation file into OpenPose (json) files.

- [AlphaPose_to_OpenPose.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/AlphaPose_to_OpenPose.py)
Converts AlphaPose single json file to OpenPose frame-by-frame files.
   </pre>
</details>

<details>
  <summary><b>Converting calibration files</b> (CLICK TO SHOW)</summary>
    <pre>

- [calib_from_image.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/calib_from_image.py)
Calibrate from a single image with known scene coordinates. Intrinsic parameters are optional.

- [calib_toml_to_easymocap.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/calib_toml_to_easymocap.py)
Converts an OpenCV .toml calibration file to EasyMocap intrinsic and extrinsic .yml calibration files.

- [calib_easymocap_to_toml.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/calib_easymocap_to_toml.py)
Converts EasyMocap intrinsic and extrinsic .yml calibration files to an OpenCV .toml calibration file.

- [calib_from_checkerboard.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/calib_from_checkerboard.py)
Calibrates cameras with images or a video of a checkerboard, saves calibration in a Pose2Sim .toml calibration file.
You should probably use Pose2Sim.calibration() instead, which is much easier and better.

- [calib_nokov_to_toml.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/calib_nokov_to_toml.py) 
Converts a Nokov XingYing .cal calibration file to the Pose2Sim .toml calibration file.
First run `pip install "pose2sim[nokov]"`.
Add `--opencv`, `--easymocap`, or `--text` for `Calib.yaml`, the `intri.yml` and `extri.yml` pair, or decoded `setup.txt`. 

- [calib_qca_to_toml.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/calib_qca_to_toml.py)
Converts a Qualisys .qca.txt calibration file to the Pose2Sim .toml calibration file (similar to what is used in [AniPose](https://anipose.readthedocs.io/en/latest/)).

- [calib_toml_to_qca.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/calib_toml_to_qca.py)
Converts a Pose2Sim .toml calibration file (e.g., from a checkerboard) to a Qualisys .qca.txt calibration file.

- [calib_toml_to_opencap.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/calib_toml_to_opencap.py)
Converts an OpenCV .toml calibration file to OpenCap .pickle calibration files.

- [calib_toml_to_opencap.py]( )
To convert OpenCap calibration tiles to a .toml file, please use Pose2Sim.calibration() and set convert_from = 'opencap' in [Config.toml](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Demo_SinglePerson/Config.toml).
   </pre>
</details>

<details>
  <summary><b>Plotting tools</b> (CLICK TO SHOW)</summary>
    <pre>

- [json_display_with_img.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/json_display_with_img.py)
Overlays 2D detected json coordinates on original raw images. High confidence keypoints are green, low confidence ones are red.

- [json_display_without_img.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/json_display_without_img.py)
Plots an animation of 2D detected json coordinates. 

- [trc_plot.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_plot.py)
Displays X, Y, Z coordinates of each 3D keypoint of a TRC file in a different matplotlib tab.
   </pre>
</details>

<details>
  <summary><b>Other trc tools</b> (CLICK TO SHOW)</summary>
    <pre>

- [c3d_to_trc.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/c3d_to_trc.py)
Converts 3D point data from a .c3d file to a .trc file compatible with OpenSim. No analog data (force plates, emg) nor computed data (angles, powers, etc.) are retrieved.

- [trc_to_c3d.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_to_c3d.py)
Converts 3D point data from a .trc file to a .c3d file compatible with Visual3D.

- [trc_desample.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_desample.py)
Undersamples a trc file.

- [trc_scale.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_scale.py)
Scale trc coordinates by a desired factor.

- [trc_rotate.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_rotate.py)
Rotate trc coordinates by 90° around an axis. You can either choose an axis to rotate around, or use one of the predefined conversions from and axis-up to another one.

- [trc_Zup_to_Yup.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_Zup_to_Yup.py)
Changes Z-up system coordinates to Y-up system coordinates.

- [trc_mot_filter.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_filter.py)
Filters trc or mot files. Available filters: Butterworth, Kalman, Butterworth on speed, Gaussian, LOESS, Median.

- [trc_gaitevents.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_gaitevents.py)
Detects gait events from point coordinates according to [Zeni et al. (2008)](https://www.sciencedirect.com/science/article/abs/pii/S0966636207001804?via%3Dihub).

- [trc_combine.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_combine.py)
Combine two trc files, for example a triangulated DeepLabCut trc file and a triangulated OpenPose trc file.

- [trc_from_mot_osim.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_from_mot_osim.py)
Build a trc file from a .mot motion file and a .osim model file.

- [bodykin_from_mot_osim.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/bodykin_from_mot_osim.py)
Converts a mot file to a .csv file with rotation and orientation of all segments.

- [osim_to_bvh.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/osim_to_bvh.py)
Exports OpenSim .osim models and .mot animations to rigged animations in the BVH MoCap format.

- [reproj_from_trc_calib.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/reproj_from_trc_calib.py)
Reprojects 3D coordinates of a trc file to the image planes defined by a calibration file. Output in OpenPose or DeepLabCut format.

- [trc_from_easymocap.py](https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/Utilities/trc_from_easymocap.py) 
Convert EasyMocap results keypoints3d .json files to .trc.

   </pre>
</details>

<br>


# Cite, Contribute, Validate

## How to cite

If you use this Pose2Sim, please cite [Pagnon et al., 2022b](https://doi.org/10.21105/joss.04362), [Pagnon et al., 2022a](https://www.mdpi.com/1424-8220/22/7/2712), or [Pagnon et al., 2021](https://www.mdpi.com/1424-8220/21/19/6530).
    
    @Article{Pagnon_2022_JOSS, 
      AUTHOR = {Pagnon, David and Domalain, Mathieu and Reveret, Lionel}, 
      TITLE = {Pose2Sim: An open-source Python package for multiview markerless kinematics}, 
      JOURNAL = {Journal of Open Source Software}, 
      YEAR = {2022},
      DOI = {10.21105/joss.04362}, 
      URL = {https://joss.theoj.org/papers/10.21105/joss.04362}
     }

    @Article{Pagnon_2022_Accuracy,
      AUTHOR = {Pagnon, David and Domalain, Mathieu and Reveret, Lionel},
      TITLE = {Pose2Sim: An End-to-End Workflow for 3D Markerless Sports Kinematics—Part 2: Accuracy},
      JOURNAL = {Sensors},
      YEAR = {2022},
      DOI = {10.3390/s22072712},
      URL = {https://www.mdpi.com/1424-8220/22/7/2712}
    }

    @Article{Pagnon_2021_Robustness,
      AUTHOR = {Pagnon, David and Domalain, Mathieu and Reveret, Lionel},
      TITLE = {Pose2Sim: An End-to-End Workflow for 3D Markerless Sports Kinematics—Part 1: Robustness},
      JOURNAL = {Sensors},
      YEAR = {2021},
      DOI = {10.3390/s21196530},
      URL = {https://www.mdpi.com/1424-8220/21/19/6530}
    }

<br>

### Acknowledgements:

- Supervised my PhD: [@lreveret](https://github.com/lreveret) (INRIA, Université Grenoble Alpes), and [@mdomalai](https://github.com/mdomalai) (Université de Poitiers).
- Post-doc at the [University of Bath (UK)](https://www.bath.ac.uk/).
- Former engineering position at [Forceteck](https://forceteck.com).
- Demo data from [@aaiaueil](https://github.com/aaiaueil) from Université Gustave Eiffel.
- Big thanks to [all the contributors](https://github.com/perfanalytics/pose2sim/graphs/contributors), past and to come! Big thanks to everyone who gave feedback and contributed to making this software program better, too.

</br>

## How to contribute and to-do list

> [!TIP]
> If you want to contribute to Sports2D or Pose2Sim, please see [this issue](https://github.com/perfanalytics/pose2sim/issues/40) or join the Discord community! [![Discord](https://img.shields.io/discord/1183750225471492206?logo=Discord&label=Discord%20community)](https://discord.com/invite/4mXUdSFjmt)

</br>

**Pose2Sim releases (details [here](https://github.com/perfanalytics/pose2sim/releases))**:

- [x] **v0.1** *(08/2021)*: Published paper
- [x] **v0.2** *(01/2022)*: Published code
- [x] **v0.3** *(01/2023)*: Supported other pose estimation algorithms
- [x] **v0.4** *(07/2023)*: New calibration tool based on scene measurements
- [x] **v0.5** *(12/2023)*: Automatic batch processing
- [x] **v0.6** *(02/2024)*: Marker augmentation, Blender visualizer
- [x] **v0.7** *(03/2024)*: Multi-person analysis
- [x] **v0.8** *(04/2024)*: New synchronization tool
- [x] **v0.9** *(07/2024)*: Integration of pose estimation in the pipeline
- [x] **v0.10 *(09/2024)*: Integration of OpenSim in the pipeline**
- [ ] v0.11: Graphical User Interface, Integration of Sports2D, Website with documentation
- [ ] v0.12: Monocular 3D pose estimation
- [ ] v0.13: Calibration based on keypoint detection, Handling left/right swaps, Correcting lens distortions, smarter single-person mode
- [ ] v0.14: Real-time Pose estimation, Person association, Triangulation, Filtering, IK frame by frame
- [ ] v1.0: First full release with most important features, code refactoring for performance and clarity

Run `uv pip install pose2sim --upgrade` to get the latest version!


</br>

**Main to-do list:**

- Graphical User Interface
- Self-calibration based on keypoint detection + Bundle adjustment + Calibration of moving cameras
- Get rid of the brute-force single-person mode, and instead automatically or manually select the persons of interest in multi-person mode.
- Real-time processing 3D kinematics
- Support ground reaction force, joint moments, muscle activation estimation
- 3D monocular solution
- Fix leg swaps
- Handle distortions
- Support animal pose estimation and kinematics (requires animal-specific model and skeleton definition for the kinematics part)

</br>

<details>
  <summary><b>Detailed GOT-DONE and TO-DO list</b> (CLICK TO SHOW)</summary>
    <pre>
       
&#10004; **Pose:** Support OpenPose [body_25b](https://github.com/CMU-Perceptual-Computing-Lab/openpose_train/tree/master/experimental_models#body_25b-model---option-2-recommended) for more accuracy, [body_135](https://github.com/CMU-Perceptual-Computing-Lab/openpose_train/tree/master/experimental_models#single-network-whole-body-pose-estimation-model) for pronation/supination.

&#10004; **Pose:** Support [BlazePose](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker) for faster inference (on mobile device).

&#10004; **Pose:** Support [DeepLabCut](http://www.mackenziemathislab.org/deeplabcut) for training on custom datasets.

&#10004; **Pose:** Support [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose) as an alternative to OpenPose.

&#10004; **Pose:** Define custom model in config.toml rather than in skeletons.py.

&#10004; **Pose:** Integrate pose estimation within Pose2Sim (via RTMlib).

&#9634; **Pose:** Support [MMPose](https://github.com/open-mmlab/mmpose), [SLEAP](https://sleap.ai/), etc.

&#9634; **Pose:** Optionally let user select the person of interest in single_person mode:
&nbsp; multiperson = true # true, or 'single_auto', or 'single_click'. 'single_auto' selects the person with lowest reprojection error, and 'single_click' lets the user manually select the person of interest.

&#9634; **Pose:** Implement [RTMPoseW3D](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose3d) and monocular 3D kinematics

&#9634; **Pose:** Directly reading from DeepLabCut .csv or .h5 files instead of converting to .json (triangulation, person association, calibration, synchronization...) 

&#9634; **Pose:** GUI help for DeepLabCut model creation.

<br>

&#10004; **Calibration:** Convert [Qualisys](https://www.qualisys.com) .qca.txt calibration file.

&#10004; **Calibration:** Convert [Optitrack](https://optitrack.com/) extrinsic calibration file.

&#10004; **Calibration:** Convert [Vicon](http://www.vicon.com/Software/Nexus) .xcp calibration file.

&#10004; **Calibration:** Convert [OpenCap](https://www.opencap.ai/) .pickle calibration files.

&#10004; **Calibration:** Convert [EasyMocap](https://github.com/zju3dv/EasyMocap/) .yml calibration files.

&#10004; **Calibration:** Convert [bioCV](https://github.com/camera-mc-dev/.github/blob/main/profile/mocapPipe.md) calibration files.

&#10004; **Calibration:** Easier and clearer calibration procedure: separate intrinsic and extrinsic parameter calculation, edit corner detection if some are wrongly detected (or not visible). 

&#10004; **Calibration:** Possibility to evaluate extrinsic parameters from cues on scene.

&#9634; **Calibration:** Automatic calibration based on [keypoints](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/cvi2.12130). Set world reference frame in the end.

&#9634; **Calibration:** Calibration of moving cameras. Detect or click points, and then track them for live calibration of moving cameras. Propose to click again when they are lost. Alternatively, use [DVPO](https://github.com/princeton-vl/DPVO) (see its implementation in [GVHMR](https://github.com/zju3dv/GVHMR/blob/main/hmr4d/utils/preproc/slam.py))

&#9634; **Calibration:** Support vertical checkerboard.

&#9634; **Calibration:** Calibrate cameras by pairs and compute average extrinsic calibration with [aniposelib](https://github.com/lambdaloop/aniposelib/blob/d03b485c4e178d7cff076e9fe1ac36837db49158/aniposelib/utils.py#L167). 

&#9634; **Calibration:** Fine-tune calibration with bundle adjustment.

&#9634; **Calibration:** Support ChArUco board detection (see [there](https://mecaruco2.readthedocs.io/en/latest/notebooks_rst/Aruco/sandbox/ludovic/aruco_calibration_rotation.html)).

&#9634; **Calibration:** Calculate calibration with points rather than board. (1) SBA calibration with wand (cf [Argus](https://argus.web.unc.edu), see converter [here](https://github.com/backyardbiomech/DLCconverterDLT/blob/master/DLTcameraPosition.py)). Set world reference frame in the end.

&#9634; **Calibration:** Convert [fSpy calibration](https://fspy.io/) based on vanishing point.

<br>

&#10004; **Synchronization:** Synchronize cameras on keypoint speeds.

&#10004; **Synchronization:** Synchronize in multi-person mode: click on the person to synchronize on.

<br>

&#10004; **Person Association:** Automatically choose the main person to triangulate.

&#10004; **Person Association:** Multiple persons association. 1. Triangulate all the persons whose reprojection error is below a certain threshold (instead of only the one with minimum error), and then track in time with speed cf [Slembrouck 2020](https://link.springer.com/chapter/10.1007/978-3-030-40605-9_15)? or 2. Based on affinity matrices [Dong 2021](https://arxiv.org/pdf/1901.04111.pdf)? or 3. Based on occupancy maps [Yildiz 2012](https://link.springer.com/chapter/10.1007/978-3-642-35749-7_10)? or 4. With a neural network [Huang 2023](https://arxiv.org/pdf/2304.09471.pdf)?

<br>

&#10004; **Triangulation:** Triangulation weighted with confidence.

&#10004; **Triangulation:** Set a likelihood threshold below which a camera should not be used, a reprojection error threshold, and a minimum number of remaining cameras below which triangulation is skipped for this frame. 

&#10004; **Triangulation:** Interpolate missing frames (cubic, bezier, linear, slinear, quadratic)

&#10004; **Triangulation:** Show mean reprojection error in px and in mm for each keypoint.

&#10004; **Triangulation:** Show how many cameras on average had to be excluded for each keypoint.

&#10004; **Triangulation:** Evaluate which cameras were the least reliable.

&#10004; **Triangulation:** Show which frames had to be interpolated for each keypoint.

&#10004; **Triangulation:** Solve limb swapping (although not really an issue with Body_25b). Try triangulating with opposite side if reprojection error too large. Alternatively, ignore right and left sides, use RANSAC or SDS triangulation, and then choose right or left by majority voting. More confidence can be given to cameras whose plane is the most coplanar to the right/left line.

&#10004; **Triangulation:** [Undistort](https://docs.opencv.org/3.4/da/d54/group__imgproc__transform.html#ga887960ea1bde84784e7f1710a922b93c) 2D points before triangulating (and [distort](https://github.com/lambdaloop/aniposelib/blob/d03b485c4e178d7cff076e9fe1ac36837db49158/aniposelib/cameras.py#L301) them before computing reprojection error).

&#10004; **Triangulation:** Offer the possibility to augment the triangulated data with [the OpenCap LSTM](https://github.com/stanfordnmbl/opencap-core/blob/main/utilsAugmenter.py). Create "BODY_25_AUGMENTED" model, Scaling_setup, IK_Setup. 

&#10004; **Triangulation:** Multiple person kinematics (output multiple .trc coordinates files). Triangulate all persons with reprojection error above threshold, and identify them by minimizing their displacement across frames.

&#9634; **Triangulation:** Pre-compile weighted_triangulation and reprojection with @jit(nopython=True, parallel=True) for faster execution.

&#9634; **Triangulation:** Offer the possibility of triangulating with Sparse Bundle Adjustment (SBA), Extended Kalman Filter (EKF), Full Trajectory Estimation (FTE) (see [AcinoSet](https://github.com/African-Robotics-Unit/AcinoSet)).

&#9634; **Triangulation:** Implement normalized DLT and RANSAC triangulation, Outlier rejection (sliding z-score?), as well as a [triangulation refinement step](https://doi.org/10.1109/TMM.2022.3171102).

&#9634; **Triangulation:** Track hands and face, and add articulated OpenSim hand.

<br>

&#10004; **Filtering:** Available filtering methods: Butterworth, Butterworth on speed, Gaussian, Median, LOESS (polynomial smoothing).

&#10004; **Filtering:** Implement Kalman filter and Kalman smoother.

&#9634; **Filtering:** Implement [smoothNet](https://github.com/perfanalytics/pose2sim/issues/29)

<br>

&#10004; **OpenSim:** Integrate better spine from [lifting fullbody model](https://pubmed.ncbi.nlm.nih.gov/30714401) to the [gait full-body model](https://nmbl.stanford.edu/wp-content/uploads/07505900.pdf), more accurate for the knee.

&#10004; **OpenSim:** Optimize model marker positions as compared to ground-truth marker-based positions.

&#10004; **OpenSim:** Add scaling and inverse kinematics setup files.

&#10004; **OpenSim:** Add full model with contact spheres ([SmoothSphereHalfSpaceForce](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1SmoothSphereHalfSpaceForce.html#details)) and full-body muscles ([DeGrooteFregly2016Muscle](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1DeGrooteFregly2016Muscle.html#details)), for [Moco](https://opensim-org.github.io/opensim-moco-site/) for example.

&#10004; **OpenSim:** Add model with [ISB shoulder](https://github.com/stanfordnmbl/opencap-core/blob/main/opensimPipeline/Models/LaiUhlrich2022_shoulder.osim).

&#10004; **OpenSim:** Integrate OpenSim in Pose2Sim.

&#10004; **OpenSim:** Do not require a separate scaling trial: scale on the 10% slowest frames of the moving trial instead, or take median scaling value.

&#9634; **OpenSim:** Implement optimal fixed-interval Kalman smoothing for inverse kinematics ([this OpenSim fork](https://github.com/antoinefalisse/opensim-core/blob/kalman_smoother/OpenSim/Tools/InverseKinematicsKSTool.cpp)), or [Biorbd](https://github.com/pyomeca/biorbd/blob/f776fe02e1472aebe94a5c89f0309360b52e2cbc/src/RigidBody/KalmanReconsMarkers.cpp))

<br>

&#10004; **GUI:** Blender add-on (cf [MPP2SOS](https://blendermarket.com/products/mocap-mpp2soss)), [Maya-Mocap](https://github.com/davidpagnon/Maya-Mocap) and [BlendOsim](https://github.com/JonathanCamargo/BlendOsim).

&#9634; **GUI:** Pose2Sim_Blender: Rig skeleton (see [Caliscope](https://github.com/mprib/caliscope/blob/7d8da5587a6f17e1f426ac2f8156d867cd32f00d/caliscope/post_processing/blender_tools.py#L39))

&#9634; **GUI:** App or webapp (e.g., with [gradio](https://www.gradio.app/playground), [Streamlit](https://streamlit.io/), or [Napari](https://napari.org/stable) ). Also see [tkinter](https://realpython.com/python-gui-tkinter) interfaces (or [Kivy](https://kivy.org/) if we want something nice and portable, or [Google Colab](https://colab.research.google.com/)). Maybe have a look at the [Deeplabcut GUI](https://github.com/DeepLabCut/DeepLabCut/) for inspiration.

&#9634; **GUI:** 3D plot of cameras and of triangulated keypoints.

&#9634; **GUI:** Demo on Google Colab (see [Sports2D](https://bit.ly/Sports2D_Colab) for OpenPose and Python package installation on Google Drive).

<br>

&#10004; **Demo:** Provide Demo data for users to test the code.

&#10004; **Demo:** Add videos for users to experiment with other pose detection frameworks

&#10004; **Demo:** Time shift videos and json to demonstrate synchronization

&#10004; **Demo:** Add another virtual person to demonstrate personAssociation

<br>

&#9634; **Tutorials:** Make video tutorials.

&#9634; **Doc:** Use [Sphinx](https://www.sphinx-doc.org/en/master), [MkDocs](https://www.mkdocs.org), or [github.io](https://docs.github.com/fr/pages/quickstart) (maybe better) for clearer documentation.

<br>

&#10004; **Pip package**

&#10004; **Batch processing** (also enable non-batch processing)

&#10004; **Catch errors**

&#10004;  Integrate [Sports2D](https://github.com/davidpagnon/Sports2D/) for OpenSim analysis from a single camera

&#9634; **Conda package** 

&#9634; **Docker image**

&#9634; **Real-time: Run Pose estimation, Person association, Triangulation, Kalman filter, IK frame by frame (instead of running each step for all frames)**

&#9634; Config parameter for non batch processing

<br>

&#9634; **Run from command line via click or typer**

&#9634; **Utilities**: Export other data from c3d files into .mot or .sto files (angles, powers, forces, moments, GRF, EMG...)

&#9634; **Utilities**: Create trc_to_c3d.py script

<br>

&#10004; **Bug:** calibration.py. FFMPEG error message when calibration files are images. See [there](https://github.com/perfanalytics/pose2sim/issues/33#:~:text=In%20order%20to%20check,filter%20this%20message%20yet.).

&#10004; **Bug:** common.py, class plotWindow(). Python crashes after a few runs of `Pose2Sim.filtering()` when `display_figures=true`. See [there](https://github.com/superjax/plotWindow/issues/7).

</pre>
</details>

</br>


## Validation studies

### Main findings

**Accuracy:**

- Typical errors on lower-body angles: 3–5°
- Weak spots: 
  - Ankle and foot angles
  - Transverse-plane angles, especially hip rotation
  - Systematic hip offsets (large errors but high correlations)
  - Elbow and wrist acceptable, but pronation/supination and shoulder angles are worse
  - Lack of detected points at the spine and the forefoot
  - Upside-down or sideways poses are not well detected
  - Positions and velocities are reliable, accelerations are underestimated compared with IMUs

<br> 

**Ideal setup:**

- Cameras: 
  - Placement matters more than quantity
  - Foot visibility is especially important. Hip rotation is what degrades the most when lowering camera number
  - Going from 8 to 4 cameras cost only about 1.5° of MAE
  - With 2 cameras, front or back pairs separated by 70–80° works best, same-quadrant pairs separated by 28° works worst
- Frame rate: High impact. Aim for at least 60 fps for dynamic tasks, and higher for impacts
- Compression: Low impact up to crf 30
- Resolution: Low impact down to SD
- Face blurring: Low impact. No impact if done with `blur_faces=True` since faces are blurred after pose estimation
- Calibration: Low impact (1 cm calibration error costs under 0.5°)

<br>


### Feel free to propose your own study!

In particular, we are lacking validation on:

- Sports2D in general
- Spatio-temporal parameters
- The impact of synchronization methods (Hardware vs. Clap/flash vs. Pose2Sim)
- The impact of calibration methods (Marker-based vs. Scene w/o intrinsics vs. Scene with intrinsics vs. Moving board vs. Keypoint-based)
- The impact of the pose model (OpenPose body_25/Body_25B, RTMPose Body_with_feet/Whole_body)
- The impact of marker augmentation vs. no marker-augmentation
- The impact of direct angle calculation vs. using a kinematic model (neutral or female/male)
- Multi-person analysis
- Acrobatic motion

Find the Sports2D validation studies [here](https://davidpagnon.github.io/Sports2D/#validation-studies).

<br>

### 2026

- *Kim, H., Kim, L., Ko, S., Norcross, M., Kim, K. M., & Chang, E. (2026). Validation of video-based motion capture for lower body and trunk kinematics with marker augmentation. Measurement in Physical Education and Exercise Science, 1–12. [https://doi.org/10.1080/1091367X.2026.2763492](https://doi.org/10.1080/1091367X.2026.2763492)*

  --> Segment angle errors for Lower-body and Trunk < 5° compared with marker-based results, except for the foot segment and vertical-axis angles. Comparable or better than OpenCap results. Used 4 GoPros @ 120 fps. Used the non-default Whole_body pose model and did not leverage OpenSim inverse kinematics.
  
  <img src="Content/website/Kim2026.png" width="760">

<br>

- *Shaver, B. K. (2026). Open-Source Markerless Motion Capture for Biomechanical Analysis in Clinical Settings: Validation and Practical Implementation of Pose2Sim (Master's thesis, University of Colorado at Denver). [https://www.proquest.com/openview/5f46fcc3574c1c6de01a6666990bcc29/1](https://www.proquest.com/openview/5f46fcc3574c1c6de01a6666990bcc29/1)*

  --> Most joint angles demonstrated good to excellent agreement with marker results (RMSE < 10°), except the ankle. However, the ankle's Pearson correlation was good so the error may be mostly due to a systematic offset. Conversely, hip showed high agreement but bad correlation. Results started to degrade when going from 11 to 3, especially at hip rotation. This study involved 20 people performing gait and stepping tasks with 11 GoPros @ 60 Hz.

  <img src="Content/website/Shaver2026.png" width="760">

<br>

- *Rozaire, et al. (2026). Agreement of markerless pose estimation with marker-based motion analysis for pediatric upper limb kinematics during daily living activities. HAL Science. [https://hal.science/hal-05738105/document](https://hal.science/hal-05738105/document)*

  --> Median errors for elbow flexion/extension, wrist flexion/extension, wrist deviation between -4.0° and 1.0°. Pronation/supination and shoulder angles were not as good. Used 8 RGB cameras @ 60 fps.

  <img src="Content/website/Rozaire2026.png" width="760">

<br>

- *Carretier, N., Beurienne, E., Beausejour, M.-H., et al. (2026). Validation of a markerless multi-camera pipeline for bouldering fall kinematics. Sensors, 26(2), 662. [https://doi.org/10.3390/s26020662](https://doi.org/10.3390/s26020662)*

  --> Excellent agreement on fall height and peak velocity during bouldering falls compared with Kinovea results. Underestimated accelerations compared to IMUs, especially at the ankle. Used 5 GoPRos @ 240 fps.

  <img src="Content/website/Carretier2026.png" width="760">

<br>

- *Zhao, X., Zhang, Y., & Graham, R. B. (2026). Influence of camera geometry on 3D joint angle estimation in markerless motion capture. Frontiers in Sports and Active Living, 8, 1850018. [https://doi.org/10.3389/fspor.2026.1850018](https://doi.org/10.3389/fspor.2026.1850018)*

  --> With 2 cameras, a front configuration with 69° separation yielded the best results with 4.8° RMSE across all joint angles. Back configuration with 81° separation also had comparable results. Same-quadrant configurations with 28° had the worst results, especially for ankle angles and hip rotations. Most importantly, foot and ankle visibility across the whole range of movement is key. 25 female athletes were involved across 5 tasks. Compared with an 8-camera @ 60 fps Theia3D setup.

  <img src="Content/website/Zhao2026.png" width="760">

<br>

- *Hardy, C., Fertray, E., Guillo, L., Pontonnier, C., & Hellier, P. (2026, June). Robustness of markerless biomechanical analysis using pose2sim: a sensitivity study on transmission and privacy constraints for cloud-based computation. In CVBW 2026-Computer Vision for Biomechanics Workshop at the 2026 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026). [https://inria.hal.science/hal-05611590/](https://inria.hal.science/hal-05611590/)*

  --> Joint angle MAE mostly remained under 2° when acting on the following parameters:
  Compression: Increasing crf from 20 to 30 has virtually no impact and decreases storage use by up to 10 times.
  Resolution: Decreasing from HD (1080 x 1920) to SD (720 x 1280) or even further has little impact, and decreases storage use by about 8 times.
  Audio: Don't take much space but can be removed.
  Camera number: 6 is generally a good camera number. Complex motions and occlusions require more, gait fewer.
  Face blurring: Preserves privacy with little impact on accuracy.
  Framerate: Framerates below 60 Hz lead to accuracy drops, especially for fast motions.

  <img src="Content/website/Hardy2026.png" width="760">

<br>

- *Delaplace, F., Piche, E., Chorin, F., & Zory, R. (2026). Calibrating markerless multi-camera motion capture from a single walk: accuracy against five reference calibrations and effect on joint angles. [https://hal.science/hal-05855397/](https://hal.science/hal-05855397/)*

  --> Automatic calibration using the recorded person as a target does not impact 3D reconstruction. Joint angle results are mostly unchanged (RMSE mostly < 1°). Marker errors were between 24-74 mm, mostly due to scaling errors. Will soon be integrated into Pose2Sim!

  <img src="Content/website/Delaplace2026.png" width="760">

<br>

### 2025

- *Muller, A., Boulaire, B., Chaumeil, A., Hagemeister, N., Dumas, R., & Robert, T. (2025). Comparison of marker-based and markerless motion analysis: robustness to camera reduction. Multidisciplinary Biomechanics Journal, 1. [https://mbj.episciences.org/en/articles/14481](https://mbj.episciences.org/en/articles/14481)*

  --> Using only 3 cameras ensured 100% marker reconstruction of a static T-pose, while at least 8 were required in the marker-based case. However, with only 2 cameras, the setup started becoming sensitive to camera positioning (errors < 1 cm) while errors remained below 1 mm with markers.

  <img src="Content/website/Muller2025.png" width="760">

<br>

- *Roinson, R., Hardouin, E., Karamanoukian, A., & Vignais, N. (2025). Markerless motion capture for biomechanical analysis of running: influence of number and configuration of cameras. Multidisciplinary Biomechanics Journal, 2(Sport biomechanics), 513-515 [https://mbj.episciences.org/en/articles/16200/download](https://mbj.episciences.org/en/articles/16200/download).*

  --> Camera placement matters more than quantity. Best RMSE were 8.5° (Hip), 6.0–6.3° (Hip), 6.2–6.9° (Ankle). 10 trials by 3 participants preforming 10 m overground running at 3 different speeds, recorded @ 60 fps

<br>

- *Papatiero, M. Valutazione dell'affidabilità di un approccio di markerless motion capture basato sull'AI: confronto tra Pose2Sim e Track on Field. https://thesis.unipd.it/handle/20.500.12608/91738*

  --> Pose2Sim required much shorter analysis times than using TrackOnField as no experienced operator is needed. Results are qualitative but consistent with the other system's, although it cannot be considered a ground truth. 8 GoPros @ 30 fps were used to record 3 tasks performed twice by 62 rugby and soccer players.

<br>

### 2024

- *Lin, Z.-Y., Lyu, B., Fernandez, J. C., Van Der Kruk, E., Seth, A., & Zhang, X. (2024). 3D kinematics estimation from video with a biomechanical model and synthetic training data. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops, 1441–1450. [https://doi.org/10.1109/CVPRW63382.2024.00151](https://doi.org/10.1109/CVPRW63382.2024.00151)*

  --> Tested Pose2Sim, OpenCap, and their system on several datasets. MAE_angle was 10.48° for Pose2Sim (OpenCap: 11.14°) and PA-MPJPE was 62.30 mm (OpenCap: 77.19).

<br>

- *Chaumeil, A., Muller, A., Dumas, R., & Robert, T. (2023/2024). Effect of a confidence-based weighted 3D point reconstruction for markerless motion capture with a reduced number of cameras. Computer Methods in Biomechanics and Biomedical Engineering: Imaging & Visualization, 11(7). [https://www.tandfonline.com/doi/full/10.1080/21681163.2023.2292067](https://www.tandfonline.com/doi/full/10.1080/21681163.2023.2292067)*

  --> Using Pose2Sim's likelihood-weighted triangulation reduces both average and maximum 3D reconstruction errors when fewer cameras are used. Large errors (> 4 cm) are significantly reduced, without slowing down calculation like volumetric triangulation does.

  <img src="Content/website/Chaumeil2023.jpg" width="760">

<br>

### 2022

- *Pagnon, D., Domalain, M., & Reveret, L. (2022). Pose2Sim: An end-to-end workflow for 3D markerless sports kinematics—Part 2: Accuracy. Sensors, 22(7), 2712. [https://doi.org/10.3390/s22072712](https://doi.org/10.3390/s22072712)*

  --> Mean lower-body joint angle errors averaged over all joint angles and DoF were between 1.9° and 5.3°. Upper-body errors were slightly larger. Evaluated for one single subject in walking, running, and cycling, using 8 synthetic cameras @ 30 fps.

  <img src="Content/website/Pagnon2022.png" width="760">

<br>

- *Pagnon, D., Domalain, M., Robert, T., Lahkar, B. K., Moussa, I., Saulière, G., ... & Reveret, L. (2022, August). A 3D markerless protocol with action cameras-Key performance indicators in boxing. In European College of Sport Science. [https://hal.science/hal-03790926/](https://hal.science/hal-03790926/)*

  --> Translations, velocities, and angles in elite boxing were in excellent agreement (CMC > 0.95) with marker-based data when using Qualisys cameras with perfect calibration and synchronization. Results remained excellent even with GoPros using Pose2SSim calibration and synchronization tools. Using the default OpenPose pose model slightly degraded accuracy. 8 GoPros @ 60 fps were used to record 3 elite boxers performing 2 tasks 6 times.

  <img src="Content/website/Pagnon2022b.png" width="760">

<br>

- *Pagnon, D., Domalain, M., & Reveret, L. (2022). Pose2Sim: An open-source Python package for multiview markerless kinematics. Journal of Open Source Software, 7(77), 4362. [https://doi.org/10.21105/joss.04362](https://doi.org/10.21105/joss.04362)*

  --> Software paper.

<br>

### 2021

- *Pagnon, D., Domalain, M., & Reveret, L. (2021). Pose2Sim: An end-to-end workflow for 3D markerless sports kinematics—Part 1: Robustness. Sensors, 21(19), 6530. [https://doi.org/10.3390/s21196530](https://doi.org/10.3390/s21196530)*

  --> Pose2Sim was robust to 1 cm calibration error (MAE < 0.5°), Image blur and compression (MAE between 0.9° and 1.7°), and using 4 cameras instead of 8 (MAE between 1.5° and 1.6°). Evaluated for one single subject in walking, running, and cycling, with synthetic cameras @ 30 fps.

  <img src="Content/website/Pagnon2021.png" width="760">

