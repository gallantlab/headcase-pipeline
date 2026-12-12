# An automated pipeline to create subject-specific headcases for fMRI scanning

<img align="left" src="docs/headcase-image.jpg" width=300/>
This repository contains an automated pipeline to create subject-specific headcases for fMRI scanning. 

Headcases reduce subject motion (<a href="https://pubmed.ncbi.nlm.nih.gov/30639840/">Power et al., 2019</a>), increase subject's comfort, and facilitate consistent head positioning across multiple scanning sessions. 

The pipeline takes as an input a 3D model of the participant's head and generates STL files of the headcases for 3D printing. This pipeline has been  tested only with a [Structure Sensor](https://structure.io/structure-sensor-pro), but we think other sensors may be used.

Headcases can be generated for the following head coils: Siemens 32ch, Siemens 64ch, and Nova 32ch.

The pipeline is written in Python and uses [MeshLab](https://www.meshlab.net/) and [Blender](https://www.blender.org/). 
<br clear="left">

## Usage

The basic [Structure Scanner iOS app](https://apps.apple.com/us/app/scanner-structure-sdk/id891169722) can be used to scan a 3D model of the participant's head. For recommendations on how to scan the participant's head, see [this document](docs/glab_headcase_pipeline.md). From the Scanner app, the 3D model file (`Model.zip`) will need to be sent to an email address.

The pipeline can then be used to generate a headcase with

```bash
python make_headcase.py Model.zip Headcase.zip --headcoil s32
```

Several options are available, including whether the headcase should be split in two parts (front and back) or in four parts (front-top, front-bottom, back-top, back-bottom). Four parts (the default) can be printed more easily on most 3D printers, but they might require gluing together the top and bottom parts. To see all options, run

```bash
python make_headcase.py --help
```

### Checking the headcase before printing

Together with the headcase, the pipeline stores a QC report next to the output file (for example, `Headcase_qc.html`). **Open the report in a browser before printing the headcase.** The report shows

- the head model inside the headcase from six directions and on three slices, to check that the head is oriented correctly;
- interactive 3D views of the head model inside the headcase and of the generated parts, which can be rotated with the mouse. The parts are shown put back together around the head (with a slider to move them apart), so that the cuts and the imprint of the head can be checked. The report is a single file and the 3D views run in the browser, so no server or internet connection is needed (a recent browser with WebGL 2 is required). The models in the 3D views are simplified to keep the report small;
- the thickness of the headcase around the head, with the parts of the head that stick out of the headcase highlighted in red;
- the approximate size of the head (circumference, breadth, length), to be compared with a tape measure or caliper measurement of the participant. A large difference means that the scale of the 3D scan is wrong;
- the alignment score, and a list of warnings if any of the automatic checks fails.

The same warnings are printed in the terminal at the end of the pipeline. The location of the report can be changed with `--qc-report`, and the report can be disabled with `--no-qc-report`.

Note that the thresholds used by the automatic checks are heuristics: a report without warnings does not replace looking at the images.

### Automatic alignment

The head model is aligned to the headcase by fitting it to a statistical model of head shapes. By default the alignment is started from 25 different orientations of the head model, and the orientation with the best score is used. This allows the pipeline to recover from head models that are upside down or flipped front-back, at the cost of 1-2 additional minutes. To use only the original orientation of the head model (as in previous versions of the pipeline), pass `--alignment-starts 1`.

Vertices that fall outside the statistical head model (such as the shoulders, upper chest, or stray scanning pieces) are automatically downweighted so that extra parts captured in the scan do not pull the head out of position.

### Performing manual adjustments
The automatic pipeline should work well in most cases. However, if it's necessary to manually tune the alignment of the head model, it's possible to specify a working directory.

```bash
python make_headcase.py --workdir /path/to/workdir Model.zip Headcase.zip --headcoil s32
```

In this case, the intermediate files will be stored in the working directory and not deleted at the end. The intermediate files are 
- `01cleaned.ply` for the cleaned head model,
- `02aligned.stl` for the aligned head model, and
- `alignment.json` with the alignment scores and the 4x4 transformation matrix that maps `01cleaned.ply` onto `02aligned.stl`.

To manually refine the alignment, `02aligned.stl` can be loaded in blender with the desired headcase model (stored under the `stls` directory of this repository).
Finally, the headcase can be generated with

```bash
python make_headcase.py --headcoil s32 --generate-headcase-only /path/to/workdir/02aligned.stl Headcase.zip
```

A QC report is generated also in this case, so the manual alignment can be checked before printing.

## Running with Docker

We recommend running the pipeline with the Dockerfile provided in this repository.

First, the docker image needs to be built.

```bash
docker build --tag caseforge .
```

Then, the pipeline can be run with

```bash
docker run --rm caseforge:latest --help
```

To let docker see the folder containing the head 3D model, you will have to bind the folder inside the container. For example, if the head model is in `/tmp/test-headcase/model.zip`, the following command should be run

```bash
docker run --user=$(id -u):$(id -g) -v /tmp:/tmp -t --rm caseforge:latest \
  /tmp/test-headcase/model.zip \
  /tmp/test-headcase/case.zip
```

Note that the flag `--user=$(id -u):$(id -g)` is optional, and it is used to ensure that the generated zip file will have the same file ownership and permissions as your user (rather than the root user).


### Running with Docker on an ARM system (Mac M1/M2/M3)

To run the pipeline on an ARM system such as a Mac with M1/M2/M3 chip, you need to pass the `--platform linux/amd64` flag to all docker calls (see this [stackoverflow question](https://stackoverflow.com/questions/71040681/qemu-x86-64-could-not-open-lib64-ld-linux-x86-64-so-2-no-such-file-or-direc)). 

To build the docker image, run

```bash
docker build --platform linux/amd64 --tag caseforge .
```

To run the pipeline, use

```bash
docker run --platform linux/amd64 --rm caseforge:latest --help
```


## Manual installation

Python requirements are listed under `requirements.txt`, and can be installed with

```bash
pip install -r requirements.txt
```

We also provide a conda environment file. The environment was created on Ubuntu, so it might not work on other operating systems. 
The environment can be installed with 

```bash
conda env create -f conda-environment.yml --name headcase
```

The pipeline also requires

- Blender 2.79 (**Do not use newer versions of Blender, or the pipeline won't work.**)
- PyMeshLab (installed via `requirements.txt`)

## Common problems

- The participant's head is not aligned correctly inside the headcase (turned upside down, flipped front-back, etc.): the QC report will show this problem. It can be caused by a 3D model that covers too much of the participant's shoulders. To solve this problem, the head model can be modified in MeshLab or Blender to remove the shoulders. Alternatively, the participant's head can be scanned again with a tighter bounding box only around the head. Please refer to the [scanning recommendations](docs/glab_headcase_pipeline.md) for examples of the bounding box.
- The participant reports that the headcase is too tight, especially on the cheeckbones: this is a known problem that can occur for some participants. We are currently working on a solution for this problem. A potential solution is to increase the amount of expansion of the head model by passing a higher value to the `--expand-head-model` parameter. Please refer to the help message of `make_headcase.py` for more information.

## Running the tests

The tests can be run with `pytest tests`. They do not require Blender.

## Getting help

To get help or report problems, please open an [issue](https://github.com/gallantlab/headcase-pipeline/issues) on this github repository.
