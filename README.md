# Visual-Hull-based-3D-Human-Shape-Capture-Evaluation
Experimental Characterization of Temporal and Geometric  Accuracy in Visual Hull-Based Human Shape and Motion  Capture Using Synchronized Multi-Camera Vision, submitted to Sensors (under review)

## Overview
A dedicated 3D capturing system using 28 global-shutter genlock synchronized cameras is developed (Figure 1). A set of sample images is a static manequine captured by the system (Figure 2). A set of corresponding silhouettes is used for analysis (Figure 3). The results of Visual Hull (VH or SfS: Shape from Silhouette) 3D human mesh (output filename: Model3D.obj) were shown as Figure 4. This repository includes the source code of VH.

## Requirements
python
- numpy
- mcubes

## Preprocessing
Camera calibration of each cameras needs to be conducted in advance. The internal parameter matrix, rotation matrix, translation vector, and projection matrix obtained were saved in the "Calibration" folder. The filenames of each matrices or vector are as follows: "CIM.txt" - internal parameter matrix, "Rot.txt" - rotation matrix, "Trans.txt" - translation vector, "P.txt" - projection matrix. Before camera calibration conducted, Lens distortion  needs to be perfectly corrected if needed.

## Usage
python VisualHull_rapid_rev.py

## Application example
The results of a reconstructed VH 3D human meshes during walking and running sequences were shown as Figure 5.

## License
MIT license

## Figures
<figure>
  <img src="./src/Figure1.jpg" width = "986" alt="all" />
  <figcaption>Figure 1</figcaption>
</figure>


<img src="./src/Figure2.jpg" width = "986" alt="all" />
Figure 2

<img src="./src/Figure3.jpg" width = "986" alt="all" />
Figure 3

<img src="./src/Figure4.jpg" width = "986" alt="all" />
Figure 4

<img src="./src/Figure5.jpg" width = "986" alt="all" />
Figure 5
