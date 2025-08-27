# Machine Learning Techniques Final Project

## Team Members
- Nicolas Laverde Manotas
- Melissa Robles Carmona
- Johan Rodriguez Portela

## Project Overview
This project consists of developing a text-to-3D mesh workflow specialized in biomedical meshes. To see details of the initial proposal, it is recommended to read the [research proposal](proposal.pdf). For details about results and complete theoretical framework, it is recommended to read the [research article](article.pdf).

## Repository Structure
The repository is divided into 2 execution segments:

### 1. Dataset Generation
Contains the csv, scripts and notebooks necessary to generate the training dataset. This can be found in the [dataset](dataset) folder.

### 2. Model Training
Contains the scripts and notebooks necessary to train the text-to-mesh model, as well as deploy the model to generate meshes not seen in training. All of this is found in the [project](project) folder.

## General Requirements
The project was made on a machine compatible with CUDA 12.2 and pytorch >= 2.2.0. In terms of hardware, a GPU with at least 6 GB of VRAM is required.
