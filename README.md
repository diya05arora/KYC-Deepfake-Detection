 
# Multimodal Agent-Based Deepfake Detection for Video KYC

An intelligent multi-agent system designed to detect deepfake videos and virtual camera injection attacks in Video-based Know Your Customer (KYC) verification.

## Overview

With the increasing sophistication of generative AI, deepfake videos pose a growing security risk to remote identity verification systems. Traditional visual deepfake detection methods may not be sufficient to identify all forms of attacks, particularly when attackers inject prerecorded or manipulated videos through virtual camera software.

This project proposes a **multimodal, multi-agent framework** that analyzes video authenticity from three complementary perspectives:

- **Visual Analysis:** Examines facial and visual inconsistencies to identify potential deepfakes.
- **rPPG Analysis:** Analyzes remote photoplethysmography (rPPG) signals to identify physiological inconsistencies.
- **Capture Integrity Analysis:** Examines the video capture pipeline to identify virtual camera injection and distinguish physical camera input from virtual video streams.

A central orchestrator integrates the outputs of all three agents to produce a final KYC authenticity decision.

## System Architecture

The system consists of three specialized agents coordinated by a central orchestrator.

### 1. Visual Deepfake Detection Agent

Analyzes the visual characteristics of the input video to identify signs of facial manipulation and deepfake generation.

- Extracts visual information from video frames.
- Examines facial features and potential visual inconsistencies.
- Produces a prediction indicating the likelihood of visual manipulation.

### 2. rPPG-Based Detection Agent

Uses remote photoplethysmography (rPPG) to analyze subtle physiological signals present in facial videos.

- Extracts facial regions from video frames.
- Analyzes subtle temporal color variations associated with blood volume pulse (BVP) signals.
- Examines physiological consistency across video frames.
- Uses rPPG-based features to distinguish genuine facial recordings from potentially manipulated or synthetic videos.

### 3. Capture Integrity Agent

Focuses on detecting attacks occurring at the video acquisition and capture stage.

Unlike traditional deepfake detectors, this agent examines whether the incoming video originates from a physical camera or has been injected through a virtual camera pipeline.

- Examines video capture characteristics and stream-level signals.
- Identifies potential virtual camera injection.
- Helps distinguish genuine camera input from prerecorded or externally injected video streams.

This agent addresses a different attack surface from visual deepfake detection: **the integrity of the video capture process itself.**

## Multi-Agent Orchestration

The three agents operate as specialized components of a centralized decision-making system.

The orchestrator:

1. Receives the outputs from the Visual, rPPG, and Capture Integrity agents.
2. Collects their predictions, confidence scores, and available evidence.
3. Handles unreliable or unavailable agent outputs.
4. Combines the available evidence using a weighted fusion mechanism.
5. Produces a final authenticity decision for the KYC session.

The architecture allows multiple independent signals to contribute to the final decision instead of relying on a single detection model.

## Workflow

```text
                 Input Video
                      |
                      v
               Multi-Agent System
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Visual       rPPG       Capture
       Agent        Agent     Integrity
                                Agent
          |           |           |
          +-----------+-----------+
                      |
                      v
             Central Orchestrator
                      |
                      v
              Evidence Aggregation
                      |
                      v
               Final KYC Decision
                      |
                +-----+-----+
                |           |
               REAL        FAKE
```

## Tech Stack

- **Programming Language:** Python
- **Computer Vision:** OpenCV
- **Deep Learning:** PyTorch
- **Signal Processing:** rPPG / BVP feature extraction
- **Video Processing:** FFmpeg
- **Development Environment:** Python virtual environments

## Installation and Setup

The agents use separate Python environments to accommodate their individual dependency requirements.

### 1. Clone the Repository

```bash
git clone https://github.com/diya05arora/KYC-Deepfake-Detection.git

cd KYC-Deepfake-Detection
```

### 2. Create Virtual Environments

```bash
py -3.12 -m venv visual_env

py -3.13 -m venv rppg_env313

py -3.13 -m venv agent3_env
```

### 3. Install Dependencies

**Visual Agent**

```bash
.\visual_env\Scripts\python.exe -m pip install -r requirements\visual.txt
```

**rPPG Agent**

```bash
.\rppg_env313\Scripts\python.exe -m pip install -r requirements\rppg.txt
```

**Capture Integrity Agent**

```bash
.\agent3_env\Scripts\python.exe -m pip install -r requirements\capture_integrity.txt
```

## Project Objectives

- Build a multimodal approach to deepfake detection for Video KYC.
- Combine visual and physiological signals for improved authenticity assessment.
- Detect virtual camera and video stream injection attacks.
- Integrate specialized detection agents into a unified decision-making framework.
- Explore how complementary detection mechanisms can improve the reliability of remote identity verification.

## Future Scope

- Improve detection robustness against evolving generative AI techniques.
- Expand testing across different physical and virtual camera configurations.
- Explore real-time multimodal inference.
- Improve agent coordination and evidence-based decision-making.

---

*This project explores a multi-layered approach to securing digital identity verification against deepfake and virtual camera injection attacks.*
