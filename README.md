# PISCO Development Tools

This repository provides a set of development tools to facilitate and extend the usage of [PISCO](https://github.com/taco-group/PISCO) for instance-level video editing and simulation tasks.

### Supported Features

- [x] Video Instance Extraction  
- [x] Video Instance Removal  
- [x] Video Instance Insertion with Sparse Control  
- [ ] Video Instance Insertion with Dense Control  
- [ ] Usage Tutorial  

---

## Installation

Please install the required dependencies for each service by following the corresponding repositories:

- **PISCO core services**:  
  https://github.com/taco-group/PISCO

- **SAM3 service**:  
  https://github.com/facebookresearch/sam3

- **Depth estimation service (Depth-Anything-3)**:  
  https://github.com/ByteDance-Seed/Depth-Anything-3

After installation, update the following configuration files to match your local environment and hardware setup:

- `pisco_service/config.yaml`
- `backend/config.yaml`

---

## Starting Backend and SAM3 Service

By default, the PISCO service uses the following GPU assignments:

- `cuda:0` for instance removal  
- `cuda:1` for the standard (1.3B) model  
- Remaining GPUs (e.g., `cuda:2–7`) for the advanced (14B) model  

To change this behavior, please modify `pisco_service/config.yaml`.

If `cuda:0` and `cuda:1` are already occupied, we recommend launching the backend and depth services using GPUs with index ≥ 2 via `CUDA_VISIBLE_DEVICES`.

**Example: start backend with SAM3**
```bash
CUDA_VISIBLE_DEVICES=2 conda run -n sam3 python -m backend.main
```

### Start depth service for depth estimation

```bash
CUDA_VISIBLE_DEVICES=2 conda run -n DA3 python -m depth_service.main
```

### Start PISCO service for Instance Removal and PISCO Instance Insertion

```bash
CUDA_VISIBLE_DEVICES=0,1,3,4,5,6,7 conda run -n pisco python -m pisco_service.main
```

### Acknowledgments

This repository builds upon and integrates the following excellent projects:
- [Diffsynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
- [sam3](https://github.com/facebookresearch/sam3)
- [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3)

The instance removal model is heavily inspired by [ROSE](https://github.com/Kunbyte-AI/ROSE).

We sincerely thank the authors for their outstanding contributions to the community.