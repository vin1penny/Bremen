# VideoPose3D model dependency

`model.py` and `LICENSE` are unmodified upstream files from
https://github.com/facebookresearch/VideoPose3D at commit
`1afb1ca0f1237776518469876342fc8669d3f6a9`.

Copyright Facebook, Inc.; distributed under CC BY-NC 4.0 (see LICENSE).
The surrounding adapter is in `football_pose/lifting_backend.py`.

Paper: Pavllo et al., *3D human pose estimation in video with temporal convolutions
and semi-supervised training*, CVPR 2019, https://arxiv.org/abs/1811.11742.

The supported checkpoint is the official COCO-input/Human3.6M-output model:
https://dl.fbaipublicfiles.com/video-pose-3d/pretrained_h36m_detectron_coco.bin
SHA-256: `d3219e005b50591f694da5cbaf6849f060d6b2cf895864a779f8a992ac63a232`.
Weights are downloaded separately and remain outside Git under `models/`.
