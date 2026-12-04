# Third-party components

- `third_party/LLaMA-Factory`: source snapshot copied from the training server;
  upstream https://github.com/hiyouga/LLaMA-Factory, Apache-2.0. Its original
  LICENSE and copyright headers are retained. The server checkout had no Git
  metadata, so no upstream commit identifier is asserted.
- PyTorch / TorchVision: https://github.com/pytorch/vision. ImageNet-1K
  pretrained ResNet-50 V2 and ConvNeXt-Tiny V1 are downloaded from the official
  PyTorch model host. Check the upstream terms for pretrained assets.
- OpenCLIP: https://github.com/mlfoundations/open_clip, MIT. The frozen CLIP
  weights are OpenAI's original ViT-B/32 from its official model URL;
  https://github.com/openai/CLIP, MIT.
- RTMLib: https://github.com/Tau-J/rtmlib, Apache-2.0. RTMPose-m Body7 ONNX
  weights come from OpenMMLab's official download host. MMPose:
  https://github.com/open-mmlab/mmpose, Apache-2.0.
- SimpleBaseline2D (ResNet-50): COCO-pretrained MMPose heatmap estimator,
  `td-hm_res50_8xb64-210e_coco-256x192`. The pose backbone and heatmap head
  are frozen; only the downstream MLP is trained. MMPose 1.3.2 reference
  sources/configuration and original LICENSE are retained in
  `provenance/resnet_pose/upstream_reference/`. Those upstream files remain
  Apache-2.0 and are not relicensed under this project's MIT license.
  Algorithm paper: Xiao et al., "Simple Baselines for Human Pose Estimation
  and Tracking", ECCV 2018, https://arxiv.org/abs/1804.06208.
- Qwen3-VL model and adapter use remains subject to the corresponding base
  model terms. Base IDs: `Qwen/Qwen3-VL-8B-Instruct` and
  `Qwen/Qwen3-VL-30B-A3B-Instruct`. Large base-model tensors are not bundled.

Official download URLs and full SHA-256 values are recorded in
`provenance/weights_manifest.json`. The local release package contains no
pretrained, adapter, or classifier tensors. Reproduction downloads are to be
performed on the training server; all model weights stay on that server.

- Ultralytics YOLO: https://github.com/ultralytics/ultralytics. The detector
  environment recorded version 8.3.220. Ultralytics uses AGPL-3.0 / enterprise
  licensing; its terms remain applicable. No Ultralytics model weights or
  third-party package source are bundled in this repository.
