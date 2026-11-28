# Models

## yunet_dyn.onnx

YuNet face detector (`face_detection_yunet_2023mar.onnx`) from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) ([Hugging Face mirror](https://huggingface.co/opencv/face_detection_yunet), commit `3cc26e7`), by Shiqi Yu and contributors.

**Modified:** the input is `[1, 3, H, W]` instead of the fixed `[1, 3, 640, 640]`, so a whole camera frame (padded to a multiple of 32) goes in unscaled. Each output's anchor count is `N` instead of fixed, and the stored intermediate shape annotations are removed. The weights and graph are unchanged; the model's own Reshape nodes already use `-1`.

MIT License

Copyright (c) 2020 Shiqi Yu <shiqi.yu@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## sface_int8bq.onnx

SFace face descriptor, block-quantized (`face_recognition_sface_2021dec_int8bq.onnx`: int8 weights in blocks of 64, dequantized to fp32 at load, 10.7 MB instead of 39 MB), from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) ([Hugging Face mirror](https://huggingface.co/opencv/face_recognition_sface), commit `3d70824`). SFace by Yaoyao Zhong; ONNX conversion by Chengrui Wang. Licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

**Modified:** the 29 dequantized weight tensors are removed from the graph's input list. The original still declares them as graph inputs (they are now produced by DequantizeLinear nodes), so onnxruntime refused to run it ("input 'conv_1_conv2d_weight' is missing in 'feeds'"). Two unused initializers (`pre_fc1_weight_shape`, `pre_fc1_bias_shape`) are removed too, so onnxruntime doesn't log warnings about them. Nothing else changed: on the same random input its descriptor is 0.9985 alike (cosine) to the fp32 model's.

## Loaded from CDNs (not stored here)

- **SFace int8** (`face_recognition_sface_2021dec_int8.onnx`, 9.9 MB, Apache-2.0), used by the OpenCV.js adapter, from the zoo's Hugging Face mirror pinned to commit `3d70824`. OpenCV runs this fully quantized model natively; it can't read the block-quantized one above.
- **BlazeFace full-range** detector (`blaze_face_full_range.tflite`, 1.1 MB, Apache-2.0), from Google's MediaPipe model storage (`storage.googleapis.com/mediapipe-models`, version 1).
