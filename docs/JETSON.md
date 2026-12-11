# Porting to a Jetson: NOT RUN

**No Jetson hardware was available. Nothing in this file has been executed.** These are working notes on
how the ONNX detector would be taken to a Jetson Orin Nano, written from the vendor's documented tools,
not from experience with this repo on a device. Expect to adjust them.

## Plan

1. Export on any machine: `camlidar export` produces `models/yolov8n.onnx` (static 640x640, opset 17,
   FP32). The same file feeds ONNX Runtime on CPU (measured in the README) and TensorRT.
2. On the device (JetPack with TensorRT installed), build an FP16 engine from the ONNX file:

   ```bash
   /usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --saveEngine=yolov8n_fp16.engine --fp16
   ```

   `trtexec` also reports GPU latency; that, not the CPU numbers in this repo, would be the first
   figure worth quoting. Engines are tied to the GPU and TensorRT version they were built on, so build
   on the device.
3. Replace `OnnxPersonDetector`'s session with a TensorRT runtime (or use ONNX Runtime's TensorRT
   execution provider). `letterbox` and `decode` are framework-independent and unit-tested; only the
   `session.run` line changes.
4. Accuracy: compare FP16 detections with the FP32 ONNX output on a validation set before trusting the
   speed-up. INT8 would need a calibration set.
5. Telemetry: `camlidar.telemetry.read_thermal` reads `/sys/class/thermal/thermal_zone*/temp`, which is
   where Jetson boards expose temperatures. Whether throttling shows up there, and at what readings,
   has to be checked on the device. Power mode (`nvpmodel`) changes clocks and therefore latency; record
   it with any benchmark.
6. Containers: the base image has to match the JetPack (L4T) release. No Jetson Dockerfile is provided
   because one could not be built or tested here.

## What would need building that does not exist in this repo

- A real camera and lidar source (ROS2 bag, vendor SDK or a dataset adapter) and the extrinsic and
  intrinsic calibration for it.
- Time synchronisation between the sensors; the simulator assumes none is needed.
- Ego-motion compensation if the platform moves; the tracker assumes a static frame.
