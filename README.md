# OpenCV armor video homework

The program detects pairs of bright blue light bars, draws the armor ROI and
four corner points, and estimates the outward normal with `solvePnP`. It writes
every input frame to an MP4 output; frames without a paired detection remain
unchanged.

## Build and run

```sh
cmake -S . -B build-opencv
cmake --build build-opencv
./build-opencv/armor_detect input.mp4 output.mp4
```

The detector is tuned for blue armor. The pose calculation uses estimated
camera intrinsics (`fx = fy = image width`, principal point at the image
center) and assumes zero lens distortion. The four light-bar axis endpoints
are modeled as a 135 mm by 55 mm rectangle, an estimate for a small armor
plate. Replace these values with calibration data and measured dimensions for
accurate pose results.

Sample files: [input video](videos/input.mp4) and
[annotated output](videos/annotated.mp4).