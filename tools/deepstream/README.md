# Independent DeepStream trial

Run on the Go2 Jetson Orin NX inside `/home/unitree/VLM_Go2`. The Windows Intel
PC can prepare code, but cannot measure this Jetson hardware path.

```bash
cd /home/unitree/VLM_Go2
python3 -B tools/deepstream/benchmark_frontend.py --inspect-only
python3 -B tools/deepstream/benchmark_frontend.py --repeats 20
python3 -B tools/deepstream/benchmark_frontend.py --variant gpu --repeats 20
```

The first command reports L4T, DeepStream, GStreamer and required plugins. It
does not install anything or modify drivers, power modes or system configuration.
Use a DeepStream release compatible with the robot's actual JetPack/L4T version;
the inspection must come before any installation decision.

The second command compares CPU JPEG-to-RGB decoding with a Jetson/DeepStream
path, using the existing four saved JPEGs. It alternates test order,
excludes warmup and records individual times, median, p95, hashes and dimensions.
Results and the GStreamer registry stay in `runtime/deepstream_compare/`.

On the tested JetPack 6.2.2 / DeepStream 7.1 system, the camera JPEGs decode as
YUV422. The working path is `jpegparse -> nvjpegdec -> nvvidconv -> NVMM RGBA ->
nvvideoconvert -> host RGBA -> videoconvert -> host RGB`. The final RGBA-to-RGB
strip is on CPU; this is not a zero-copy GPU tensor path. Direct RGB negotiation
failed, and a direct decoder-RGBA route returned black pixels and was rejected.
The benchmark checks dimensions and mean RGB differences and saves both outputs.

2026-11-30 result: 160 timed measurements, 20 per method per image. Pooled median
CPU full decode was 18.97 ms; the compatibility path was 20.16 ms. The follow-up
`--variant gpu` uses VIC for the YUV422 bridge and GPU for RGB conversion, without
CPU videoconvert. It measured 18.80 ms CPU vs 14.20 ms hardware/GPU pooled medians,
saving 4.60 ms. Forcing the YUV422 bridge onto GPU is unsupported in this installed
stack. See `results/deepstream_comparison/20261130/GPU_REPORT.md`. These frontend
results do not demonstrate a shorter end-to-end VLM recognition time.

This test does not open the camera, start a model, stop existing services or send
movement commands. No YOLO is involved. Original images and normal live entries
are preserved. No files from `/home/unitree/go2_slam_vlm` are used or modified.

Important: our SDK reader currently only checks JPEG headers and passes the
original JPEG to llama-server. CPU full decoding in this test is a diagnostic
reference, not the existing frontend workload. Hardware decoding may therefore
add work if inserted without redesigning that boundary. This benchmark cannot
demonstrate an improvement in Qwen's token generation or total recognition time.

After the microbenchmark, an end-to-end comparison must measure camera reception,
frame age, preprocessing, identical VLM requests, Decode, drawing and display
separately. Preserve source-frame identity when presenting boxes. Test accuracy
alongside latency before considering a live-pipeline change.

References:
- https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvjpegdec.html
- https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvvideoconvert.html
