# Bag extractor

Written by Maggie Wu ([@magi-wuu](https://github.com/magi-wuu), PR #22). Turns a ROS 2 recording into a session that
follows the [Data Standard](../../docs/data-standard.md): paired RGB and depth PNGs, `meta/` records and
`session.json`. It reads the bag with `rosbags`, so it needs no ROS install and works on Linux and macOS.

## Setup

```bash
./setup_env.sh --extras extract
conda activate model_farm
```

## Extract a recording

Copy the bag folder unchanged to `data/recordings/<session_id>/` (section 3), then:

```bash
farm extract data/recordings/20261201_pse5-hallway_r01 \
  --session 20261201_pse5-hallway_r01 --environment hallway --stride 15
farm validate data/datasets/20261201_pse5-hallway_r01
```

It writes `data/datasets/<session_id>/` and refuses a session that already exists. The session appears only when it
is complete and passes `farm validate`; an interrupted run leaves nothing behind. Add `--dry-run` to pair and count
without writing anything.

| Option | Default | Purpose |
| --- | --- | --- |
| `--session` | required | `<YYYYMMDD>_<location>_r<NN>`, no `_` in the location (section 2) |
| `--environment` | required | `hallway` or `tube_track` |
| `--stride` | `1` | Keep every Nth pair. At 30 Hz, `15` keeps 2 a second |
| `--start`, `--end` | whole bag | Seconds after the first RGB frame |
| `--limit` | all | At most this many samples |
| `--rgb-topic` | `/camera/camera/color/image_raw/compressed` | JPEG or PNG colour images |
| `--depth-topic` | aligned if recorded | See below |
| `--max-dt-ns` | `10000000` | Pairing tolerance, inclusive; at most 10 ms (section 4) |

Both image topics carry `sensor_msgs/msg/CompressedImage`, and each needs its `camera_info`. Depth uses the
`zstd_image_transport` layout with a Zstandard or gzip payload; anything else stops with an error.

## Depth is always aligned to RGB

The car's `car_data` preset records `/camera/camera/aligned_depth_to_color/image_raw/zstd` (the driver's
`align_depth.enable`), which is used when present. Older recordings only have
`/camera/camera/depth/image_rect_raw/zstd`: that depth is re-projected into the colour image here, using both
`camera_info` intrinsics and the camera's `/tf_static`. `session.json` says which (`aligned_by`).

## Pairing

Each RGB frame takes the depth frame nearest its `header.stamp`, within the tolerance. If two RGB frames want the
same depth frame, the closer one wins; ties prefer the earlier timestamp. A losing RGB frame is not rematched.
Only paired frames become samples; `session.json` counts the rest. Samples are numbered 0, 1, ... in time order.

## Output

```text
data/datasets/<session_id>/
  session.json                 camera, intrinsics, extrinsics, topics, pairing counts, extraction tool and stride
  rgb/<sample_id>.png          8-bit RGB
  depth/<sample_id>.png        16-bit millimetres, 0 = no return, at RGB size
  meta/<sample_id>.json        timestamps, pair_dt_ns (depth minus RGB), annotation records at `none`
```

Camera serial and firmware are not in the recording, so they are `null`.
