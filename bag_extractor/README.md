# Bag extractor

Export RGB and depth frames from a ROS 2 MCAP file or bag directory, then pair
the exported frames by capture timestamp. Run the commands below from the
repository root. Python 3.12 is the tested environment.

## Setup

```bash
conda create -n bag-extractor python=3.12 pip
conda activate bag-extractor
python -m pip install -r bag_extractor/requirements.txt
```

Run `conda activate bag-extractor` again when opening a new terminal. The tool uses `rosbags` to
read recordings directly and works on macOS and Linux without a ROS installation.

## Extract a recording

Replace the input path with your recording's location. The output path is a
directory of your choice.

```bash
python bag_extractor/extract.py \
  /path/to/recording_20261105_193240 \
  src/data/extracted/recording_20261105_193240
```

To export at most five frames from each stream, use a separate output directory
and add `--limit 5`.

```bash
python bag_extractor/extract.py \
  /path/to/recording_20261105_193240 \
  src/data/extracted/recording_20261105_193240_preview \
  --limit 5
```

The output directory must be new. If you see `FileExistsError`, choose another
output directory. An interrupted extraction can leave a partial directory too.
Omit `--limit` to export all frames. A limit applies independently to each stream,
so five frames per stream can produce fewer than five valid pairs.

## Topics and options

Both input topics must carry `sensor_msgs/msg/CompressedImage` messages.

| Option | Default | Purpose |
| --- | --- | --- |
| `--rgb-topic` | `/camera/camera/color/image_raw/compressed` | JPEG/PNG color images |
| `--depth-topic` | `/camera/camera/aligned_depth_to_color/image_raw/zstd` | Transport header plus compressed `16UC1` depth pixels |
| `--limit` | All frames | Maximum exported frames per stream |
| `--max-dt-ns` | `10000000` | Maximum pairing difference in nanoseconds, inclusive (10 ms) |

Depth decoding supports Zstandard and gzip payloads in the transport layout.
The tested recording uses gzip inside its `zstd` topic. Unsupported depth
encodings raise an error. Both requested topics must contain messages of the supported type. These checks
run before creating the output directory.

## Choose aligned depth

The default depth topic is
`/camera/camera/aligned_depth_to_color/image_raw/zstd`. Record it with the
RealSense driver's `align_depth.enable` enabled so depth pixels correspond to
RGB pixels.

Older recordings may contain only
`/camera/camera/depth/image_rect_raw/zstd`. Select that explicitly to export
the original depth camera view.

```bash
python bag_extractor/extract.py \
  /path/to/recording_20261105_193240 \
  src/data/extracted/recording_20261105_193240_raw_depth \
  --depth-topic /camera/camera/depth/image_rect_raw/zstd
```

Raw depth uses the depth camera's intrinsics and viewpoint. Timestamp pairing
matches capture times. Converting raw depth into the RGB view requires camera
calibration and spatial registration. The extractor preserves the selected
stream's geometry. Older raw-depth bags require the explicit override above.

The extractor also supports module invocation from the repository root.

```bash
python -m bag_extractor.extract /path/to/bag /path/to/new-output
```

## Output

```text
recording_20261105_193240/
├── rgb/
├── depth/
├── frames.csv
└── pairs.csv
```

- `rgb/` contains 8-bit RGB PNGs.
- `depth/` contains 16-bit unsigned PNGs preserving the decoded pixel values.
  Verify the recording's depth scale before converting those values to metres.
- `frames.csv` lists every exported frame's stream, relative filename, capture
  timestamp, bag timestamp, camera frame ID, and source format.
- `pairs.csv` lists matched RGB/depth filenames, their capture timestamps, and
  `pair_dt_ns`, calculated as depth time minus RGB time. Negative values mean
  depth was captured earlier. Filenames are relative to the output directory.

### CSV columns

| File | Column | Meaning |
| --- | --- | --- |
| `frames.csv` | `stream` | `rgb` or `depth` |
| | `file` | PNG path relative to the output directory |
| | `capture_timestamp_ns` | Message `header.stamp` in integer nanoseconds |
| | `bag_timestamp_ns` | Bag recording timestamp in integer nanoseconds |
| | `frame_id` | Message camera frame ID |
| | `format` | Original compressed-message format field |
| `pairs.csv` | `rgb_file`, `depth_file` | Relative paths of the matched PNGs |
| | `rgb_timestamp_ns`, `depth_timestamp_ns` | Capture timestamps in integer nanoseconds |
| | `pair_dt_ns` | Signed depth capture time minus RGB capture time |

Image filenames include the capture timestamp and a stream-local counter.
Use `pairs.csv` to identify matches. Depth images can look dark in ordinary
viewers because they store numeric depth values.

## Pairing

Pairing sorts frames by `header.stamp` capture time. Each RGB frame selects its
nearest depth timestamp within the tolerance. If multiple RGB frames select the
same depth file, the closer RGB match wins. Ties prefer the earlier timestamp,
then filename. RGB frames that lose a conflict remain unmatched. The script
prints paired, unmatched RGB, and unused depth counts.

To regenerate `pairs.csv` from an existing export, optionally with a different
tolerance, run the following. This replaces that export's `pairs.csv`.

```bash
python bag_extractor/pair_frames.py \
  src/data/extracted/recording_20261105_193240 \
  --max-dt-ns 10000000
```

Pairing establishes temporal correspondence. Spatial registration and calibration
verification are further steps before using corresponding RGB/depth pixels.

## Share the dataset

Choose a regular local directory such as `src/data/extracted/` to retain data
across restarts. `/tmp` is suitable for temporary checks and may be cleared by
the operating system. Upload the complete output folder, including both CSVs,
to the team's Google Drive destination. Uploading is manual.
