"""Auto-labelling: SAM3 detections and regions -> `generated` labels and masks.

    sam3.py     the GPU step: SAM3 on a session's frames
    runs.py     what SAM3 found, stored once (data/autolabel/<run>/): chunked, resumable
    boxes.py    boxes and tracks: merge synonym prompts, drop the ego car
    detect.py   run -> labels/ and tracks.json
    floor.py    ground plane and the drivable-area mask of one frame
    segment.py  run -> masks/
    config.toml every prompt and threshold

The GPU step only fills the run; detect and segment are CPU-only and can be repeated with other thresholds.
They write over `none` and `generated` annotations only (Data Standard, section 10). Anything doubtful is
listed in the run's flags file for the reviewer, never guessed.

Not built yet: the SigLIP2 check and the CVAT round trip.
"""

TOOL = "sam3-autolabel@0.2.0"
