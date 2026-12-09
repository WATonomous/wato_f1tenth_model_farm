"""CVAT round trip: drafts go out for people to correct, results come back as `reviewed` or `corrected`.

    annotations.py  CVAT's annotations.xml: labels, write, read
    export.py       session -> data/cvat/<export>/: images.zip, annotations.xml, labels.json, export.json
    importer.py     a CVAT export (zip or xml) -> labels/, tracks.json, masks/ and provenance

Files only: no CVAT server or SDK is needed here. The dataset is the source of truth and CVAT is a workbench that can
be deleted after the import. What reviewers do is in docs/reviewer-guide.md.
"""

TOOL = "cvat-roundtrip@0.1.0"
KINDS = ("detection", "segmentation")
