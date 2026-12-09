"""Bag extraction: rosbag2 recordings (data/recordings/) to dataset sessions (data/datasets/).

Written by Maggie Wu (magi-wuu, PR #22). `extract` reads a bag without ROS and writes a session through
farm.standard that passes `farm validate` (Data Standard, sections 2, 4, 5, 6 and 7). See README.md here.
"""
