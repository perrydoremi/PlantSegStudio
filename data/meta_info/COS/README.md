# Introduction
Cornell Orchard Single tree (COS) dataset 
### Labeling
Manually labeled by Ruiming Du and Tian Qiu

# Data collection

### Sensor
Terrestrial laser scanner (TLS): FARO Focus S350 (FARO Technologies Inc.). \
Each session combines several scan positions, registered with reference targets.

### Scan settings
| Setting | Value | Note |
| --- | --- | --- |
| Resolution | 1/2 | About 3 mm point spacing at 10 m |
| Quality | 3x | |

1/4 resolution with 4x quality was also tried and is not recommended.

### Field conditions
- Subject: apple trees of three cultivars (NY1-SnapDragon, NY2-RubyFrost, Gala-W).
- Season: dormant and leaf-off (December to early April).
- Wind: low. 3-8 mph is recommended; higher wind will make the point cloud very noisy.
- Targets: every scan position must see the reference targets (at least 3).

### Processing
1. Register the scans of a session into one point cloud.
2. Remove the ground points and denoise.
3. Segment individual trees (FLIP + manual).
4. Label the trunk and each branch manually.

# Train-test split
1-50: Orchard 1 (O1). LLC single tree \
51-98: Orchard 2 (O2). KNX single tree

# PSS settings
x, y, z, sem, ins \
sem: 0: trunk; 1: branch \
ins: 0: trunk; 1,2,3,...: branch \
Min Bounding Box: [0.61735, 0.374363, 1.268814] \
Max Bounding Box: [1.88538, 1.73753, 3.308274]

## Train-test split (Cornell Orchard Single (COS) tree)
Train: 1-36, 51-71, 77-83, 91-98 \
Test: 37-50, 72-76, 84-90


