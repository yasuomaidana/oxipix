# REA: OpenCV 5.1.0 `cv::FAST`, TYPE_9_16, u8 single channel

Clean-room notes. Sources: `modules/features/src/fast.cpp`, `fast_score.cpp`. Neither KleidiCV 26.09 nor Carotene
supplies a FAST HAL in this build; the OpenCV NEON/universal-intrinsics code runs, equal to the definition below.
Verified: 300 random images (1..89 x 1..59), thresholds 0..59, with and without NMS: identical lists and order.

## Circle (dx,dy), index 0..15
(0,3) (1,3) (2,2) (3,1) (3,0) (3,-1) (2,-2) (1,-3) (0,-3) (-1,-3) (-2,-2) (-3,-1) (-3,0) (-3,1) (-2,2) (-1,3)

## Corner test
Threshold t clamped to [0,255]. p = centre. Corner iff there are 9 cyclically contiguous circle pixels all > p+t,
or all < p-t (strict). Candidates: x in [3, cols-4], y in [3, rows-4]. Images smaller than 7 give nothing.

## Score
d_k = p - circle_k (signed). Over the 16 cyclic arcs of 9: M1 = max over arcs of (min of d on arc),
M2 = max over arcs of (-(max of d on arc)). score = max(M1, M2) - 1. Independent of t
(it is the largest threshold at which the pixel is still a corner). Corner iff score >= t.

## Non-maximum suppression
Score map is 0 at non-corners (including the 3-pixel frame). A corner is kept iff its score is STRICTLY greater than
all 8 neighbours' scores. Equal adjacent scores therefore remove both.

## Output
Row-major order (y ascending, then x). pt = integer (x,y), size = 7, angle = -1, octave = 0, class_id = -1,
response = score. With NMS off: all corners, response = 0.
