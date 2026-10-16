
### threading: raw (full-res pixels, mean over 5 demos)

|                                       |   needle |   needle_tip |   ring_rim |   needle_handle |   robot |
|:--------------------------------------|---------:|-------------:|-----------:|----------------:|--------:|
| ('reach', 84, 'agentview')            |     20.8 |          1   |       15   |            36.6 |   954.6 |
| ('reach', 84, 'robot0_eye_in_hand')   |      0   |          0   |        0   |           143.8 |  1340.2 |
| ('reach', 128, 'agentview')           |     47.4 |          2.2 |       36   |            85.8 |  2195.2 |
| ('reach', 128, 'robot0_eye_in_hand')  |      0   |          0   |        0   |           335.8 |  3092.2 |
| ('reach', 256, 'agentview')           |    197.2 |          5.2 |      139   |           341.2 |  8788.2 |
| ('reach', 256, 'robot0_eye_in_hand')  |      0   |          0   |        0   |          1334.8 | 12352.4 |
| ('align', 84, 'agentview')            |     22.6 |          1.4 |       14.2 |            28.8 |   946.4 |
| ('align', 84, 'robot0_eye_in_hand')   |      0   |          0   |        0   |           456.8 |  1228.6 |
| ('align', 128, 'agentview')           |     52   |          3.2 |       33.6 |            67.8 |  2187   |
| ('align', 128, 'robot0_eye_in_hand')  |      0   |          0   |        0   |          1064   |  2817.2 |
| ('align', 256, 'agentview')           |    215.8 |         10.8 |      128.8 |           268   |  8754   |
| ('align', 256, 'robot0_eye_in_hand')  |      0   |          0   |        0   |          4291.6 | 11241   |
| ('insert', 84, 'agentview')           |     25.6 |          0.2 |       11.2 |            19.4 |   892.4 |
| ('insert', 84, 'robot0_eye_in_hand')  |      0   |          0   |        0   |           453   |  1226.4 |
| ('insert', 128, 'agentview')          |     58.8 |          1   |       25.2 |            45.8 |  2063   |
| ('insert', 128, 'robot0_eye_in_hand') |      0   |          0   |        0   |          1059.4 |  2811.2 |
| ('insert', 256, 'agentview')          |    255   |          3.2 |       99   |           181.4 |  8244.2 |
| ('insert', 256, 'robot0_eye_in_hand') |      0   |          0   |        0   |          4299   | 11210.6 |

### threading: after Adapt3R world+hand crop (full-res pixels, mean over 5 demos)

|                                       |   needle |   needle_tip |   ring_rim |   needle_handle |   robot |
|:--------------------------------------|---------:|-------------:|-----------:|----------------:|--------:|
| ('reach', 84, 'agentview')            |     20.8 |          1   |        1.4 |            36.6 |   395.2 |
| ('reach', 84, 'robot0_eye_in_hand')   |      0   |          0   |        0   |           143.8 |    41.6 |
| ('reach', 128, 'agentview')           |     47.4 |          2.2 |        2.6 |            85.6 |   909.2 |
| ('reach', 128, 'robot0_eye_in_hand')  |      0   |          0   |        0   |           335.8 |    98.4 |
| ('reach', 256, 'agentview')           |    197.2 |          5.2 |        3   |           341.2 |  3696.8 |
| ('reach', 256, 'robot0_eye_in_hand')  |      0   |          0   |        0   |          1334.8 |   380.6 |
| ('align', 84, 'agentview')            |      4   |          0   |        4.8 |             5.8 |   191.8 |
| ('align', 84, 'robot0_eye_in_hand')   |      0   |          0   |        0   |            25   |     4   |
| ('align', 128, 'agentview')           |      5.2 |          0.6 |       11.6 |            16   |   432.8 |
| ('align', 128, 'robot0_eye_in_hand')  |      0   |          0   |        0   |            44.4 |     9.4 |
| ('align', 256, 'agentview')           |     11.8 |          1.4 |       46.4 |            62   |  1723   |
| ('align', 256, 'robot0_eye_in_hand')  |      0   |          0   |        0   |           243   |    34.4 |
| ('insert', 84, 'agentview')           |      2.8 |          0   |        1   |             4   |   250   |
| ('insert', 84, 'robot0_eye_in_hand')  |      0   |          0   |        0   |            24.8 |     3.6 |
| ('insert', 128, 'agentview')          |      3.8 |          0.6 |        2.2 |            10.8 |   569.6 |
| ('insert', 128, 'robot0_eye_in_hand') |      0   |          0   |        0   |            44.6 |     9   |
| ('insert', 256, 'agentview')          |     16.4 |          2.6 |        2.8 |            42   |  2256.4 |
| ('insert', 256, 'robot0_eye_in_hand') |      0   |          0   |        0   |           249   |    32.2 |

### threading: Adapt3R effective 32x32 grid per camera (n = before crop, n_crop = after crop)

|                                  |   ('n', 'needle') |   ('n', 'needle_handle') |   ('n', 'needle_tip') |   ('n', 'ring_rim') |   ('n', 'robot') |   ('n_crop', 'needle') |   ('n_crop', 'needle_handle') |   ('n_crop', 'needle_tip') |   ('n_crop', 'ring_rim') |   ('n_crop', 'robot') |
|:---------------------------------|------------------:|-------------------------:|----------------------:|--------------------:|-----------------:|-----------------------:|------------------------------:|---------------------------:|-------------------------:|----------------------:|
| ('align', 'agentview')           |               3   |                      4.6 |                   0   |                 1.8 |            142   |                    0.2 |                           1.4 |                        0   |                      0.4 |                  28.8 |
| ('align', 'robot0_eye_in_hand')  |               0   |                     62   |                   0   |                 0   |            168.8 |                    0   |                           3.2 |                        0   |                      0   |                   0.4 |
| ('insert', 'agentview')          |               3.6 |                      3   |                   0   |                 1.4 |            133.4 |                    0.4 |                           0.8 |                        0   |                      0   |                  37.6 |
| ('insert', 'robot0_eye_in_hand') |               0   |                     61.6 |                   0   |                 0   |            168.4 |                    0   |                           3.2 |                        0   |                      0   |                   0.6 |
| ('reach', 'agentview')           |               3.2 |                      5   |                   0.6 |                 2   |            139.4 |                    3.2 |                           5   |                        0.6 |                      0   |                  58.4 |
| ('reach', 'robot0_eye_in_hand')  |               0   |                     20.4 |                   0   |                 0   |            182.6 |                    0   |                          20.4 |                        0   |                      0   |                   3.6 |

### threading: both cameras, after crop (n) and after uniform xyz-FPS 512 (n_crop)

| phase   |   ('n', 'background') |   ('n', 'needle') |   ('n', 'needle_handle') |   ('n', 'needle_tip') |   ('n', 'ring_rim') |   ('n', 'robot') |   ('n', 'tripod') |   ('n_crop', 'background') |   ('n_crop', 'needle') |   ('n_crop', 'needle_handle') |   ('n_crop', 'needle_tip') |   ('n_crop', 'ring_rim') |   ('n_crop', 'robot') |   ('n_crop', 'tripod') |
|:--------|----------------------:|------------------:|-------------------------:|----------------------:|--------------------:|-----------------:|------------------:|---------------------------:|-----------------------:|------------------------------:|---------------------------:|-------------------------:|----------------------:|-----------------------:|
| align   |                1497.6 |               0.2 |                      4.6 |                   0   |                 0.4 |             29.2 |              29.2 |                      463   |                    0.2 |                           1.8 |                        0   |                      0.4 |                  29.2 |                   17.4 |
| insert  |                1512.2 |               0.4 |                      4   |                   0   |                 0   |             38.2 |              30.4 |                      455.8 |                    0.4 |                           0.8 |                        0   |                      0   |                  38   |                   17   |
| reach   |                1495.8 |               3.2 |                     25.4 |                   0.6 |                 0   |             62   |              21.4 |                      444.4 |                    2.4 |                           3.2 |                        0.4 |                      0   |                  51.2 |                   10.4 |

threading: fp16 back-projection error (mm): median of per-frame medians 0.348, max 0.993


threading: total valid points per camera

|                             |     n |
|:----------------------------|------:|
| (84, 'agentview')           |  7056 |
| (84, 'robot0_eye_in_hand')  |  7056 |
| (128, 'agentview')          | 16384 |
| (128, 'robot0_eye_in_hand') | 16384 |
| (256, 'agentview')          | 65536 |
| (256, 'robot0_eye_in_hand') | 65536 |

### square: raw (full-res pixels, mean over 3 demos)

|                                       |   nut_rim |   peg_square |   nut_handle |   robot |
|:--------------------------------------|----------:|-------------:|-------------:|--------:|
| ('reach', 84, 'agentview')            |      46.3 |        120.7 |         23.3 |  1452.3 |
| ('reach', 84, 'robot0_eye_in_hand')   |     260.3 |          0   |        140.3 |  1340.3 |
| ('reach', 128, 'agentview')           |     105.3 |        283   |         51.3 |  3358.3 |
| ('reach', 128, 'robot0_eye_in_hand')  |     607   |          0   |        330   |  3092.7 |
| ('reach', 256, 'agentview')           |     417   |       1136   |        208.3 | 13428   |
| ('reach', 256, 'robot0_eye_in_hand')  |    2430.3 |          0   |       1310   | 12349.7 |
| ('align', 84, 'agentview')            |     108.7 |         62   |          9.3 |   964.7 |
| ('align', 84, 'robot0_eye_in_hand')   |     454.7 |        205.3 |        231   |  1306.7 |
| ('align', 128, 'agentview')           |     257.7 |        139.7 |         22.3 |  2219.3 |
| ('align', 128, 'robot0_eye_in_hand')  |    1063   |        476.7 |        535.3 |  3009.7 |
| ('align', 256, 'agentview')           |    1018   |        567.7 |         83.7 |  8895.7 |
| ('align', 256, 'robot0_eye_in_hand')  |    4258.3 |       1907   |       2143   | 12003.3 |
| ('insert', 84, 'agentview')           |     101.7 |         70.3 |         20   |  1004.7 |
| ('insert', 84, 'robot0_eye_in_hand')  |     110   |        206.7 |        121   |  1320   |
| ('insert', 128, 'agentview')          |     233.3 |        164   |         47.3 |  2314.3 |
| ('insert', 128, 'robot0_eye_in_hand') |     258   |        481   |        276.3 |  3037   |
| ('insert', 256, 'agentview')          |     933.3 |        660   |        186.3 |  9268   |
| ('insert', 256, 'robot0_eye_in_hand') |    1035.7 |       1921.3 |       1110.7 | 12130   |

### square: after Adapt3R world+hand crop (full-res pixels, mean over 3 demos)

|                                       |   nut_rim |   peg_square |   nut_handle |   robot |
|:--------------------------------------|----------:|-------------:|-------------:|--------:|
| ('reach', 84, 'agentview')            |      45.7 |         45.3 |         23.3 |   229.7 |
| ('reach', 84, 'robot0_eye_in_hand')   |     260.3 |          0   |        140.3 |    41.7 |
| ('reach', 128, 'agentview')           |     105.3 |        101.3 |         51.3 |   522.7 |
| ('reach', 128, 'robot0_eye_in_hand')  |     607   |          0   |        330   |    99   |
| ('reach', 256, 'agentview')           |     417   |        399.7 |        208.3 |  2101.7 |
| ('reach', 256, 'robot0_eye_in_hand')  |    2430.3 |          0   |       1310   |   382.3 |
| ('align', 84, 'agentview')            |      65   |         31   |          0.7 |   213   |
| ('align', 84, 'robot0_eye_in_hand')   |     396.7 |         35   |         86.7 |    19.7 |
| ('align', 128, 'agentview')           |     151.7 |         70   |          6.3 |   488.3 |
| ('align', 128, 'robot0_eye_in_hand')  |     928.7 |         80.3 |        203.3 |    49   |
| ('align', 256, 'agentview')           |     621.3 |        286.7 |         30.3 |  1942   |
| ('align', 256, 'robot0_eye_in_hand')  |    3731.7 |        309.7 |        820.3 |   186.7 |
| ('insert', 84, 'agentview')           |      83.3 |         36   |         20   |   188.7 |
| ('insert', 84, 'robot0_eye_in_hand')  |     110   |         42.3 |        121   |    28.3 |
| ('insert', 128, 'agentview')          |     191.7 |         80   |         47.3 |   432.7 |
| ('insert', 128, 'robot0_eye_in_hand') |     258   |         95.7 |        276.3 |    67.3 |
| ('insert', 256, 'agentview')          |     774   |        323   |        186   |  1745.7 |
| ('insert', 256, 'robot0_eye_in_hand') |    1035.3 |        368.7 |       1110.7 |   267.7 |

### square: Adapt3R effective 32x32 grid per camera (n = before crop, n_crop = after crop)

|                                  |   ('n', 'nut_handle') |   ('n', 'nut_rim') |   ('n', 'peg_square') |   ('n', 'robot') |   ('n_crop', 'nut_handle') |   ('n_crop', 'nut_rim') |   ('n_crop', 'peg_square') |   ('n_crop', 'robot') |
|:---------------------------------|----------------------:|-------------------:|----------------------:|-----------------:|---------------------------:|------------------------:|---------------------------:|----------------------:|
| ('align', 'agentview')           |                   1   |               15.3 |                   9.7 |            143.3 |                        0.7 |                     7.7 |                        4.7 |                  30.7 |
| ('align', 'robot0_eye_in_hand')  |                  33   |               65.7 |                  30.3 |            177.7 |                       13.3 |                    56.3 |                        5   |                   1.3 |
| ('insert', 'agentview')          |                   2   |               15   |                  11   |            148.7 |                        2   |                    12.7 |                        5   |                  26.3 |
| ('insert', 'robot0_eye_in_hand') |                  17.3 |               15.3 |                  30.3 |            177.3 |                       17.3 |                    15.3 |                        5.7 |                   1   |
| ('reach', 'agentview')           |                   3   |                6.7 |                  19   |            212.7 |                        3   |                     6.7 |                        6   |                  33.3 |
| ('reach', 'robot0_eye_in_hand')  |                  21   |               37.7 |                   0   |            182.3 |                       21   |                    37.7 |                        0   |                   3.3 |

### square: both cameras, after crop (n) and after uniform xyz-FPS 512 (n_crop)

| phase   |   ('n', 'background') |   ('n', 'nut_handle') |   ('n', 'nut_rim') |   ('n', 'peg_square') |   ('n', 'robot') |   ('n_crop', 'background') |   ('n_crop', 'nut_handle') |   ('n_crop', 'nut_rim') |   ('n_crop', 'peg_square') |   ('n_crop', 'robot') |
|:--------|----------------------:|----------------------:|-------------------:|----------------------:|-----------------:|---------------------------:|---------------------------:|------------------------:|---------------------------:|----------------------:|
| align   |                1460.3 |                  14   |               64   |                   9.7 |             32   |                      472.3 |                        1   |                     4   |                        3.3 |                  31.3 |
| insert  |                1519.3 |                  19.3 |               28   |                  10.7 |             27.3 |                      473   |                        2.3 |                     6.3 |                        3.7 |                  26.7 |
| reach   |                1474.3 |                  24   |               44.3 |                   6   |             36.7 |                      464.7 |                        2.7 |                     6.3 |                        4   |                  34.3 |

square: fp16 back-projection error (mm): median of per-frame medians 0.381, max 0.963


square: total valid points per camera

|                             |     n |
|:----------------------------|------:|
| (84, 'agentview')           |  7056 |
| (84, 'robot0_eye_in_hand')  |  7056 |
| (128, 'agentview')          | 16384 |
| (128, 'robot0_eye_in_hand') | 16384 |
| (256, 'agentview')          | 65536 |
| (256, 'robot0_eye_in_hand') | 65536 |