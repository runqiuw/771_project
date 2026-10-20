
### threading: raw (full-res pixels, mean over 5 demos)

|                                       |   needle |   needle_tip |   ring_rim |   needle_handle |   robot |
|:--------------------------------------|---------:|-------------:|-----------:|----------------:|--------:|
| ('reach', 84, 'agentview')            |     20.8 |          1   |       13.6 |            36.6 |   954.6 |
| ('reach', 84, 'robot0_eye_in_hand')   |      0   |          0   |        0   |           143.8 |  1340.2 |
| ('reach', 128, 'agentview')           |     47.4 |          2.2 |       33.4 |            85.8 |  2195.2 |
| ('reach', 128, 'robot0_eye_in_hand')  |      0   |          0   |        0   |           335.8 |  3092.2 |
| ('reach', 256, 'agentview')           |    197.2 |          5.2 |      136   |           341.2 |  8788.2 |
| ('reach', 256, 'robot0_eye_in_hand')  |      0   |          0   |        0   |          1334.8 | 12352.4 |
| ('align', 84, 'agentview')            |     18.6 |          1.4 |       12.2 |            27.2 |   946.4 |
| ('align', 84, 'robot0_eye_in_hand')   |      0   |          0   |        0   |           456.8 |  1228.6 |
| ('align', 128, 'agentview')           |     46.8 |          2.6 |       30.4 |            64.8 |  2187   |
| ('align', 128, 'robot0_eye_in_hand')  |      0   |          0   |        0   |          1064   |  2817.2 |
| ('align', 256, 'agentview')           |    204.4 |          9.4 |      125.4 |           263.2 |  8754   |
| ('align', 256, 'robot0_eye_in_hand')  |      0   |          0   |        0   |          4287.8 | 11241   |
| ('insert', 84, 'agentview')           |     22.8 |          0.2 |       10.6 |            18.6 |   892.4 |
| ('insert', 84, 'robot0_eye_in_hand')  |      0   |          0   |        0   |           453   |  1226.4 |
| ('insert', 128, 'agentview')          |     55.4 |          0.4 |       23.2 |            44   |  2063   |
| ('insert', 128, 'robot0_eye_in_hand') |      0   |          0   |        0   |          1059.4 |  2811.2 |
| ('insert', 256, 'agentview')          |    238.8 |          0.6 |       96.4 |           178   |  8244.2 |
| ('insert', 256, 'robot0_eye_in_hand') |      0   |          0   |        0   |          4292.4 | 11210.6 |

### threading: after Adapt3R world+hand crop (full-res pixels, mean over 5 demos)

|                                       |   needle |   needle_tip |   ring_rim |   needle_handle |   robot |
|:--------------------------------------|---------:|-------------:|-----------:|----------------:|--------:|
| ('reach', 84, 'agentview')            |     20.8 |          1   |        0   |            36.6 |   395.2 |
| ('reach', 84, 'robot0_eye_in_hand')   |      0   |          0   |        0   |           143.8 |    41.6 |
| ('reach', 128, 'agentview')           |     47.4 |          2.2 |        0   |            85.6 |   909.2 |
| ('reach', 128, 'robot0_eye_in_hand')  |      0   |          0   |        0   |           335.8 |    98.4 |
| ('reach', 256, 'agentview')           |    197.2 |          5.2 |        0   |           341.2 |  3696.8 |
| ('reach', 256, 'robot0_eye_in_hand')  |      0   |          0   |        0   |          1334.8 |   380.6 |
| ('align', 84, 'agentview')            |      0   |          0   |        3.4 |             4.2 |   191.8 |
| ('align', 84, 'robot0_eye_in_hand')   |      0   |          0   |        0   |            25   |     4   |
| ('align', 128, 'agentview')           |      0   |          0   |        8.6 |            13   |   432.8 |
| ('align', 128, 'robot0_eye_in_hand')  |      0   |          0   |        0   |            44.4 |     9.4 |
| ('align', 256, 'agentview')           |      0.4 |          0   |       43   |            57.2 |  1723   |
| ('align', 256, 'robot0_eye_in_hand')  |      0   |          0   |        0   |           239.2 |    34.4 |
| ('insert', 84, 'agentview')           |      0   |          0   |        0.4 |             3.2 |   250   |
| ('insert', 84, 'robot0_eye_in_hand')  |      0   |          0   |        0   |            24.8 |     3.6 |
| ('insert', 128, 'agentview')          |      0.4 |          0   |        0.2 |             9   |   569.6 |
| ('insert', 128, 'robot0_eye_in_hand') |      0   |          0   |        0   |            44.6 |     9   |
| ('insert', 256, 'agentview')          |      0.2 |          0   |        0.2 |            39.4 |  2256.4 |
| ('insert', 256, 'robot0_eye_in_hand') |      0   |          0   |        0   |           242.4 |    32.2 |

### threading: Adapt3R effective 32x32 grid per camera (n = before crop, n_crop = after crop)

|                                  |   ('n', 'needle') |   ('n', 'needle_handle') |   ('n', 'needle_tip') |   ('n', 'ring_rim') |   ('n', 'robot') |   ('n_crop', 'needle') |   ('n_crop', 'needle_handle') |   ('n_crop', 'needle_tip') |   ('n_crop', 'ring_rim') |   ('n_crop', 'robot') |
|:---------------------------------|------------------:|-------------------------:|----------------------:|--------------------:|-----------------:|-----------------------:|------------------------------:|---------------------------:|-------------------------:|----------------------:|
| ('align', 'agentview')           |               2.8 |                      4.2 |                   0   |                 1.8 |            142   |                    0   |                           1   |                        0   |                      0.4 |                  28.8 |
| ('align', 'robot0_eye_in_hand')  |               0   |                     62   |                   0   |                 0   |            168.8 |                    0   |                           3.2 |                        0   |                      0   |                   0.4 |
| ('insert', 'agentview')          |               3.2 |                      3   |                   0   |                 1.4 |            133.4 |                    0   |                           0.8 |                        0   |                      0   |                  37.6 |
| ('insert', 'robot0_eye_in_hand') |               0   |                     61.6 |                   0   |                 0   |            168.4 |                    0   |                           3.2 |                        0   |                      0   |                   0.6 |
| ('reach', 'agentview')           |               3.2 |                      5   |                   0.6 |                 2   |            139.4 |                    3.2 |                           5   |                        0.6 |                      0   |                  58.4 |
| ('reach', 'robot0_eye_in_hand')  |               0   |                     20.4 |                   0   |                 0   |            182.6 |                    0   |                          20.4 |                        0   |                      0   |                   3.6 |

### threading: both cameras, after crop (n) and after uniform xyz-FPS 512 (n_crop)

| phase   |   ('n', 'background') |   ('n', 'needle') |   ('n', 'needle_handle') |   ('n', 'needle_tip') |   ('n', 'ring_rim') |   ('n', 'robot') |   ('n', 'tripod') |   ('n_crop', 'background') |   ('n_crop', 'needle') |   ('n_crop', 'needle_handle') |   ('n_crop', 'needle_tip') |   ('n_crop', 'ring_rim') |   ('n_crop', 'robot') |   ('n_crop', 'tripod') |
|:--------|----------------------:|------------------:|-------------------------:|----------------------:|--------------------:|-----------------:|------------------:|---------------------------:|-----------------------:|------------------------------:|---------------------------:|-------------------------:|----------------------:|-----------------------:|
| align   |                1499.8 |               0   |                      4.2 |                   0   |                 0.4 |             29.2 |              27.6 |                      464.8 |                    0   |                           1.6 |                        0   |                      0.4 |                  29.2 |                   16   |
| insert  |                1513.8 |               0   |                      4   |                   0   |                 0   |             38.2 |              29.2 |                      457   |                    0   |                           0.8 |                        0   |                      0   |                  38   |                   16.2 |
| reach   |                1497.4 |               3.2 |                     25.4 |                   0.6 |                 0   |             62   |              19.8 |                      445.4 |                    2.4 |                           3.2 |                        0.4 |                      0   |                  51.2 |                    9.4 |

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
| ('reach', 84, 'agentview')            |      46.3 |        118.7 |         23.3 |  1452.3 |
| ('reach', 84, 'robot0_eye_in_hand')   |     260.3 |          0   |        140.3 |  1340.3 |
| ('reach', 128, 'agentview')           |     105.3 |        281   |         51.3 |  3358.3 |
| ('reach', 128, 'robot0_eye_in_hand')  |     607   |          0   |        330   |  3092.7 |
| ('reach', 256, 'agentview')           |     417   |       1130.7 |        208.3 | 13428   |
| ('reach', 256, 'robot0_eye_in_hand')  |    2430.3 |          0   |       1310   | 12349.7 |
| ('align', 84, 'agentview')            |     102.3 |         61.7 |          9.3 |   964.7 |
| ('align', 84, 'robot0_eye_in_hand')   |     449   |        203.7 |        230.3 |  1306.7 |
| ('align', 128, 'agentview')           |     247   |        139.3 |         21.3 |  2219.3 |
| ('align', 128, 'robot0_eye_in_hand')  |    1055.7 |        472.3 |        534.7 |  3009.7 |
| ('align', 256, 'agentview')           |     997.7 |        565.7 |         83   |  8895.7 |
| ('align', 256, 'robot0_eye_in_hand')  |    4241   |       1896.7 |       2141.3 | 12003.3 |
| ('insert', 84, 'agentview')           |      99.7 |         69   |         20   |  1004.7 |
| ('insert', 84, 'robot0_eye_in_hand')  |     110   |        205   |        120.3 |  1320   |
| ('insert', 128, 'agentview')          |     231.3 |        163   |         45.7 |  2314.3 |
| ('insert', 128, 'robot0_eye_in_hand') |     258   |        477.7 |        275.7 |  3037   |
| ('insert', 256, 'agentview')          |     928   |        657.3 |        182.3 |  9268   |
| ('insert', 256, 'robot0_eye_in_hand') |    1035.3 |       1917.3 |       1109.3 | 12130   |

### square: after Adapt3R world+hand crop (full-res pixels, mean over 3 demos)

|                                       |   nut_rim |   peg_square |   nut_handle |   robot |
|:--------------------------------------|----------:|-------------:|-------------:|--------:|
| ('reach', 84, 'agentview')            |      45.7 |         43.3 |         23.3 |   229.7 |
| ('reach', 84, 'robot0_eye_in_hand')   |     260.3 |          0   |        140.3 |    41.7 |
| ('reach', 128, 'agentview')           |     105.3 |         99.3 |         51.3 |   522.7 |
| ('reach', 128, 'robot0_eye_in_hand')  |     607   |          0   |        330   |    99   |
| ('reach', 256, 'agentview')           |     417   |        394.3 |        208.3 |  2101.7 |
| ('reach', 256, 'robot0_eye_in_hand')  |    2430.3 |          0   |       1310   |   382.3 |
| ('align', 84, 'agentview')            |      58.7 |         30.7 |          0.7 |   213   |
| ('align', 84, 'robot0_eye_in_hand')   |     391   |         33.3 |         86   |    19.7 |
| ('align', 128, 'agentview')           |     141   |         69.7 |          5.3 |   488.3 |
| ('align', 128, 'robot0_eye_in_hand')  |     921.3 |         76   |        202.7 |    49   |
| ('align', 256, 'agentview')           |     601   |        284.7 |         29.7 |  1942   |
| ('align', 256, 'robot0_eye_in_hand')  |    3714.3 |        299.3 |        818.7 |   186.7 |
| ('insert', 84, 'agentview')           |      81.3 |         34.7 |         20   |   188.7 |
| ('insert', 84, 'robot0_eye_in_hand')  |     110   |         40.7 |        120.3 |    28.3 |
| ('insert', 128, 'agentview')          |     189.7 |         79   |         45.7 |   432.7 |
| ('insert', 128, 'robot0_eye_in_hand') |     258   |         92.3 |        275.7 |    67.3 |
| ('insert', 256, 'agentview')          |     768.7 |        320.7 |        182   |  1745.7 |
| ('insert', 256, 'robot0_eye_in_hand') |    1035   |        364.7 |       1109.3 |   267.7 |

### square: Adapt3R effective 32x32 grid per camera (n = before crop, n_crop = after crop)

|                                  |   ('n', 'nut_handle') |   ('n', 'nut_rim') |   ('n', 'peg_square') |   ('n', 'robot') |   ('n_crop', 'nut_handle') |   ('n_crop', 'nut_rim') |   ('n_crop', 'peg_square') |   ('n_crop', 'robot') |
|:---------------------------------|----------------------:|-------------------:|----------------------:|-----------------:|---------------------------:|------------------------:|---------------------------:|----------------------:|
| ('align', 'agentview')           |                   0.7 |               15   |                   9.7 |            143.3 |                        0.3 |                     7.3 |                        4.7 |                  30.7 |
| ('align', 'robot0_eye_in_hand')  |                  33   |               65.3 |                  29.7 |            177.7 |                       13.3 |                    56   |                        4.3 |                   1.3 |
| ('insert', 'agentview')          |                   2   |               15   |                  11   |            148.7 |                        2   |                    12.7 |                        5   |                  26.3 |
| ('insert', 'robot0_eye_in_hand') |                  17   |               15.3 |                  30   |            177.3 |                       17   |                    15.3 |                        5.3 |                   1   |
| ('reach', 'agentview')           |                   3   |                6.7 |                  19   |            212.7 |                        3   |                     6.7 |                        6   |                  33.3 |
| ('reach', 'robot0_eye_in_hand')  |                  21   |               37.7 |                   0   |            182.3 |                       21   |                    37.7 |                        0   |                   3.3 |

### square: both cameras, after crop (n) and after uniform xyz-FPS 512 (n_crop)

| phase   |   ('n', 'background') |   ('n', 'nut_handle') |   ('n', 'nut_rim') |   ('n', 'peg_square') |   ('n', 'robot') |   ('n_crop', 'background') |   ('n_crop', 'nut_handle') |   ('n_crop', 'nut_rim') |   ('n_crop', 'peg_square') |   ('n_crop', 'robot') |
|:--------|----------------------:|----------------------:|-------------------:|----------------------:|-----------------:|---------------------------:|---------------------------:|------------------------:|---------------------------:|----------------------:|
| align   |                1462   |                  13.7 |               63.3 |                   9   |             32   |                      472.7 |                        1   |                     3.7 |                        3.3 |                  31.3 |
| insert  |                1520   |                  19   |               28   |                  10.3 |             27.3 |                      473.3 |                        2.3 |                     6.3 |                        3.3 |                  26.7 |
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