import numpy as np
import matplotlib
import math
matplotlib.use('Agg')
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.colors import LinearSegmentedColormap
from collections import defaultdict, Counter
from types import SimpleNamespace

import re
import astropy.units as u
import astropy.constants as const
from scipy.interpolate import interp1d
import os
import cg_plot_fn as cg
import cg_draw_fn as cgd
import cg_color_fn as cgc
import cg_draw_figure as cgf

rng = np.random.default_rng(42)
calf_pivot = None
DOC = 'png'
if DOC == 'png':
    HEX_INDEX = False
elif DOC == 'pdf':
    HEX_INDEX = True
    
z_order_max = 5
DPI = 100

fig, ax, patches, hex_colors, hex_center_coords, hex_rc_arr, pc, detail_info = cg.make_hex_scene(
    IMG_W=1280, IMG_H=720, HEX_R=12, DPI=DPI, hex_index = HEX_INDEX, z_order_max = z_order_max)
IMG_W_SCENE, IMG_H_SCENE, HEX_R, dx_hex_center, dy_hex_center = detail_info
sigma_color = 0.04

hex_colors = cgc.color_row_gradient(hex_rc_arr, 
                            cgc.hex_to_rgb("#ff34e5"),[0,0,0],
                            hex_rc_arr, hex_colors, sort = 'col', sigma_color = sigma_color*2,
                                                        end_weight= 0.05, mode = 'linear', pivot=None ) 
def draw_char(eye_center_row, head_center_col, hex_rc_arr, version):
    if version == "Petelgeuse":
        head = cg.hex_neighbours_n(eye_center_row+4, head_center_col, n=5
                                  )+cg.hex_neighbours_n(eye_center_row, head_center_col, n=7
                                  )
        eyes = cg.hex_neighbours_n(eye_center_row, head_center_col-3, n=1
                                 )+cg.hex_neighbours_n(eye_center_row, head_center_col+3, n=1
                                 )
        eye_balls = cg.hex_neighbours_n(eye_center_row, head_center_col-3, n=0
                                 )+cg.hex_neighbours_n(eye_center_row, head_center_col+3, n=0
                                 )
        eye_sockets = cg.hex_neighbours_n(eye_center_row, head_center_col-3, n=2
                                 )+cg.hex_neighbours_n(eye_center_row, head_center_col+3, n=2
                                 )
        mouth_lines = cgd.draw_trapezoid(max(r for r,c in head)-1, 
                                   min(c for r,c in head if r==max(r for r,c in head)-1)+1, 
                                   max(c for r,c in head if r==max(r for r,c in head)-1)-1, 
                                    max(r for r,c in eye_sockets)+2, slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                  bend_left = 'left', bend_right = 'right')[:-2]
        mouth_inside = cgd.draw_trapezoid(max(r for r,c in head)-1, 
                                   min(c for r,c in head if r==max(r for r,c in head)-1)+1, 
                                   max(c for r,c in head if r==max(r for r,c in head)-1)-1, 
                                    max(r for r,c in eye_sockets)+2, slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                  bend_left = 'left', bend_right = 'right')[-2]
        rows = sorted(set(r for r, c in mouth_inside))
        teeth = [(r,c) for r,c in mouth_inside if r== rows[len(rows) // 2] or r== rows[len(rows) // 2]+1]
        gum = [(r,c) for r,c in mouth_inside if r== rows[len(rows) // 2]-1 or r== rows[len(rows) // 2]+2]
        mouth = [item for sublist in mouth_lines for item in sublist]+[(max(r for r,c in eye_sockets)+1, 
                                                                       min(c for r,c in head if r==max(r for r,c in eye_sockets)+1)+1),
                                                                      (max(r for r,c in eye_sockets)+1, 
                                                                       max(c for r,c in head if r==max(r for r,c in eye_sockets)+1)-1),


                                                                      ]
        collar_raw = cg.random_walks((max(r for r,c in head)+1,head_center_col), 20, hex_rc_arr,
                                   down_weight=1, left_weight=3, right_weight=3, up_weight=0, seed=1
                                    )
        collar =set([item for sublist in collar_raw for item in sublist])
        
        hair_raw =cg.hex_neighbours_n(eye_center_row, head_center_col, n=8
                                  ) 
        hair = [(r,c) for r,c in hair_raw if r<=eye_center_row
               ]+[(r,c) for r,c in hair_raw if r>eye_center_row and r<eye_center_row+2 and (r,c) not in head]
        keys = ["head" , "hair",  
                "mouth", "teeth", "gum",
                "collar",
                "eye_sockets","eyes",  "eye_balls", ]
        colors = [ [cgc.hex_to_rgb("#b7dbca")],[cgc.hex_to_rgb("#02552e"), [0, 0, 0], 'row'], 
                  [cgc.hex_to_rgb("#8ba79a")], [[0.98, 0.98, 0.98]], [cgc.hex_to_rgb("#ffa4d5")], 
                  [cgc.hex_to_rgb("#3a005d"), [0,0,0], 'sigmafactor2.5'], 
                  [cgc.hex_to_rgb("#a84c70")],  [[0.9, 0.9, 0.9]],  [[0, 0, 0]]]
    elif version == "Petelgeuse dynamic eyeball":
        eyes = cg.hex_neighbours_n(eye_center_row, head_center_col+3, n=1
                                 )
        eye_balls = cg.hex_neighbours_n(eye_center_row, head_center_col+3, n=0
                                 )
        keys = ["eyes",  "eye_balls", ]
        colors = [ [cgc.hex_to_rgb("#b1464c"), [0.9, 0.9, 0.9], 'row'],  [[0, 0, 0]]]
    
    elif version == "Petelgeuse dynamic head":
        head = cg.hex_neighbours_n(eye_center_row+4, head_center_col, n=5
                                  )+cg.hex_neighbours_n(eye_center_row, head_center_col, n=7
                                  )
        eyes = cg.hex_neighbours_n(eye_center_row, head_center_col-3, n=1
                                 )
        eye_balls = cg.hex_neighbours_n(eye_center_row, head_center_col-3, n=0
                                 )
        good_eye_sockets = cg.hex_neighbours_n(eye_center_row, head_center_col-3, n=2
                                 )
        bad_eye_sockets = cg.hex_neighbours_n(eye_center_row, head_center_col+3, n=2
                                 )
        eye_sockets = good_eye_sockets+bad_eye_sockets
        mouth_lines = cgd.draw_trapezoid(max(r for r,c in head)-1, 
                                   min(c for r,c in head if r==max(r for r,c in head)-1)+1, 
                                   max(c for r,c in head if r==max(r for r,c in head)-1)-1, 
                                    max(r for r,c in eye_sockets)+2, slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                  bend_left = 'left', bend_right = 'right')[:-2]
        mouth_inside = cgd.draw_trapezoid(max(r for r,c in head)-1, 
                                   min(c for r,c in head if r==max(r for r,c in head)-1)+1, 
                                   max(c for r,c in head if r==max(r for r,c in head)-1)-1, 
                                    max(r for r,c in eye_sockets)+2, slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                  bend_left = 'left', bend_right = 'right')[-2]
        rows = sorted(set(r for r, c in mouth_inside))
        teeth = [(r,c) for r,c in mouth_inside if r== rows[len(rows) // 2] or r== rows[len(rows) // 2]+1]
        gum = [(r,c) for r,c in mouth_inside if r== rows[len(rows) // 2]-1 or r== rows[len(rows) // 2]+2]
        mouth = [item for sublist in mouth_lines for item in sublist]+[(max(r for r,c in eye_sockets)+1, 
                                                                       min(c for r,c in head if r==max(r for r,c in eye_sockets)+1)+1),
                                                                      (max(r for r,c in eye_sockets)+1, 
                                                                       max(c for r,c in head if r==max(r for r,c in eye_sockets)+1)-1),


                                                                      ]
       
        hair_raw =cg.hex_neighbours_n(eye_center_row, head_center_col, n=8
                                  ) 
        hair = [(r,c) for r,c in hair_raw if r<=eye_center_row
               ]+[(r,c) for r,c in hair_raw if r>eye_center_row and r<eye_center_row+2 and (r,c) not in head]
        keys = ["head" , "hair",  
                "mouth", "teeth", "gum",
                
                "good_eye_sockets", "bad_eye_sockets", "eyes",  "eye_balls", ]
        colors = [ [cgc.hex_to_rgb("#b7dbca")],[cgc.hex_to_rgb("#02552e"), [0, 0, 0], 'row'], 
                  [cgc.hex_to_rgb("#8ba79a")], [[0.98, 0.98, 0.98]], [cgc.hex_to_rgb("#ffa4d5")], 
                  
                  [cgc.hex_to_rgb("#a84c70")],[[1,0,0], [0,0,0]],  [[0.9, 0.9, 0.9]],  [[0, 0, 0]]]
    
    elif version == "Shiriusu":
        head = cg.hex_neighbours_n(eye_center_row+4, head_center_col, n=1
                                  )+cg.hex_neighbours_n(eye_center_row, head_center_col, n=3
                                  )
        eyes = cg.hex_neighbours_n(eye_center_row, head_center_col+1, n=1)
        eye_balls =  cg.hex_neighbours_n(eye_center_row, head_center_col+1, n=0
                                 )
        eye_sockets = [(r,c) for r,c in eyes if r==max(r for r,c in eyes)]
        hair = cgd.verticle_line(min(r for r,c in head)+2, min(c for r,c in head if r==min(r for r,c in head)+2)+2, 
                                 max(r for r,c in head)+2, bend = 'left'
               )+cgd.verticle_line(min(r for r,c in head)+4, min(c for r,c in head if r==min(r for r,c in head)+4), 
                                 max(r for r,c in head)-1, bend = 'left'
               )+[pt for pt in cgd.verticle_line(min(r for r,c in head), max(c for r,c in head if r==min(r for r,c in head))+1, 
                                 max(r for r,c in head)+3, bend = 'right') if pt not in head
                 ]
        neck_raw = cgd.horizontal_lines([(max(r for r,c in head)+1, (head_center_col-2, head_center_col+2))])
        chocker = []
        for loc in neck_raw:
            chocker+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=1) if pt not in hair+head]
        
        torso_skeleton = [(r,c) for r,c in cg.hex_neighbours_n(max(r for r,c in chocker)+1, head_center_col-10, n=10,
                                                               keep_origin =False , return_frontier=True)[-1] 
                          if r>=max(r for r,c in chocker)+1 and c> head_center_col-10]
        torso =[]# torso_skeleton
        
        for loc in torso_skeleton:
            n=3 if loc[0]<=max(r for r,c in chocker)+3 else 2
            torso+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=n) if pt not in hair+head+chocker]
        
        right_leg_skeleton = cgd.verticle_line(max(r for r,c in torso_skeleton), 
                                               max(c for r,c in torso_skeleton if r==max(r for r,c in torso_skeleton))-4, 
                                 max(r for r,c in hex_rc_arr), bend = 'right')
        right_leg =[]# right_leg_skeleton
        for loc in right_leg_skeleton:
            n=2 if loc[0]<=max(r for r,c in torso_skeleton)+4 else 1
            right_leg+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=n) if pt not in hair+head+chocker+torso]
        
        left_thigh_skeleton = cgd.draw_slope_0p5_diagonal(max(r for r,c in torso_skeleton), 
                                        max(c for r,c in torso_skeleton if r==max(r for r,c in torso_skeleton))-4, 
                                        min(r for r,c in neck_raw), left_down=False, right_down=False, left_up=True, right_up=False)
        left_calf_skeleton = cgd.draw_slope_1p5_diagonal(min(r for r,c in left_thigh_skeleton), 
                                        max(c for r,c in left_thigh_skeleton if r==min(r for r,c in left_thigh_skeleton)), 
                                        min(r for r,c in left_thigh_skeleton)-6, 
                                        left_down=False, right_down=False, left_up=True, right_up=False
                            )+cgd.draw_slope_1p5_diagonal(min(r for r,c in left_thigh_skeleton), 
                                        max(c for r,c in left_thigh_skeleton if r==min(r for r,c in left_thigh_skeleton))-1, 
                                        min(r for r,c in left_thigh_skeleton)-6, 
                                        left_down=False, right_down=False, left_up=True, right_up=False
                            )+cgd.draw_slope_1p5_diagonal(min(r for r,c in left_thigh_skeleton), 
                                        max(c for r,c in left_thigh_skeleton if r==min(r for r,c in left_thigh_skeleton))+1, 
                                        min(r for r,c in left_thigh_skeleton)-6, 
                                        left_down=False, right_down=False, left_up=True, right_up=False
                            )
        left_foot_skeleton = cgd.draw_slope_1p5_diagonal(min(r for r,c in left_calf_skeleton), 
                                        min(c for r,c in left_calf_skeleton if r==min(r for r,c in left_calf_skeleton)), 
                                        min(r for r,c in left_calf_skeleton)-3, 
                                        left_down=False, right_down=False, left_up=True, right_up=False
                            )
        global calf_pivot
        calf_pivot = (min(r for r,c in left_thigh_skeleton), 
                      max(c for r,c in left_thigh_skeleton if r==min(r for r,c in left_thigh_skeleton)))
        
        
        left_thigh = []
        for loc in left_thigh_skeleton:
            n=2 if loc[0]>max(r for r,c in left_thigh_skeleton)-4 else 1
            left_thigh+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=n) if pt not in hair+head+chocker+torso]
        left_calf = []
        for loc in left_calf_skeleton:
            n=1 if loc[0]>max(r for r,c in left_calf_skeleton)-3 else 0
            left_calf+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=n) if pt not in hair+head+chocker+torso]
        
        left_foot = []
        for loc in left_foot_skeleton:
            n=1 if loc[0]==max(r for r,c in left_foot_skeleton)-1 else 0
            left_foot+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=n) if pt not in hair+head+chocker+torso]
        
        left_foot+=cgd.draw_slope_1p5_diagonal(min(r for r,c in left_calf_skeleton), 
                                        min(c for r,c in left_calf_skeleton if r==min(r for r,c in left_calf_skeleton))-1, 
                                        min(r for r,c in left_calf_skeleton)-3, 
                                        left_down=False, right_down=False, left_up=True, right_up=False
                            )
        shoulder = cg.hex_neighbours_n(min(r for r,c in torso),
                                       min(c for r,c in torso if r==min(r for r,c in torso))-1, n=2
                  )+cg.hex_neighbours_n(min(r for r,c in torso),
                                       max(c for r,c in torso if r==min(r for r,c in torso))+1, n=2
                  )
        cape_raw = cg.random_walks((max(r for r,c in head)+1, head_center_col), 15, hex_rc_arr,
                                   down_weight=5, left_weight=3, right_weight=2, up_weight=0, seed=0)
        cape_raw_part2 = cg.random_walks((max(r for r,c in head)+1, head_center_col), 15, hex_rc_arr,
                                   down_weight=3, left_weight=6, right_weight=2, up_weight=0, seed=1)
        cape_raw_part3 = cg.random_walks((max(r for r,c in head)+1, head_center_col), 15, hex_rc_arr,
                                   down_weight=3, left_weight=2, right_weight=7, up_weight=0, seed=1)
        cape_back =set([item for sublist in cape_raw+cape_raw_part2+cape_raw_part3 for item in sublist])
        
        cape_frill_raw = cg.random_walks((min(r for r,c in torso),
                                                min(c for r,c in shoulder if r==min(r for r,c in torso))), 2, hex_rc_arr,
                                   down_weight=5, left_weight=2, right_weight=3, up_weight=0, seed=1
                                    )+cg.random_walks((min(r for r,c in torso),
                                                max(c for r,c in shoulder if r==min(r for r,c in torso))), 2, hex_rc_arr,
                                   down_weight=5, left_weight=3, right_weight=2, up_weight=0, seed=1)
        
        cape_front_raw_part1 = cg.random_walks((min(r for r,c in torso),
                                                min(c for r,c in shoulder if r==min(r for r,c in torso))), 4, hex_rc_arr,
                                   down_weight=5, left_weight=3, right_weight=2, up_weight=0, seed=0)
        cape_front_raw_part2 = cg.random_walks((min(r for r,c in torso),
                                                max(c for r,c in shoulder if r==min(r for r,c in torso))), 4, hex_rc_arr,
                                   down_weight=5, left_weight=3, right_weight=2, up_weight=0, seed=0)
        cape_front =set([item for sublist in cape_front_raw_part1+cape_front_raw_part2 for item in sublist])
        cape_fril =set([item for sublist in cape_frill_raw+cape_front_raw_part2 for item in sublist])
        
        keys = ["cape_back", 
                
                "head" , "shoulder","chocker",                 
                "eyes", "eye_balls", "eye_sockets", "hair", "torso", "right_leg", 
               "left_thigh", "left_calf", "left_foot",
                
                "cape_fril", "cape_front", ]
        colors = [[cgc.hex_to_rgb("#080014"), cgc.hex_to_rgb("#25005a"), 'row'],  
                  
                  [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'],  [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'], [cgc.hex_to_rgb("#ffd009")],
                  
                  [[0.9, 0.9, 0.9]],  [cgc.hex_to_rgb("#8000ff")],[cgc.hex_to_rgb("#b36281")],
                 [[0.8, 0.8, 0.8]]
                 ,  [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'], [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'],
                  [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'], [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'],
                   [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'],
                 [cgc.hex_to_rgb("#9a057e")], [cgc.hex_to_rgb("#350081")]
                 ]
    elif version == "Shiriusu static":
        head = cg.hex_neighbours_n(eye_center_row+4, head_center_col, n=1
                                  )+cg.hex_neighbours_n(eye_center_row, head_center_col, n=3
                                  )
        eyes = cg.hex_neighbours_n(eye_center_row, head_center_col+1, n=1)
        eye_balls =  cg.hex_neighbours_n(eye_center_row, head_center_col+1, n=0
                                 )
        eye_sockets = [(r,c) for r,c in eyes if r==max(r for r,c in eyes)]
        hair = cgd.verticle_line(min(r for r,c in head)+2, min(c for r,c in head if r==min(r for r,c in head)+2)+2, 
                                 max(r for r,c in head)+2, bend = 'left'
               )+cgd.verticle_line(min(r for r,c in head)+4, min(c for r,c in head if r==min(r for r,c in head)+4), 
                                 max(r for r,c in head)-1, bend = 'left'
               )+[pt for pt in cgd.verticle_line(min(r for r,c in head), max(c for r,c in head if r==min(r for r,c in head))+1, 
                                 max(r for r,c in head)+3, bend = 'right') if pt not in head
                 ]
        neck_raw = cgd.horizontal_lines([(max(r for r,c in head)+1, (head_center_col-2, head_center_col+2))])
        chocker = []
        for loc in neck_raw:
            chocker+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=1) if pt not in hair+head]
        
        torso_skeleton = [(r,c) for r,c in cg.hex_neighbours_n(max(r for r,c in chocker)+1, head_center_col-10, n=10,
                                                               keep_origin =False , return_frontier=True)[-1] 
                          if r>=max(r for r,c in chocker)+1 and c> head_center_col-10]
        torso =[]# torso_skeleton
        
        for loc in torso_skeleton:
            n=3 if loc[0]<=max(r for r,c in chocker)+3 else 2
            torso+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=n) if pt not in hair+head+chocker]
        
        right_leg_skeleton = cgd.verticle_line(max(r for r,c in torso_skeleton), 
                                               max(c for r,c in torso_skeleton if r==max(r for r,c in torso_skeleton))-4, 
                                 max(r for r,c in hex_rc_arr), bend = 'right')
        right_leg =[]# right_leg_skeleton
        for loc in right_leg_skeleton:
            n=2 if loc[0]<=max(r for r,c in torso_skeleton)+4 else 1
            right_leg+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=n) if pt not in hair+head+chocker+torso]
        
        left_thigh_skeleton = cgd.draw_slope_0p5_diagonal(max(r for r,c in torso_skeleton), 
                                        max(c for r,c in torso_skeleton if r==max(r for r,c in torso_skeleton))-4, 
                                        min(r for r,c in neck_raw), left_down=False, right_down=False, left_up=True, right_up=False)
        
        left_thigh = []
        for loc in left_thigh_skeleton:
            n=2 if loc[0]>max(r for r,c in left_thigh_skeleton)-4 else 1
            left_thigh+=[pt for pt in cg.hex_neighbours_n(loc[0], loc[1], n=n) if pt not in hair+head+chocker+torso]
       
        shoulder = cg.hex_neighbours_n(min(r for r,c in torso),
                                       min(c for r,c in torso if r==min(r for r,c in torso))-1, n=2
                  )+cg.hex_neighbours_n(min(r for r,c in torso),
                                       max(c for r,c in torso if r==min(r for r,c in torso))+1, n=2
                  )
        cape_raw = cg.random_walks((max(r for r,c in head)+1, head_center_col), 15, hex_rc_arr,
                                   down_weight=5, left_weight=3, right_weight=2, up_weight=0, seed=0)
        cape_raw_part2 = cg.random_walks((max(r for r,c in head)+1, head_center_col), 15, hex_rc_arr,
                                   down_weight=3, left_weight=6, right_weight=2, up_weight=0, seed=1)
        cape_raw_part3 = cg.random_walks((max(r for r,c in head)+1, head_center_col), 15, hex_rc_arr,
                                   down_weight=3, left_weight=2, right_weight=7, up_weight=0, seed=1)
        cape_back =set([item for sublist in cape_raw+cape_raw_part2+cape_raw_part3 for item in sublist])
        
        cape_frill_raw = cg.random_walks((min(r for r,c in torso),
                                                min(c for r,c in shoulder if r==min(r for r,c in torso))), 2, hex_rc_arr,
                                   down_weight=5, left_weight=2, right_weight=3, up_weight=0, seed=1
                                    )+cg.random_walks((min(r for r,c in torso),
                                                max(c for r,c in shoulder if r==min(r for r,c in torso))), 2, hex_rc_arr,
                                   down_weight=5, left_weight=3, right_weight=2, up_weight=0, seed=1)
        
        cape_front_raw_part1 = cg.random_walks((min(r for r,c in torso),
                                                min(c for r,c in shoulder if r==min(r for r,c in torso))), 4, hex_rc_arr,
                                   down_weight=5, left_weight=3, right_weight=2, up_weight=0, seed=0)
        cape_front_raw_part2 = cg.random_walks((min(r for r,c in torso),
                                                max(c for r,c in shoulder if r==min(r for r,c in torso))), 4, hex_rc_arr,
                                   down_weight=5, left_weight=3, right_weight=2, up_weight=0, seed=0)
        cape_front =set([item for sublist in cape_front_raw_part1+cape_front_raw_part2 for item in sublist])
        cape_fril =set([item for sublist in cape_frill_raw+cape_front_raw_part2 for item in sublist])
        
        keys = ["cape_back", 
                
                "head" , "shoulder","chocker",                 
                "eyes", "eye_balls", "eye_sockets", 
                
                "hair", "torso", "right_leg", 
                
               "left_thigh", 
                
                "cape_fril", "cape_front", ]
        colors = [[cgc.hex_to_rgb("#080014"), cgc.hex_to_rgb("#25005a"), 'row'],  
                  
                  [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'],  [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'], [cgc.hex_to_rgb("#ffd009")],
                  
                  [[0.9, 0.9, 0.9]],  [cgc.hex_to_rgb("#8000ff")],[cgc.hex_to_rgb("#b36281")],
                 [[0.8, 0.8, 0.8]],  [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'], [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'],
                  
                  [[0.95, 0.95, 0.95], [1,1,1] , 'striperow'], 
                 [cgc.hex_to_rgb("#9a057e")], [cgc.hex_to_rgb("#350081")]
                 ]
        
    elif version == "invisible hands":
        hands = []
        cols = np.arange(0, max(c for r,c in hex_rc_arr)+4, 4)
        for c, col in enumerate(cols):
            hands+=set(cg.random_walks((-1, col), 1, hex_rc_arr,
                                   down_weight=5, left_weight=2, right_weight=2, up_weight=0, seed=c+10)[0])
        keys = ["hands"]
        colors = [[ [0,0,0], cgc.hex_to_rgb("#6e00dc"),'row'],  ]
    elif version == "chain":
        
        chain=set(cg.random_walks((-1,  4), 1, hex_rc_arr,
                                   down_weight=3, left_weight=0, right_weight=7, up_weight=0, seed=30
                  )[0]+cg.random_walks((-1,  max(c for r,c in hex_rc_arr)), 1, hex_rc_arr,
                                   down_weight=3, left_weight=12, right_weight=0, up_weight=0, seed=30)[0])
        keys = ["chain"]
        colors = [[cgc.hex_to_rgb("#fffd5f"), cgc.hex_to_rgb("#ffde00"),'row', 'sigmafactor=2.5'],  ]
    local_vars = locals()
                
    return cgc.keep_top_color({k: [local_vars[k], c] for k, c in zip(keys, colors)})




center_row = (max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 3*2
center_col = max(c for r, c in hex_rc_arr) // 3

Petelgeuse_loc = (center_row, center_col)

char_dict_ = {
    'chain': draw_char(center_row, center_col, hex_rc_arr,"chain"),
'invisible hands': draw_char(center_row, center_col, hex_rc_arr,"invisible hands"),
    'Petelgeuse': draw_char(center_row, center_col, hex_rc_arr,"Petelgeuse"),
      'Shiriusu': draw_char(10, max(c for r, c in hex_rc_arr)-10, hex_rc_arr,"Shiriusu"),
  
}

for char, dict_ in char_dict_.items(): 
        
    for key in dict_.keys():
        part_RAW  = dict_.get(key)[0]
        part = [pt for pt in part_RAW if pt in hex_rc_arr]
        

        if len(part)==0:
            continue
        select_part= cg.select_mask(part,hex_rc_arr)
            
        colors = dict_.get(key)[1] 

        m = re.search(r"sigmafactor\s*=\s*([\d.]+)", str(colors))
        sigmafactor = float(m.group(1)) if m else 1.
        
        m_alpha = re.search(r"alpha\s*=\s*([\d.]+)", str(colors))
        alpha = float(m_alpha.group(1)) if m_alpha else 1.
        old_colors = hex_colors.copy()
    
        is_single_with_modifier = len(colors) == 2 and isinstance(colors[1], str) and ('sigmafactor' in colors[1] or 'alpha' in colors[1])

        is_striped = len(colors) == 3 and isinstance(colors[-1], str) and 'stripe' in colors[-1]
        if is_striped:
            stripe_sort = 'row' if 'row' in colors[-1] else 'col'
            stripe_target_colors = cgc.color_stripe(hex_rc_arr, STRIPE_WIDTH=1,
                                                    STRIPE_PALETTE=[colors[0], colors[1]], sort=stripe_sort)
            hex_colors[select_part] = np.array([cgc.select_normal_color([True], c, np.ones(3)*sigma_color*sigmafactor)[0]
                                                  for c in stripe_target_colors[select_part]
                                                 ])

            continue
        if len(colors) == 1 or is_single_with_modifier:
            hex_colors[select_part] = cgc.select_normal_color(select_part, colors[0], np.ones(3)*sigma_color*sigmafactor) 

        else:
            if len(colors) == len(hex_rc_arr):
                #FULLY DEFINED COLORS
                for idx in np.where(select_part)[0]:
                    hex_colors[idx] = cgc.select_normal_color([True], colors[idx], np.ones(3) * sigma_color*sigmafactor)[0]
            else:
                sort_info = colors[-1]
                if 'hex' in str(sort_info):
                    #print('sored by hex')

                    center =sort_info[0]
                    n_layers = sort_info[1]
                    start_n = sort_info[2]
                    end_n=sort_info[3]
                    if 'sigmoid' in str(sort_info):
                        mode = 'sigmoid'
                    else:
                        mode = 'linear'

                    #print(mode)
                    hex_colors = cgc.color_hex_gradient(part,colors[0],colors[1], hex_rc_arr, 
                            hex_colors, center, n_layers,
                            sigma_color=sigma_color*sigmafactor, end_weight=0.01, period=None, mode=mode,
                            start_n=start_n, end_n=end_n)
                elif 'col' in sort_info:
                    #print(key)
                    #print('col gradient')
                    if 'max' in sort_info:
                        pivot = 'max'
                    elif 'min' in sort_info:
                        pivot = 'min'
                    else:
                        pivot = None
                    if 'sigmoid' in sort_info:
                        mode = 'sigmoid'
                    else:
                        mode = 'linear'
                    print('mode', mode)
                    hex_colors = cgc.color_row_gradient(part, 
                            colors[0],colors[1],
                            hex_rc_arr, hex_colors, sort = 'col', sigma_color = sigma_color*sigmafactor,
                                                        end_weight= 0.01, mode = mode, pivot=pivot ) 

                else:
                    #print(key)
                    #print('row gradient')

                    if 'sigmoid' in sort_info:
                        mode = 'sigmoid'
                    else:
                        mode = 'linear'

                    if 'max' in sort_info:
                        pivot = 'max'
                    elif 'min' in sort_info:
                        pivot = 'min'
                    else:
                        pivot = None

                    print('mode', mode, 'pivot', pivot)

                    hex_colors = cgc.color_row_gradient(part, 
                            colors[0],colors[1],
                            hex_rc_arr, hex_colors, sort = 'row', sigma_color = sigma_color*sigmafactor, 
                                                        end_weight= 0.01, mode = mode, pivot=pivot )
        
        hex_colors[select_part] = (alpha * hex_colors[select_part]) + ((1 - alpha) * old_colors[select_part])     
pc.set_facecolor(hex_colors)
pc = PatchCollection(patches, facecolor=hex_colors,
                        edgecolor='#bbba90', linewidth=0.4, zorder=z_order_max-1)
ax.add_collection(pc)
pc.set_facecolor(hex_colors)
OUTPUT_FOLDER = 'RESULT'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_FILE   = os.path.join(OUTPUT_FOLDER, 'ReZero_scene.'+DOC)

plt.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches='tight')
print('saved')