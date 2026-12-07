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
import itertools
import re
import astropy.units as u
import astropy.constants as const
from scipy.interpolate import interp1d
import os
import cg_plot_fn as cg
import cg_draw_fn as cgd
import cg_color_fn as cgc
import cg_draw_figure as cgf
import SOLN_MinPath as SOLN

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
    IMG_W=1280, IMG_H=720, HEX_R=10, DPI=DPI, hex_index = HEX_INDEX, z_order_max = z_order_max)
IMG_W_SCENE, IMG_H_SCENE, HEX_R, dx_hex_center, dy_hex_center = detail_info
sigma_color = 0.04

hex_colors = cgc.color_row_gradient(hex_rc_arr, 
                            [0,0,0],cgc.hex_to_rgb("##7cfbff"),
                            hex_rc_arr, hex_colors, sort = 'row', sigma_color = sigma_color*3,
                                                        end_weight= 0.01, mode = 'linear', pivot=None )
def draw_char(head_center_row, head_center_col, hex_rc_arr, version):
    
    if "Hinami" in version:
        head_raw, raw_body, line_dict, head_dict, neck, torso_dict, upperlimb_joint_dict, botlimb_joint_dict, thigh_dict, calf_dict, feet_dict, upperarm_dict, forearm_dict, hand_dict, plot_temp = cgf.draw_human_body(head_center_row, head_center_col, version="5")
        ln = SimpleNamespace(**line_dict)
        n_size = 2
        head = cg.hex_neighbours_n(head_center_row,head_center_col, n=n_size) 
        hair = [(r,c) for r,c in cgd.draw_trapezoid(head_center_row, head_center_col-n_size, head_center_col+n_size, 
                                                    max(r for r,c in head_raw)-1, 
                                  slope_left = 'inf', slope_right = 'inf', direction = 'lr',bend_left = 'left', bend_right = 'right'
                           )[-2]+cgd.draw_trapezoid(head_center_row-1, 
                                                    min(c for r,c in head_raw if r==head_center_row-1), 
                                                    max(c for r,c in head_raw if r==head_center_row-1), min(r for r,c in head_raw), 
                                  slope_left = '0.5', slope_right = '0.5', direction = 'rl',
                      bend_left = 'left', bend_right = 'right')[-2]
                if (r,c) not in raw_body]
        face = [pt for pt in head if pt not in hair]
        
        headband = [(min(r for r,c in head), min(c for r,c in head if r==min(r for r,c in head))), 
                     (min(r for r,c in head), head_center_col)]
        headband_acc = [(min(r for r,c in head), max(c for r,c in head if r==min(r for r,c in head)))]
        hair+=[(r,c) for r,c in head if r<head_center_row]+[(head_center_row, head_center_col),
                                                            (head_center_row, head_center_col-n_size),
                                                            (head_center_row, head_center_col+n_size),
                                                           ]
        collar = [(ln.shoulder_joint_r, head_center_col-1),
                 (ln.shoulder_joint_r, head_center_col+1)
                 ]+cgd.verticle_line(ln.shoulder_joint_r, head_center_col-2, ln.shoulder_joint_r+1, bend = 'right'
                        )+cgd.verticle_line(ln.shoulder_joint_r, head_center_col+2, ln.shoulder_joint_r+1, bend = 'left'
                        )
        top = [pt for pt in neck + cgd.draw_trapezoid(ln.shoulder_joint_r, head_center_col-1 , head_center_col+1 , ln.shoulder_joint_r+2, 
                                        slope_left = '0.5', slope_right = '0.5', direction = 'rl',
                                        bend_left = 'left', bend_right = 'right')[-2]if pt not in hair+face]
        
        removed_arm =[(r,c) for r,c in  hand_dict['hand']+forearm_dict['forearm'] if r>ln.elbow_r+1]
        modified_arm = cgd.horizontal_lines([(ln.elbow_r+1, (min(c for r,c in forearm_dict['forearm'] if r==ln.elbow_r+1)-1,
                                                            max(c for r,c in forearm_dict['forearm'] if r==ln.elbow_r+1)+1))]
                                           )
        modified_hand = cgd.verticle_line(ln.elbow_r, head_center_col, ln.elbow_r-2, bend = 'left'
                        )+cgd.verticle_line(ln.elbow_r, head_center_col, ln.elbow_r-2, bend = 'right'
                        )+cgd.verticle_line(ln.elbow_r, head_center_col, ln.elbow_r+1, bend = 'left'
                        )+cgd.verticle_line(ln.elbow_r, head_center_col, ln.elbow_r+1, bend = 'right'
                        )
        raw_body_modified = [pt for pt in raw_body if pt not in removed_arm]+modified_arm+modified_hand
        sweater = [(r,c) for r,c in raw_body_modified if r>=ln.shoulder_joint_r and r<=ln.femoral_head_r
                   and (r,c) not in modified_hand+modified_arm+top
                  ]+[pt for pt in cgd.draw_block((ln.shoulder_joint_r, (min(c for r,c in raw_body_modified if r== ln.shoulder_joint_r)+1,
                                                         max(c for r,c in raw_body_modified if r== ln.shoulder_joint_r)-1)), 
                                  ln.femoral_head_r) if pt not in modified_hand+modified_arm+top]
        sweater_sleeves = modified_arm
        sk = cgd.horizontal_lines([(max(r for r,c in sweater)+1, (min(c for r,c in raw_body_modified if r==max(r for r,c in sweater)+1)-1,
                                                            max(c for r,c in raw_body_modified if r==max(r for r,c in sweater)+1)+1)),
                                   (max(r for r,c in sweater)+2, (min(c for r,c in raw_body_modified if r==max(r for r,c in sweater)+2 
                                                                      and c <head_center_col)-1,
                                                            max(c for r,c in raw_body_modified if r==max(r for r,c in sweater)+2 
                                                                and c <head_center_col))),
                                   (max(r for r,c in sweater)+2, (min(c for r,c in raw_body_modified if r==max(r for r,c in sweater)+2 
                                                                      and c >head_center_col),
                                                            max(c for r,c in raw_body_modified if r==max(r for r,c in sweater)+2 
                                                                and c >head_center_col)+1)),
                                  ])
        tights = [(r,c) for r,c in raw_body_modified if r>max(rr for rr,cc in sk) and r<=ln.gastrocnemius_end_r]
        boots = [(r,c) for r,c in raw_body_modified if r>max(rr for rr,cc in tights)]
        
        if 'human' in version:
        
            red_eyes = []
            red_eye_color = [[1, 0, 0]]
            hair_color = [cgc.hex_to_rgb("#b18910")]
        elif 'ghoul' in version:
            hair_color = [cgc.hex_to_rgb("#b18910"),cgc.hex_to_rgb("#4f3913")]
            red_eyes = [(r,c) for r,c in face if r<=head_center_row and (r,c) not in hair]
            red_eye_color = [[1, 0, 0]]
            
        keys = ["raw_body_modified" , "face","hair", 
                "headband", "headband_acc",  
                
                "top", 
                
                "sweater", "sweater_sleeves", "collar",
                
                "modified_hand", "sk", "tights", "boots",  "red_eyes", ]
        colors = [ [[0, 0, 0]],  [cgc.hex_to_rgb("#fee9d2")],hair_color, 
                  [[0.3, 0.3, 0.3],"sigmafactor=3"], [[0.85, 0.85, 0.85],"sigmafactor=0."], 
                  
                  [[0, 0, 0]], 
                  
                  [cgc.hex_to_rgb("#d5c794") , cgc.hex_to_rgb("#a89e7c")] , [cgc.hex_to_rgb("#d5c794") ], [cgc.hex_to_rgb("#faaa22"),"sigmafactor=2." ],  
                  
                  [cgc.hex_to_rgb("#fee9d2")],
                 [cgc.hex_to_rgb("#80cace"),"sigmafactor=3"],[cgc.hex_to_rgb("#f7f047")],[cgc.hex_to_rgb("#aaa283")],
                 
                 red_eye_color, ]
    
    
    if "Touka" in version:
        if 'mask' in version:
            n_size = 3

            rabbit_mask = cg.hex_neighbours_n(head_center_row, head_center_col, n=n_size)
            rabbit_mask_ear = cgd.verticle_line(head_center_row, head_center_col+1, head_center_row-n_size-n_size-n_size+1, bend = 'right'
                            )+cgd.verticle_line(head_center_row, head_center_col+1, head_center_row-n_size-n_size-n_size+1, bend = 'left'
                            )+cgd.draw_slope_0p5_diagonal(head_center_row, head_center_col, head_center_row-n_size-n_size-n_size+2, 
                                                          left_down=True, right_down=True, left_up=True, right_up=False
                            )+cgd.draw_slope_0p5_diagonal(head_center_row, head_center_col-1, head_center_row-n_size-n_size+1, 
                                                          left_down=True, right_down=True, left_up=True, right_up=False
                            )
            pink_ear = [pt for pt in  cgd.draw_slope_0p5_diagonal(head_center_row, head_center_col-1, head_center_row-n_size-1, 
                                                          left_down=True, right_down=True, left_up=True, right_up=False
                            )+cgd.verticle_line(head_center_row, head_center_col+1, head_center_row-n_size-2, bend = 'left'
                            ) if pt not in rabbit_mask]
            eyes = [(head_center_row, min(c for r,c in rabbit_mask if r==head_center_row)+1),
                    (head_center_row-1, max(c for r,c in rabbit_mask if r==head_center_row-1)-2),
                   ]
            rabbit_nose = cgd.verticle_line(head_center_row+1, min(c for r,c in rabbit_mask if r==head_center_row+1)+3, 
                                            head_center_row+2, bend = 'left'
                            )+[(head_center_row+1, min(c for r,c in rabbit_mask if r==head_center_row+1)+2)]
            
            wig = cg.hex_neighbours_n(head_center_row, head_center_col+1, n=n_size
                                  )+cg.random_walks((max(r for r,c in rabbit_mask), 
                                                     min(c for r,c in rabbit_mask if r==max(r for r,c in rabbit_mask))-1
                                                    ), 1, hex_rc_arr, down_weight=3, left_weight=1, right_weight=0, up_weight=0, seed=1, 
                                                    max_steps=6
                               )[0]+cg.random_walks((max(r for r,c in rabbit_mask), 
                                                     max(c for r,c in rabbit_mask if r==max(r for r,c in rabbit_mask))+2
                                                    ), 1, hex_rc_arr, down_weight=3, left_weight=1, right_weight=0, up_weight=0, seed=1, 
                                                    max_steps=6
                               )[0]
        
            collar = [pt for pt in cgd.draw_trapezoid(max(r for r,c in rabbit_mask), 
                                        min(c for r,c in rabbit_mask if r==max(r for r,c in rabbit_mask))-2, 
                                        max(c for r,c in rabbit_mask if r==max(r for r,c in rabbit_mask))+3, 
                                        max(r for r,c in rabbit_mask)+3, slope_left = '0.5', slope_right = '0.5', direction = 'rl',
                      bend_left = 'left', bend_right = 'right')[-2] if pt not in rabbit_mask]
            cape = cg.hex_neighbours_n(head_center_row, head_center_col+1, n=n_size+n_size
                                      )+collar+cgd.draw_trapezoid(max(r for r,c in collar), 
                                        min(c for r,c in collar if r==max(r for r,c in collar))-1, 
                                        max(c for r,c in collar if r==max(r for r,c in collar))+3, 
                                        max(r for r,c in hex_rc_arr), slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                      bend_left = 'left', bend_right = 'right')[-2]

            cape_dark = [(r,c) for r,c in cape if r<=max(r for r,c in rabbit_mask) and (r,c) in 
                        cg.hex_neighbours_n(head_center_row, head_center_col, n=n_size+n_size)]
            cape_light = [(r,c) for r,c in cape if (r,c) not in cape_dark]


            keys = ["cape_light", "cape_dark",
                    "wig", 
                    "rabbit_mask", "rabbit_mask_ear", "pink_ear", "eyes", "rabbit_nose" ,  ]

            colors = [[cgc.hex_to_rgb("#4b2593"), cgc.hex_to_rgb("#230f48"), 'col min'],[cgc.hex_to_rgb("#230f48"), [0, 0, 0], 'col min'], 
                      [cgc.hex_to_rgb("#e573bb")],  
                      [[0.8, 0.8, 0.8]],  [[0.8, 0.8, 0.8]],   [cgc.hex_to_rgb("#debad1")], [[0, 0, 0]],    [[0.95, 0.95, 0.95]],
                    [cgc.hex_to_rgb("#fee9d2")], [cgc.hex_to_rgb("#4b2593")],]
        
        if 'ghoul' in version:    
            n_size = 3
            raw_head = cg.hex_neighbours_n(head_center_row, head_center_col, n=n_size)
            
            head = raw_head
            hair_part0 = [(r,c) for r,c in head if r<head_center_row-1
                         ]+cgd.draw_slope_0p5_diagonal(min(r for r,c in head), 
                                                       max(c for r,c in head if r==min(r for r,c in head)), head_center_row, 
                                                       left_down=False, right_down=True, left_up=True, right_up=True
                         )
            hair_part1 = cgd.draw_trapezoid(min(r for r,c in head), 
                                        min(c for r,c in head if r==min(r for r,c in head)), 
                                        min(c for r,c in head if r==min(r for r,c in head))+1, 
                                        head_center_row+1, slope_left = '0.5', slope_right = 'inf', direction = 'll',
                      bend_left = 'left', bend_right = 'left')[-2]
            hair_part2 = cgd.draw_trapezoid(max(r for r,c in hair_part1), 
                                        min(c for r,c in hair_part1 if r==max(r for r,c in hair_part1)), 
                                        max(c for r,c in hair_part1 if r==max(r for r,c in hair_part1)), 
                                        max(r for r,c in head), slope_left = '0.5', slope_right = '0.5', direction = 'll',
                      bend_left = 'left', bend_right = 'left')[-2]
            hair = [pt for pt in hair_part0+hair_part1+hair_part2 if pt in head
                   ]+cgd.verticle_line(head_center_row, max(c for r,c in head if r==head_center_row),  max(r for r,c in head), 
                                       bend = 'left'
                   )+cgd.verticle_line(head_center_row, min(c for r,c in head if r==head_center_row),  max(r for r,c in head), 
                                       bend = 'right'
                   )
            face = [pt for pt in head if pt not in hair]
            
            
            collar = [pt for pt in cgd.draw_trapezoid(max(r for r,c in raw_head), 
                                        min(c for r,c in raw_head if r==max(r for r,c in raw_head))-2, 
                                        max(c for r,c in raw_head if r==max(r for r,c in raw_head))+3, 
                                        max(r for r,c in raw_head)+3, slope_left = '0.5', slope_right = '0.5', direction = 'rl',
                      bend_left = 'left', bend_right = 'right')[-2] if pt not in raw_head]
            cape = cg.hex_neighbours_n(head_center_row, head_center_col+1, n=n_size+n_size
                                      )+collar+cgd.draw_trapezoid(max(r for r,c in collar), 
                                        min(c for r,c in collar if r==max(r for r,c in collar))-1, 
                                        max(c for r,c in collar if r==max(r for r,c in collar))+3, 
                                        max(r for r,c in hex_rc_arr), slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                      bend_left = 'left', bend_right = 'right')[-2]

            cape_dark = [(r,c) for r,c in cape if r<=max(r for r,c in raw_head) and (r,c) in 
                        cg.hex_neighbours_n(head_center_row, head_center_col, n=n_size+n_size)]
            cape_light = [(r,c) for r,c in cape if (r,c) not in cape_dark]
            
            black_eye = cg.hex_neighbours_n(head_center_row, head_center_col+1, n=1)#[(r,c) for r,c in face if r<head_center_row]
            red_eye = [(head_center_row, head_center_col+1)
                      ]
            keys = ["cape_light", "cape_dark","face", "hair", "black_eye", "red_eye",
                   ]

            colors = [[cgc.hex_to_rgb("#4b2593"), cgc.hex_to_rgb("#230f48"), 'col min'],[cgc.hex_to_rgb("#230f48"), [0, 0, 0], 'col min'], 
                     [cgc.hex_to_rgb("#fee9d2")],[cgc.hex_to_rgb("#4b1393"), cgc.hex_to_rgb("#250a48")],
                     [[0, 0, 0]], [[1,0,0]]
                     ]
        
        
    local_vars = locals()
    return cgc.keep_top_color({k: [local_vars[k], c] for k, c in zip(keys, colors)})

def draw_soln_functions(version, other_info ):
    if version == 'foam':
        [PIVOT_loc, D_foam,  N_SAMPLES, R0, foam_x_left_fixed, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W,CANVAS_PHYSICAL_H] = other_info
        soln = SOLN.MinimumPathFixedEndpoints(
                bc_left=(foam_x_left_fixed, R0),
                bc_right=(foam_x_left_fixed + D_foam, R0),
                length=100.*u.m,
            )
        x_foam = np.linspace(foam_x_left_fixed.to_value(u.m),
                      (foam_x_left_fixed + D_foam).to_value(u.m), N_SAMPLES) * u.m
        y_foam_top = soln.foam_shape(x_foam)
        x_foam = x_foam.value
        y_foam_bot = -y_foam_top
        x_waist, y_waist = soln.foam_waist()
        
        grid_hex_rc_top = cg.fn2grid(x_foam, y_foam_top,DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=x_waist, PIVOT_COL_Y=y_waist,
                                        detail_info=detail_info, square=False, 
                                 input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H ))
        grid_hex_rc_bot = cg.fn2grid(x_foam, y_foam_bot,DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=x_waist, PIVOT_COL_Y=-y_waist,
                                        detail_info=detail_info, square=False, 
                                 input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H ))
        
        result = [list(set(grid_hex_rc_top)), list(set(grid_hex_rc_bot))]
        
        
    if version == 'foam region':
        [PIVOT_loc, D_foam,  N_SAMPLES, R0, foam_x_left_fixed] = other_info
        
        soln = SOLN.MinimumPathFixedEndpoints(
                bc_left=(foam_x_left_fixed, R0),
                bc_right=(foam_x_left_fixed + D_foam, R0),
                length=100.*u.m  ,
            )
        x_foam = np.linspace(foam_x_left_fixed.to_value(u.m),
                      (foam_x_left_fixed + D_foam).to_value(u.m), N_SAMPLES) * u.m
        y_foam_top = soln.foam_shape(x_foam)
        x_foam = x_foam.value
        y_foam_bot = -y_foam_top
        x_waist, y_waist = soln.foam_waist()
        
        grid_hex_rc, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H = cg.fn2grid(x_foam, y_foam_top,
                                        DOMAIN_W_SCALE=1., DOMAIN_H_SCALE=2.,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=x_waist, PIVOT_COL_Y=y_waist,
                                        detail_info=detail_info, square=False, return_DOMAIN = True
                                    )
        
        result = [list(set(grid_hex_rc)), DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W,CANVAS_PHYSICAL_H ]
        
    if version == 'chain':
        [PIVOT_loc, bc_left, bc_right, L, N_SAMPLES, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W,CANVAS_PHYSICAL_H] = other_info
        
        
        soln = SOLN.MinimumPathFixedEndpoints(
                bc_left=bc_left, bc_right=bc_right, length=L,
            )
        x_chain = np.linspace(bc_left[0].to_value(u.m), bc_right[0].to_value(u.m), N_SAMPLES) * u.m
        y_chain = soln.chain_shape(x_chain)
        x_chain = x_chain.value
        x_min_local = np.clip(soln.chain_x0, 0.0, soln.D)
        x_min = x_min_local + soln.x_left
        y_min = soln.chain_shape(np.array([x_min]) * u.m)[0]
        
        weightx_left = abs(x_chain.min() - x_min)
        weighty_left = abs(max(y_chain[x_chain<x_min]) - y_min)
        
        weightx_right = abs(x_chain.max() - x_min)
        weighty_right = abs(max(y_chain[x_chain>x_min]) - y_min)
        
        
        grid_hex_rc = cg.fn2grid( x_chain, y_chain,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=x_min, PIVOT_COL_Y=y_min,
                                        detail_info=detail_info, square=False, 
                                   input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H ) )
        
        result = [list(set(grid_hex_rc)), weightx_left, weighty_left, weightx_right, weighty_right]
    if version == 'chain region':
        [PIVOT_loc, bc_left, bc_right, L, N_SAMPLES] = other_info
        
        
        soln = SOLN.MinimumPathFixedEndpoints(
                bc_left=bc_left, bc_right=bc_right, length=L,
            )
        x_chain = np.linspace(bc_left[0].to_value(u.m), bc_right[0].to_value(u.m), N_SAMPLES) * u.m
        y_chain = soln.chain_shape(x_chain)
        
        x_chain = x_chain.value
        x_min_local = np.clip(soln.chain_x0, 0.0, soln.D)
        x_min = x_min_local + soln.x_left
        y_min = soln.chain_shape(np.array([x_min]) * u.m)[0]
        
        grid_hex_rc, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H = cg.fn2grid( x_chain, y_chain,
                                        DOMAIN_W_SCALE=1.5, DOMAIN_H_SCALE=1.,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=x_min, PIVOT_COL_Y=y_min,
                                        detail_info=detail_info, square=False, return_DOMAIN = True
                                    )
        
        result = [list(set(grid_hex_rc)), DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W,CANVAS_PHYSICAL_H ]
    return result


foam_pivot = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2, 
              (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 3)

chain_pivot = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2+15, max(c for r, c in hex_rc_arr) // 4*3 )

hinami_pivot = (foam_pivot[0]-8, foam_pivot[1])
Touka_pivot = (chain_pivot[0]-5, chain_pivot[1])

N = 100
left_start, left_end = np.array([4.0, 10.0]), np.array([3.0, 12.0])
right_start, right_end = np.array([6.0, 10.0]), np.array([15.0, 20.0])
L_start, L_end = 6.0, 20.0
frac = np.linspace(0.0, 1.0, N)   # interpolation fraction 0->1 across the N steps

bc_left_values = [((left_start + (left_end - left_start) * f)[0] * u.m,
                       (left_start + (left_end - left_start) * f)[1] * u.m)
                      for f in frac]
bc_right_values = [((right_start + (right_end - right_start) * f)[0] * u.m,
                        (right_start + (right_end - right_start) * f)[1] * u.m)
                       for f in frac]
L_values = [(L_start + (L_end - L_start) * f) * u.m for f in frac]
[_, chain_DOMAIN_W, chain_DOMAIN_H, chain_CANVAS_PHYSICAL_W,chain_CANVAS_PHYSICAL_H ] =draw_soln_functions('chain region', 
                                                     [chain_pivot, bc_left_values[-1], bc_right_values[-1], L_values[-1], 1000] )

foam_x_left_fixed = 0.* u.m   
R0 = 12.0 * u.m    
D_foam_values = np.linspace(0.15, 1.15, N) * R0

[_, foam_DOMAIN_W, foam_DOMAIN_H, foam_CANVAS_PHYSICAL_W,foam_CANVAS_PHYSICAL_H ] =draw_soln_functions('foam region', 
                                                     [foam_pivot, D_foam_values[-1], 1000, R0, foam_x_left_fixed] )


def draw_solns(current_snapshot, version, other_info = None):
    if version == 'chain':
        current_wing_snapshot = current_snapshot
        [bc_left_values, bc_right_values, L_values,
         chain_DOMAIN_W, chain_DOMAIN_H, chain_CANVAS_PHYSICAL_W,chain_CANVAS_PHYSICAL_H   ] =other_info
        
        current_bc_left = bc_left_values[current_wing_snapshot]
        current_bc_right = bc_right_values[current_wing_snapshot]
        current_L = L_values[current_wing_snapshot]
        [chain_grid_hex_rc, weightx_left, weighty_left, weightx_right, weighty_right] = draw_soln_functions('chain', 
                                            [chain_pivot, current_bc_left,current_bc_right, current_L, 800, 
                                             chain_DOMAIN_W, chain_DOMAIN_H, chain_CANVAS_PHYSICAL_W,chain_CANVAS_PHYSICAL_H ] )
        left_wing_skeleton = [(r,c) for r,c in chain_grid_hex_rc if c<=chain_pivot[1]]
        right_wing_skeleton = [(r,c) for r,c in chain_grid_hex_rc if c>=chain_pivot[1]]

        len_left_wing = len(left_wing_skeleton)
        len_right_wing = len(right_wing_skeleton)

        left_wing = cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=weighty_left//2, left_weight=weightx_left, right_weight=0, up_weight=weighty_left, 
                                    seed=current_wing_snapshot, 
                                    max_steps=max(1,len_left_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=weightx_left, right_weight=0, up_weight=weighty_left, 
                                    seed=int(current_wing_snapshot*2),
                                    max_steps=max(1,len_left_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=weightx_left*2, right_weight=0, up_weight=weighty_left, 
                                    seed=int(current_wing_snapshot*3),
                                    max_steps=max(1,len_left_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=weightx_left*3.5, right_weight=0, up_weight=weighty_left, 
                                    seed=int(current_wing_snapshot*3.5),
                                    max_steps=max(1,len_left_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=weightx_left*4, right_weight=0, up_weight=weighty_left, 
                                    seed=int(current_wing_snapshot*4),
                                    max_steps=max(1,len_left_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=weightx_left*4.5, right_weight=0, up_weight=weighty_left, 
                                    seed=int(current_wing_snapshot*4.5),
                                    max_steps=max(1,len_left_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=weightx_left*5, right_weight=0, up_weight=weighty_left, 
                                    seed=int(current_wing_snapshot*5),
                                    max_steps=max(1,len_left_wing)
                    )[0]


        right_wing = cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=weighty_right//2, left_weight=0, right_weight=weightx_right, up_weight=weighty_right, 
                                     seed=current_wing_snapshot, 
                                    max_steps=max(1,len_right_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=0, right_weight=weightx_right, up_weight=weighty_right, 
                                     seed=int(current_wing_snapshot*2), 
                                    max_steps=max(1,len_right_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=0, right_weight=weightx_right*2, up_weight=weighty_right, 
                                     seed=int(current_wing_snapshot*3), 
                                    max_steps=max(1,len_right_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=0, right_weight=weightx_right*3.5, up_weight=weighty_right, 
                                     seed=int(current_wing_snapshot*3.5), 
                                    max_steps=max(1,len_right_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=0, right_weight=weightx_right*4, up_weight=weighty_right, 
                                     seed=int(current_wing_snapshot*4), 
                                    max_steps=max(1,len_right_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=0, right_weight=weightx_right*4.5, up_weight=weighty_right, 
                                     seed=int(current_wing_snapshot*4.5), 
                                    max_steps=max(1,len_right_wing)
                    )[0]+cg.random_walks(chain_pivot, 1, hex_rc_arr, 
                                    down_weight=0, left_weight=0, right_weight=weightx_right*5, up_weight=weighty_right, 
                                     seed=int(current_wing_snapshot*5), 
                                    max_steps=max(1,len_right_wing)
                    )[0]
        wings = left_wing+right_wing
        keys = ["wings", ]

        colors = [[cgc.hex_to_rgb("#dd2138"),cgc.hex_to_rgb("#29050a"), 'sigmafactor=3.', 
                                           [chain_pivot, 100, 0, 100, 'hex', 'False']]
                 ]
        
    if version == 'foam top':
        current_top_snapshot = current_snapshot
        [foam_pivot, R0, foam_x_left_fixed, 
         foam_DOMAIN_W, foam_DOMAIN_H, foam_CANVAS_PHYSICAL_W,foam_CANVAS_PHYSICAL_H   ] =other_info
        
        current_D_foam_value = D_foam_values[current_top_snapshot]
        [foam_top_grid_hex_rc, foam_bot_grid_hex_rc] = draw_soln_functions('foam', [foam_pivot, current_D_foam_value,800, R0, 
                                                                                    foam_x_left_fixed,
                                                     foam_DOMAIN_W, foam_DOMAIN_H, foam_CANVAS_PHYSICAL_W,foam_CANVAS_PHYSICAL_H ] )

        top_skeleton = []
        top_ =[]

        for loc in foam_top_grid_hex_rc:
            if loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=8):
                n=1
            elif loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=12):
                n=2   
            elif loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=16):
                n=5  
            elif loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=20):
                n=7
            elif loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=30):
                n=3
            elif loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=35):
                n=2
            elif loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=40):
                n=1

            else:
                n=0
            if loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=20):
                top_skeleton+=[loc]
                if loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=20
                                             ) and loc not in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=18):
                    top_skeleton+=cg.hex_neighbours_n(loc[0], loc[1], n=1)

            top_ +=cg.hex_neighbours_n(loc[0], loc[1], n=n)
        top_ = list(set(top_))
        top_skeleton = list(set(top_skeleton))
        keys = ["top_", "top_skeleton"]

        colors = [ [cgc.hex_to_rgb("#78715c"),cgc.hex_to_rgb("#fffd53"), 
                                               [foam_pivot, 100, 0, 100, 'hex', 'False']] ,
                   [cgc.hex_to_rgb("#a16f7f"),cgc.hex_to_rgb("#dd2138"), 'sigmafactor=2.', 
                                               [foam_pivot, 100, 0, 100, 'hex', 'False']]
                 ]
    if version == 'foam bot':    
        current_bot_snapshot = current_snapshot
        [foam_pivot, R0, foam_x_left_fixed, 
         foam_DOMAIN_W, foam_DOMAIN_H, foam_CANVAS_PHYSICAL_W,foam_CANVAS_PHYSICAL_H   ] =other_info
        
        current_D_foam_value = D_foam_values[current_bot_snapshot]
        [foam_top_grid_hex_rc, foam_bot_grid_hex_rc] = draw_soln_functions('foam', [foam_pivot, current_D_foam_value,800, R0, 
                                                                                    foam_x_left_fixed,
                                                foam_DOMAIN_W, foam_DOMAIN_H, foam_CANVAS_PHYSICAL_W,foam_CANVAS_PHYSICAL_H ]  )

        bot_skeleton = []
        bot_ =[]
        deltas = itertools.cycle([3, 2, 3])
        for loc in foam_bot_grid_hex_rc:

            threshold = 0
            for i, d in enumerate(deltas):
                threshold += d
                if loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=threshold):
                    n = i % 3 + 1
                    break
            bot_ +=cg.hex_neighbours_n(loc[0], loc[1], n=n)


            if loc in cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=6, 
                                          keep_origin = False, return_frontier=True 
                                         )[-1]+cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=14, 
                                          keep_origin = False, return_frontier=True 
                                         )[-1]+cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=22, 
                                          keep_origin = False, return_frontier=True 
                                         )[-1]+cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=30, 
                                          keep_origin = False, return_frontier=True 
                                         )[-1]+cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=38, 
                                          keep_origin = False, return_frontier=True 
                                         )[-1]+cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=46, 
                                          keep_origin = False, return_frontier=True 
                                         )[-1]+cg.hex_neighbours_n(foam_pivot[0], foam_pivot[1], n=52, 
                                          keep_origin = False, return_frontier=True 
                                         )[-1]:
                bot_skeleton+=cg.hex_neighbours_n(loc[0], loc[1], n=1)

        bot_ = list(set(bot_))
        bot_skeleton = list(set(bot_skeleton))
        keys = ["bot_", "bot_skeleton"]

        colors = [  [cgc.hex_to_rgb("#78715c"),cgc.hex_to_rgb("#f1edd6"), 
                                               [foam_pivot, 100, 0, 100, 'hex', 'False']] ,
                   [cgc.hex_to_rgb("#dd2138"), 'sigmafactor=2.', ]
                 ]
    local_vars = locals()
    return cgc.keep_top_color({k: [local_vars[k], c] for k, c in zip(keys, colors)})
    
        
char_dict_ = {
    'foam top': draw_solns(99, 'foam top', other_info = [foam_pivot, R0, foam_x_left_fixed, 
         foam_DOMAIN_W, foam_DOMAIN_H, foam_CANVAS_PHYSICAL_W,foam_CANVAS_PHYSICAL_H   ]),
    'foam bot': draw_solns(60, 'foam bot', other_info = [foam_pivot, R0, foam_x_left_fixed, 
         foam_DOMAIN_W, foam_DOMAIN_H, foam_CANVAS_PHYSICAL_W,foam_CANVAS_PHYSICAL_H   ]),
    
    'hinami human': draw_char(hinami_pivot[0], hinami_pivot[1], hex_rc_arr,"Hinami human"),
    'hinami ghoul': draw_char(hinami_pivot[0], hinami_pivot[1], hex_rc_arr,"Hinami ghoul"),
    'chain': draw_solns(80, 'chain', other_info =  [bc_left_values, bc_right_values, L_values, chain_DOMAIN_W, chain_DOMAIN_H, chain_CANVAS_PHYSICAL_W,chain_CANVAS_PHYSICAL_H    ] ),
    
    
    "Touka mask": draw_char(Touka_pivot[0], Touka_pivot[1], hex_rc_arr,"Touka mask"),
    "Touka ghoul": draw_char(Touka_pivot[0], Touka_pivot[1], hex_rc_arr,"Touka ghoul"),
 
}

for char, dict_ in char_dict_.items(): 
        
    for key in dict_.keys():
        part_RAW  = dict_.get(key)[0]
        part = [pt for pt in part_RAW if pt in hex_rc_arr]
        
        if char == 'hinami human':
            part = [(r,c) for r,c in part if c>=hinami_pivot[1]]
        if char == 'hinami ghoul':
            part = [(r,c) for r,c in part if c<=hinami_pivot[1]]
        if char == 'Touka mask':
            part = [(r,c) for r,c in part if c<Touka_pivot[1]]
        if char == 'Touka ghoul':
            part = [(r,c) for r,c in part if c>=Touka_pivot[1]]
        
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

                    if 'False' in str(sort_info):
                        print('no input layer ')
                        hex_colors = cgc.color_hex_gradient(part,colors[0],colors[1], hex_rc_arr, 
                                hex_colors, center, n_layers,
                                sigma_color=sigma_color*sigmafactor, end_weight=0.01, period=None, mode=mode,
                                start_n=0, end_n=None, input_boundary=False )
                    else:
                        
                        hex_colors = cgc.color_hex_gradient(part,colors[0],colors[1], hex_rc_arr, 
                            hex_colors, center, n_layers,
                            sigma_color=sigma_color*sigmafactor, end_weight=0.01, period=None, mode=mode,
                            start_n=start_n, end_n=end_n, input_boundary=True )
                    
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
OUTPUT_FILE   = os.path.join(OUTPUT_FOLDER, 'TokyoGhoul_scene.'+DOC)

plt.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches='tight')
print('saved')