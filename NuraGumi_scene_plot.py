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
import SOLN_HYDROGEN as SOLN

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
sigma_color = 0.05

background_hex_colors = hex_colors.copy()

def build_grids(n, half_width = None):
    a0v = SOLN.const.a0.to_value(SOLN.len_UNIT)
    if half_width == None:
        half_width = 1.3 * n ** 2 * a0v
    x = np.linspace(-half_width, half_width, 200) * SOLN.len_UNIT
    y = 0.0 * SOLN.len_UNIT
    z = np.linspace(-half_width, half_width, 200) * SOLN.len_UNIT
    r = np.linspace(1e-4, 3.0 * half_width, 2000) * SOLN.len_UNIT

    X_grid, Z_grid  = np.meshgrid(x.to_value(SOLN.len_UNIT), z.to_value(SOLN.len_UNIT), indexing='ij')
    Y_grid = np.full_like(X_grid, y.to_value(SOLN.len_UNIT))
    rr = np.sqrt(X_grid ** 2 + Y_grid ** 2 + Z_grid ** 2)
    th = np.arctan2(np.hypot(X_grid, Y_grid), Z_grid)
    ph = np.arctan2(Y_grid, X_grid)
    return x, z, r, X_grid, Z_grid, rr, th, ph


#----------soln------------------------------------------

def draw_soln_functions(STATE, version, other_info = None ):
    PIVOT_loc = other_info
    (n, l, m) = STATE
    x, z, r, X_grid, Z_grid, rr, th, ph = build_grids(n)
    sol = SOLN.Hydrogen(n=n, l=l, m=m, r=r, x=x, z=z)
    pdf_rthetaphi = sol.probability_density(rr * SOLN.len_UNIT, th, ph)
    
    X_flat, Y_flat = X_grid.ravel(), Z_grid.ravel()
    if version == 'zoomin':
        DOMAIN_W_SCALE = 1.6
        DOMAIN_H_SCALE = 1
    elif version == 'zoomout':
        DOMAIN_W_SCALE = 0.7
        DOMAIN_H_SCALE = 0.8
    grid_hex_rc = cg.fn2grid(X_flat, Y_flat,
                             DOMAIN_W_SCALE=DOMAIN_W_SCALE, DOMAIN_H_SCALE=DOMAIN_H_SCALE,
                             PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                             PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                             detail_info=detail_info, square=False, return_DOMAIN = False
                                    )
    return grid_hex_rc, pdf_rthetaphi.ravel() 
        
def draw_bkgd(hex_rc_arr,STATE, version, add_color, add_sigma_color):
    
    PIVOT_loc = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2,
              (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2)
    
    add_hex_colors = cgc.select_normal_color([True] * len(hex_rc_arr), add_color, 
                                                                       np.ones(3)*add_sigma_color) 
    

    STATE_grid, STATE_values = draw_soln_functions(STATE, version, other_info = PIVOT_loc )
    STATE_alpha = np.ones(len(hex_rc_arr))
    
    hex_positions, avg_val = cg.average_to_hex(STATE_grid, hex_rc_arr, STATE_values)
    

    baseline = 1.0 - (avg_val - avg_val.min()) / (avg_val.max() - avg_val.min())   # 0 where pdf is largest, 1 where smallest
    
    noise_amplitude = 0.05   # tune this — how far alpha wanders from baseline each call
    jitter = noise_amplitude * (rng.random(avg_val.shape) - 0.5)
    
    alpha_value =  np.clip(baseline + jitter, 0.0, 1.0)
    STATE_alpha[hex_positions] =np.clip(baseline + jitter, 0.0, 1.0)
    
    #current_alpha_col = STATE_alpha[:, None]
    #current_hex_colors= (current_alpha_col * add_hex_colors
    #                                  ) + ((1 - current_alpha_col) * bkgd_hex_colors )
    
    
    return STATE_alpha[:, None], add_hex_colors

max_right = 0
def draw_char(center_row, center_col, hex_rc_arr, version):
    if 'yamabuki flower' in version:
        size = 5
        flower_center = cg.hex_neighbours_n(center_row, center_col, n=2)
        petals = cgd.draw_trapezoid(min(r for r,c in flower_center), 
                                    min(c for r,c in flower_center if r==min(r for r,c in flower_center)), 
                                    max(c for r,c in flower_center if r==min(r for r,c in flower_center)), 
                                    min(r for r,c in flower_center)-2, slope_left = '0.5', slope_right = '0.5', direction = 'rl'
               )[-2]+cgd.draw_trapezoid(center_row, 
                                    min(c for r,c in flower_center if r==center_row)-1, 
                                    min(c for r,c in flower_center if r==center_row), 
                                    center_row-1, slope_left = '0.5', slope_right = '0.5', direction = 'lr'
               )[-2]+cgd.draw_trapezoid(center_row, 
                                    max(c for r,c in flower_center if r==center_row), 
                                    max(c for r,c in flower_center if r==center_row)+1, 
                                    center_row-1, slope_left = '0.5', slope_right = '0.5', direction = 'lr'
               )[-2]+cgd.draw_trapezoid(max(r for r,c in flower_center), 
                                    min(c for r,c in flower_center if r==max(r for r,c in flower_center))-1, 
                                    min(c for r,c in flower_center if r==max(r for r,c in flower_center)), 
                                    max(r for r,c in flower_center)+2, slope_left = 'inf', slope_right = '0.5', direction = 'll',
                                    bend_left = 'right', bend_right = 'left'
               )[-2]+cgd.draw_trapezoid(max(r for r,c in flower_center), 
                                    max(c for r,c in flower_center if r==max(r for r,c in flower_center)), 
                                    max(c for r,c in flower_center if r==max(r for r,c in flower_center))+1, 
                                    max(r for r,c in flower_center)+2, slope_left = '0.5', slope_right = 'inf', direction = 'rr',
                                    bend_left = 'right', bend_right = 'left'
               )[-2]
        
        
        flower = list(set(flower_center+petals))
        if 'flip' in version:
            flower = cg.flip_wrtrow(center_row, flower)
        keys = ["flower",  ]
    
        colors = [ [cgc.hex_to_rgb("##ffa100"),cgc.hex_to_rgb("##ede578"),[(center_row, center_col), 7,0,7, 'hex', 'False']]]
    if 'fox top' in version:
    
        grid_length = 1
        head_Full, face_center_line, eyebrow_center_loc, eye_line_loc, nose_start_loc, nose_end_loc, mouth_loc, bottom_lip_loc, jaw_end_loc, face_circle, jaw_circle, nose_length = cgf.draw_face_lines(center_row, center_col, grid_length,'short',  '+')
        
        eyeline = cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1],  eye_line_loc[0]-grid_length-grid_length-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1], eye_line_loc[0]+grid_length+grid_length+grid_length,
                                             left_down=False, right_down=True, left_up=False, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1]+1,  eye_line_loc[0]-grid_length-grid_length-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1]-1, eye_line_loc[0]+grid_length+grid_length+grid_length,
                                             left_down=False, right_down=True, left_up=False, right_up= False
                      )
        eye_shadow = [(R,C) for R,C in head_Full if 
                                 any(r==R for r,c in eyeline) and C >= max(c for r,c in eyeline if r==R)]
        nose = [(r,c) for r,c in face_center_line if r>=nose_start_loc[0] and r<=nose_end_loc[0]]
        
        hair = list(set([(r,c) for r,c in head_Full if r== min(rr for rr,cc in head_Full) or r== min(rr for rr,cc in head_Full)+1 
               ]+[(R,C) for R,C in [pt  for pt in head_Full if pt[0]<= eyebrow_center_loc[0]] if 
                                 any(r==R for r,c in face_center_line) and
                  (C == max(c for r,c in head_Full if r==R) or C == max(c for r,c in head_Full if r==R)-1)
                 ]+[pt for pt in cg.hex_neighbours_n(eyebrow_center_loc[0], eyebrow_center_loc[1], n=grid_length*5) 
                   if pt not in head_Full]))
        
        
        hair_locs = sorted(list(set([(r,c) for r,c in head_Full if r== min(rr for rr,cc in head_Full) 
                           ]+[(R,C) for R,C in [pt  for pt in head_Full if pt[0]<= eyebrow_center_loc[0]] if 
                                 any(r==R for r,c in face_center_line) and C == max(c for r,c in head_Full if r==R)])))[::2]
                                
        hair_tip_loc = (min(rr for rr,cc in head_Full), max(c for r,c in head_Full if r==min(rr for rr,cc in head_Full)))
        
        for hair_loc in hair_locs:
            if hair_loc in cg.hex_neighbours_n(hair_tip_loc[0], hair_tip_loc[1], n=grid_length) :
                height = nose_length+grid_length+grid_length
            elif hair_loc in cg.hex_neighbours_n(hair_tip_loc[0], hair_tip_loc[1], n=grid_length+grid_length) :
                height = nose_length+grid_length
            else:
                height = nose_length
            hair += cgd.draw_slope_0p5_diagonal(hair_loc[0], hair_loc[1], hair_loc[0]+height,
                                                                left_down=True, right_down=False, left_up=False, right_up=True
                             )
        hair = list(set(hair))
        mouth = cgd.draw_slope_0p5_diagonal(bottom_lip_loc[0], bottom_lip_loc[1], bottom_lip_loc[0]-grid_length,
                                                 left_down=False, right_down=False, left_up=True, right_up= False
                        )+cgd.horizontal_lines([(bottom_lip_loc[0], (bottom_lip_loc[1], bottom_lip_loc[1]+grid_length))])
        
        neck = cg.hex_neighbours_n(jaw_end_loc[0], jaw_end_loc[1], n=grid_length)
        
        chest_center_loc = (jaw_end_loc[0]+nose_length, min(c for r,c in face_center_line if r==jaw_end_loc[0]+nose_length))
        
        chest = [ pt for pt in cg.hex_neighbours_n(chest_center_loc[0], chest_center_loc[1], 
                                                   n=nose_length+nose_length+grid_length+grid_length) if pt in 
                 cg.hex_neighbours_n(jaw_end_loc[0], jaw_end_loc[1], n=nose_length+nose_length+grid_length+grid_length)]
        
        left_hand_loc = (chest_center_loc[0], min(c for r,c in chest if r== chest_center_loc[0])+1)
        right_hand_loc = ( max(r for r,c in chest), max(c for r,c in chest if r== max(r for r,c in chest)))
        
        left_hand =cgd.verticle_line(left_hand_loc[0], left_hand_loc[1], left_hand_loc[0]+1, bend = 'right')
                   
       
        hands = left_hand
        sk_center_loc = (chest_center_loc[0]-grid_length-grid_length, 
                         min(c for r,c in face_center_line if r==chest_center_loc[0]-grid_length-grid_length))
        sk = cg.hex_neighbours_n(sk_center_loc[0], sk_center_loc[1], n=nose_length+nose_length+nose_length) 
        sk_shadow = [pt for pt in 
                     cgd.draw_divide(sk_center_loc[0], sk_center_loc[1],sk, n_divide=18, start = 0, input_minmax_row  = None
                    )[0]+cgd.draw_divide(sk_center_loc[0], sk_center_loc[1],sk, n_divide=18, start = 10, input_minmax_row  = None
                    )[0] if pt in sk]
        
        scarf_loc = (max(r for r,c in neck)+2, min(c for r,c in face_center_line if r==max(r for r,c in neck)+2))
        
        cut_line = cgd.draw_slope_1p5_diagonal(jaw_end_loc[0], jaw_end_loc[1],  jaw_end_loc[0]-grid_length-grid_length-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(jaw_end_loc[0], jaw_end_loc[1], jaw_end_loc[0]+grid_length+grid_length+grid_length,
                                             left_down=False, right_down=True, left_up=False, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(jaw_end_loc[0], jaw_end_loc[1]+1,  jaw_end_loc[0]-grid_length-grid_length-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(jaw_end_loc[0], jaw_end_loc[1]-1, jaw_end_loc[0]+grid_length+grid_length+grid_length,
                                             left_down=False, right_down=True, left_up=False, right_up= False
                      )
        scarf_raw =cg.hex_neighbours_n(jaw_end_loc[0], jaw_end_loc[1], n=nose_length, keep_origin =False , return_frontier=True)[-1]
        
        scarf =  [(R,C) for R,C in scarf_raw if 
                                 any(r==R for r,c in cut_line) and C <=min(c for r,c in cut_line if r==R)
                 ]+cgd.draw_slope_0p5_diagonal(scarf_loc[0], scarf_loc[1],  scarf_loc[0]+grid_length+grid_length,
                                                   left_down=True, right_down=False, left_up=False, right_up= False
                 )+cgd.draw_slope_1p5_diagonal(scarf_loc[0], scarf_loc[1],  scarf_loc[0]+grid_length,
                                                   left_down=True, right_down=False, left_up=False, right_up= False
                 )+cgd.verticle_line(scarf_loc[0], scarf_loc[1], scarf_loc[0]+grid_length+grid_length, bend = 'left')
        
        button= [scarf_loc]
        if 'fliprow' in version:
            sk = cg.flip_wrtrow(center_row, sk)
            sk_shadow = cg.flip_wrtrow(center_row, sk_shadow)
            chest = cg.flip_wrtrow(center_row, chest)
            hands = cg.flip_wrtrow(center_row, hands)
            scarf = cg.flip_wrtrow(center_row, scarf)
            button = cg.flip_wrtrow(center_row, button)
            neck = cg.flip_wrtrow(center_row, neck)
            head_Full = cg.flip_wrtrow(center_row, head_Full)
            eye_shadow = cg.flip_wrtrow(center_row, eye_shadow)
            hair = cg.flip_wrtrow(center_row, hair)
            mouth = cg.flip_wrtrow(center_row, mouth)
        keys = ["sk", "sk_shadow",
                 "chest", "hands", "scarf", "button",  "neck", "head_Full", "eye_shadow",  "hair" , "mouth", # "face_center_line", 
               ]

        colors = [[[0,0,0], 'sigmafactor=2.'],[[0.2,0.2,0.2], 'sigmafactor=2.'],
                  
                  [[0,0,0]],[cgc.hex_to_rgb("#ffeec9")],[[1,1,1]],[[0,0,0]],[cgc.hex_to_rgb("#d8ccb0")], [cgc.hex_to_rgb("#ffeec9")],[cgc.hex_to_rgb("#bfb49d")],[[0,0,0]],[[0,0,0]],[[1,0,0]],
                  
                 ]

    if 'fox side sailor' in version:
        head_raw, raw_body, line_dict, head_dict, neck, torso_dict, upperlimb_joint_dict, botlimb_joint_dict, thigh_dict, calf_dict, feet_dict, upperarm_dict, forearm_dict, hand_dict, plot_temp = cgf.draw_human_body(center_row, center_col, version="7")
        n_head =3
        ln = SimpleNamespace(**line_dict)
        head = cg.hex_neighbours_n(center_row,center_col, n=2, keep_origin = True) 
        hair_part1 = [(r,c) for r,c in head_raw if r < center_row]
        hair_part2 = cgd.draw_slope_0p5_diagonal(max(r for r,c in hair_part1),
                                   min(c for r,c in hair_part1 if r==max(r for r,c in hair_part1)), 
                                   max(r for r,c in hair_part1)+1, left_down=False, right_down=True, left_up=False, right_up=False
                   )+cgd.draw_slope_0p5_diagonal(max(r for r,c in hair_part1),
                                   max(c for r,c in hair_part1 if r==max(r for r,c in hair_part1)), 
                                   max(r for r,c in hair_part1)+1, left_down=True, right_down=False, left_up=False, right_up=False
                   )

        hair =hair_part1+hair_part2
        hair_back = cgd.draw_trapezoid(max(r for r,c in hair_part1), 
                                       min(c for r,c in hair_part1 if r==max(r for r,c in hair_part1)), 
                                       max(c for r,c in hair_part1 if r==max(r for r,c in hair_part1)), ln.shoulder_joint_r, 
                                       slope_left = 'inf', slope_right = 'inf', direction = 'lr',
                  bend_left = 'left', bend_right = 'right')[-2]
        
        face = [pt for pt in head if pt not in hair]+[pt for pt in neck if pt[0]==max(r for r,c in head)+1]
        eye_shadow = [pt for pt in face if pt[0]==center_row]
        neck +=cg.hex_neighbours_n(max(r for r,c in neck),center_col, n=1) 
        scarf_part1 = cgd.draw_slope_0p5_diagonal(ln.breastbone_end_r-1,center_col-1, ln.breastbone_end_r-2, 
                                            left_down=False, right_down=False, left_up=True, right_up=False
                   )+cgd.draw_slope_0p5_diagonal(ln.breastbone_end_r-1, center_col+1, ln.breastbone_end_r-2, 
                                            left_down=False, right_down=False, left_up=False, right_up=True
                   )+cgd.draw_slope_0p5_diagonal_shift(ln.breastbone_end_r+1,center_col, ln.bellybutton_r,  3, shift_amount=-1,
                                            left_down=True, right_down=False, left_up=False, right_up=False
                   )+cgd.draw_slope_0p5_diagonal(ln.breastbone_end_r+1, center_col, ln.breastbone_end_r+3, 
                                            left_down=False, right_down=True, left_up=False, right_up=False
                   )+cgd.verticle_line(ln.breastbone_end_r+1, center_col, ln.bellybutton_r+1, bend = 'left'
                   )+cgd.verticle_line(ln.breastbone_end_r+1, center_col, ln.bellybutton_r+1, bend = 'right'
                   )
        scarf_part2 = cgd.draw_slope_0p5_diagonal(min(r for r,c in scarf_part1),
                                  min(c for r,c in scarf_part1 if r==min(r for r,c in scarf_part1))-1,min(r for r,c in scarf_part1)-1, 
                                  left_down=False, right_down=False, left_up=True, right_up=False
                   )+cgd.draw_slope_0p5_diagonal(min(r for r,c in scarf_part1),
                                  max(c for r,c in scarf_part1 if r==min(r for r,c in scarf_part1))+1,min(r for r,c in scarf_part1)-1, 
                                  left_down=False, right_down=False, left_up=False, right_up=True
                   )
        scarf = scarf_part1+scarf_part2
        sailor = cgd.draw_block((ln.shoulder_joint_r,
                                 (min(c for r,c in raw_body if r==ln.shoulder_joint_r), 
                                  max(c for r,c in raw_body if r==ln.shoulder_joint_r))), ln.femoral_head_r)
        sk = cgd.draw_trapezoid(ln.femoral_head_r, 
                                min(c for r,c in thigh_dict['thigh'] if r==ln.femoral_head_r), 
                                max(c for r,c in thigh_dict['thigh'] if r==ln.femoral_head_r), ln.knee_r+2,
                                slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'lr',
                  bend_left = 'left', bend_right = 'right', 
                   shift_gap_left = 3, shift_amount_left = -1, 
                  shift_gap_right = 3, shift_amount_right = -1, 
                  )[-2]
        left_removed_arm = [pt for pt in forearm_dict['left_forearm'] if pt not in upperlimb_joint_dict['left_elbow_joint']]
        left_modified_arm = cgd.verticle_line(min(r for r,c in left_removed_arm), 
                                              max(c for r,c in left_removed_arm if r==min(r for r,c in left_removed_arm)), 
                                              max(c for r,c in left_removed_arm), bend = 'right'
                   )
        
        left_removed_hand = hand_dict['left_hand']
        
        raw_body = [pt for pt in raw_body if pt not in left_removed_arm+left_removed_hand]+left_modified_arm
        
        left_modified_hand =cgd.draw_slope_0p5_diagonal_shift(min(r for r,c in left_removed_hand), 
                                                        min(c for r,c in raw_body+sk if r==min(r for r,c in left_removed_hand))-1, 
                          min(r for r,c in left_removed_hand)+4, 3, shift_amount=-1, 
                                                              left_down=True, right_down=False, left_up=False, right_up=False
                )
        hands = hand_dict['right_hand']
        global max_right
        max_right = max(c for r,c in hands)-1
        
        fan_center_loc = (max(r for r,c in hands)-2, max(c for r,c in hands if r==max(r for r,c in hands)-2)-1)
        fan = [pt for pt in cgd.draw_triangle(fan_center_loc[0], fan_center_loc[1], ln.knee_r+2,
                                       slope_left = '1.5', slope_right = '8/3', direction = 'lr',
                  bend_left = 'left', bend_right = 'right')[-2] if pt in cg.hex_neighbours_n(fan_center_loc[0], fan_center_loc[1], n=24)]
        fan_skeleton = list(set([pt for pt in cgd.draw_divide(fan_center_loc[0], fan_center_loc[1],fan, n_divide=18, start = 0
                                 )[0]+cgd.draw_divide(fan_center_loc[0], fan_center_loc[1],fan, n_divide=18, start = 10)[0]
                        if pt in fan]))
        fan_fabric = [pt for pt in fan if pt not in cg.hex_neighbours_n(fan_center_loc[0], fan_center_loc[1], n=7, keep_origin = True) ]
        
        hands+=left_modified_hand
        keys = ["raw_body", "hands", "sailor", "sk", "hair_back", 
                'neck', 'face', "eye_shadow",    'hair', "scarf", "fan_fabric", "fan_skeleton", ]
        colors = [[[0,0,0]],[cgc.hex_to_rgb("#faeed4")],[[0,0,0]],[[0,0,0]],  [[0,0,0]],  
                  
                  [cgc.hex_to_rgb("##dfd5be")],[cgc.hex_to_rgb("#faeed4")],[cgc.hex_to_rgb("#b6ab92")],  [[0,0,0]], [[1,1,1]],  [[0.5,0.5,0.5]],[[0.3,0.3,0.3]], ]
        
    if 'fox side kimono' in version:
        head_raw, raw_body, line_dict, head_dict, neck, torso_dict, upperlimb_joint_dict, botlimb_joint_dict, thigh_dict, calf_dict, feet_dict, upperarm_dict, forearm_dict, hand_dict, plot_temp = cgf.draw_human_body(center_row, center_col, version="7")
        n_head =3
        ln = SimpleNamespace(**line_dict)
        head = cg.hex_neighbours_n(center_row,center_col, n=2, keep_origin = True) 
        hair_part1 = [(r,c) for r,c in head_raw if r ==min(rr for rr,cc in head_raw)]
        hair_part2 = cgd.verticle_line(max(r for r,c in hair_part1), min(c for r,c in hair_part1 if r==max(r for r,c in hair_part1)), 
                                           max(r for r,c in hair_part1)+2, bend = 'right'
                   )+cgd.verticle_line(max(r for r,c in hair_part1), max(c for r,c in hair_part1 if r==max(r for r,c in hair_part1)), 
                                           max(r for r,c in hair_part1)+2, bend = 'left'
                   )
        

        hair =hair_part1+hair_part2
        
        hair_back_part1 = [(r,c) for r,c in head_raw if r < center_row]
        hair_back_part2 = cgd.draw_trapezoid(max(r for r,c in hair_back_part1), 
                                       min(c for r,c in hair_back_part1 if r==max(r for r,c in hair_back_part1)), 
                                       max(c for r,c in hair_back_part1 if r==max(r for r,c in hair_back_part1)), ln.shoulder_joint_r, 
                                       slope_left = 'inf', slope_right = 'inf', direction = 'lr',
                  bend_left = 'left', bend_right = 'right')[-2]
        hair_back = hair_back_part1+hair_back_part2
        face = [pt for pt in head if pt not in hair]+[pt for pt in neck if pt[0]==max(r for r,c in head)+1]
        
        white_collar =cgd.draw_slope_0p5_diagonal(max(r for r,c in neck), 
                                                  min(c for r,c in neck if r==max(r for r,c in neck)), max(r for r,c in neck)+2,
                                                  left_down=False, right_down=True, left_up=False, right_up=False
                      )+cgd.draw_slope_0p5_diagonal(max(r for r,c in neck), 
                                                  max(c for r,c in neck if r==max(r for r,c in neck)), max(r for r,c in neck)+2,
                                                  left_down=True, right_down=False, left_up=False, right_up=False
                      )
        left_removed_arm = [pt for pt in forearm_dict['left_forearm']+hand_dict['left_hand']
                            if pt not in upperlimb_joint_dict['left_elbow_joint']]
        left_modified_arm = cg.flip_wrtrow(min(r for r,c in left_removed_arm), left_removed_arm)
            
        raw_body = [pt for pt in raw_body if pt not in left_removed_arm]+left_modified_arm
        top = cgd.draw_block((ln.shoulder_joint_r,
                                 (min(c for r,c in raw_body if r==ln.shoulder_joint_r), 
                                  max(c for r,c in raw_body if r==ln.shoulder_joint_r))), ln.breastbone_end_r+2
                            )+[(min(r for r,c in white_collar), 
                                 min(c for r,c in white_collar if r==min(r for r,c in white_collar))-1), 
                               (min(r for r,c in white_collar), 
                                 max(c for r,c in white_collar if r==min(r for r,c in white_collar))+1),
                            ]+upperarm_dict['upperarm']+upperlimb_joint_dict['left_shoulder_joint'
                                                                            ]+upperlimb_joint_dict['right_shoulder_joint']
        top_left_boudary = cgd.draw_slope_0p5_diagonal(min(r for r,c in top), min(c for r,c in top if r==min(r for r,c in top)), 
                                 max(r for r,c in top), left_down=False, right_down=True, left_up=True, right_up=True)
        top_right_boudary = cgd.draw_slope_0p5_diagonal(min(r for r,c in top), max(c for r,c in top if r==min(r for r,c in top)), 
                                 max(r for r,c in top), left_down=True, right_down=False, left_up=True, right_up=True)
        
        top_left = [(R,C) for R,C in top if 
                                 any(r==R for r,c in top_left_boudary) and C <= min(c for r,c in top_left_boudary if r==R)]
        top_right = [pt for pt in top if pt not in top_left]
        
        top_left_stripe_locs = sorted(top_left_boudary)[::2] 
        top_right_stripe_locs = sorted(top_right_boudary)[1::2] 
        
        
        
        top_stripes = []
        for loc in top_left_stripe_locs:
            top_stripes+=cgd.draw_slope_1p5_diagonal(loc[0], loc[1], max(r for r,c in top_left), 
                                                          left_down=True, right_down=False, left_up=False, right_up=False
                             )+cgd.draw_slope_1p5_diagonal(loc[0], loc[1]+1, max(r for r,c in top_left), 
                                                          left_down=True, right_down=False, left_up=False, right_up=False
                             )
        for loc in top_right_stripe_locs:
            top_stripes+=cgd.draw_slope_1p5_diagonal(loc[0], loc[1], max(r for r,c in top_right), 
                                                          left_down=False, right_down=True, left_up=False, right_up=False
                             )+cgd.draw_slope_1p5_diagonal(loc[0], loc[1]-1, max(r for r,c in top_right), 
                                                          left_down=False, right_down=True, left_up=False, right_up=False
                             )
        top_stripes = [pt for pt in list(set(top_stripes)) if pt in top]
        hakama = cgd.draw_trapezoid(max(r for r,c in top), 
                                min(c for r,c in torso_dict['torso'] if r==max(r for r,c in top))-1, 
                                max(c for r,c in torso_dict['torso'] if r==max(r for r,c in top))+1, ln.knee_r+2,
                                slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'lr',
                  bend_left = 'left', bend_right = 'right', 
                   shift_gap_left = 3, shift_amount_left = -1, 
                  shift_gap_right = 3, shift_amount_right = -1, 
                  )[-2]
        hakama_belt = [(r,c) for r,c in hakama if r<=min(r for r,c in hakama)+2]
        haori =  cgd.draw_trapezoid(ln.deltoid_end_r, 
                                min(c for r,c in upperarm_dict['left_upperarm'] if r==ln.deltoid_end_r)-1, 
                                max(c for r,c in upperarm_dict['left_upperarm'] if r==ln.deltoid_end_r), ln.knee_r+2,
                                slope_left = '0.5 shift', slope_right = 'inf', direction = 'lr',
                  bend_left = 'left', bend_right = 'right', 
                   shift_gap_left = 4, shift_amount_left = -1, 
                  )[-2]+cgd.draw_trapezoid(ln.deltoid_end_r, 
                                max(c for r,c in upperarm_dict['right_upperarm'] if r==ln.deltoid_end_r), 
                                max(c for r,c in upperarm_dict['right_upperarm'] if r==ln.deltoid_end_r)+1, ln.knee_r+2,
                                slope_left = 'inf',slope_right = '0.5 shift',  direction = 'lr',
                  bend_left = 'left', bend_right = 'right', 
                   shift_gap_right = 3, shift_amount_right = -1, 
                  )[-2]
        
        
        sleeves = cgd.draw_trapezoid(min(r for r,c in left_modified_arm)+5, 
                                min(c for r,c in left_modified_arm if r==min(r for r,c in left_modified_arm)+5)-1, 
                                max(c for r,c in left_modified_arm if r==min(r for r,c in left_modified_arm)+5)+1, ln.femoral_head_r,
                                slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'rl',
                  bend_left = 'left', bend_right = 'right', 
                   shift_gap_left = 3, shift_amount_left = -1, shift_gap_right = 3, shift_amount_right = -1, 
                  )[-2]+cgd.draw_trapezoid(min(r for r,c in forearm_dict['right_forearm']), 
                       max(c for r,c in forearm_dict['right_forearm'] if r==min(r for r,c in forearm_dict['right_forearm'])), 
                       max(c for r,c in forearm_dict['right_forearm'] if r==min(r for r,c in forearm_dict['right_forearm']))+1, 
                                           ln.knee_r,
                                slope_left = '0.5 shift',slope_right = 'inf',  direction = 'rr',
                  bend_left = 'left', bend_right = 'right', 
                   
                   shift_gap_left = 3, shift_amount_left = -1, 
                  
                  )[-2]
        hands = hand_dict['right_hand']+[(r,c) for r,c in left_modified_arm if r<=min(r for r,c in left_modified_arm)+5 ]
        
        pipe = cgd.draw_slope_1p5_diagonal(min(r for r,c in left_modified_arm)+1, 
                                           max(c for r,c in left_modified_arm if r==min(r for r,c in left_modified_arm)+1), 
                                           min(r for r,c in left_modified_arm)+4, 
                                           left_down=True, right_down=False, left_up=False, right_up=False
               )+cgd.draw_slope_1p5_diagonal(min(r for r,c in left_modified_arm)+1, 
                                           max(c for r,c in left_modified_arm if r==min(r for r,c in left_modified_arm)+1)+1, 
                                           min(r for r,c in left_modified_arm)+4, 
                                           left_down=True, right_down=False, left_up=False, right_up=False
               )+cgd.draw_slope_1p5_diagonal(min(r for r,c in left_modified_arm)+1, 
                                           max(c for r,c in left_modified_arm if r==min(r for r,c in left_modified_arm)+1), 
                                           min(r for r,c in left_modified_arm), 
                                           left_down=False, right_down=False, left_up=False, right_up=True
               )+cgd.draw_slope_1p5_diagonal(min(r for r,c in left_modified_arm)+1, 
                                           max(c for r,c in left_modified_arm if r==min(r for r,c in left_modified_arm)+1)+1, 
                                           min(r for r,c in left_modified_arm), 
                                           left_down=False, right_down=False, left_up=False, right_up=True
               )
        pipe_top = cgd.verticle_line(max(r for r,c in pipe), 
                                     min(c for r,c in pipe if r==max(r for r,c in pipe))-1, max(r for r,c in pipe)-1, bend = 'left'
                   )+cgd.verticle_line(max(r for r,c in pipe), 
                                     min(c for r,c in pipe if r==max(r for r,c in pipe))-1, max(r for r,c in pipe)-1, bend = 'right'
                   )
        finger=[(min(r for r,c in left_modified_arm)+1, max(c for r,c in pipe if r==min(r for r,c in left_modified_arm)+1))]
        keys = ["raw_body", "hair_back", 
                
                "top", "top_stripes", 
                
                "hakama", "hakama_belt",  
                
                "haori", "sleeves", 
                'neck', 'face',   'hair', "white_collar", 
                
                "hands",  "pipe", "pipe_top", "finger",  ]
        colors = [[[0,0,0]],[[0,0,0]],
                  [cgc.hex_to_rgb("#ab6390")],[cgc.hex_to_rgb("##725366")],
                  
                  [cgc.hex_to_rgb("#bb1944"),cgc.hex_to_rgb("#70172e"), 'stripe2'],[cgc.hex_to_rgb("#bb1944")], 
                  
                  [cgc.hex_to_rgb("#dde1ef"), cgc.hex_to_rgb("#182144"), 'striperow5', ],
                  [ cgc.hex_to_rgb("#182144"),cgc.hex_to_rgb("#dde1ef"), 'striperow5', ],
                  [cgc.hex_to_rgb("##dfd5be")],[cgc.hex_to_rgb("#faeed4")], [[0,0,0]], [[1,1,1]],
                  
                  [cgc.hex_to_rgb("#faeed4")], [cgc.hex_to_rgb("#b29326")], [cgc.hex_to_rgb("#ffe70a")], [cgc.hex_to_rgb("#faeed4")], 
                  [[0.3,0.3,0.3]], [[0.9,0.9,0.9]],]
    local_vars = locals()
    return cgc.keep_top_color({k: [local_vars[k], c] for k, c in zip(keys, colors)})


pivot = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2,
              (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2)

head_center_row =  (max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2+10
head_center_col =  (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2

char_dict_ = {

#    'yamabuki flower': draw_char(5, head_center_col, hex_rc_arr, 'yamabuki flower'),
#      'yamabuki flower flip': draw_char(head_center_row+3, head_center_col+8, hex_rc_arr, 'yamabuki flower flip'),
 #    'fox top': draw_char(head_center_row, head_center_col, hex_rc_arr, 'fox top'),
#     'fox top flip': draw_char(head_center_row-20, head_center_col, hex_rc_arr, 'fox top fliprow'),

     'fox side sailor': draw_char(13, head_center_col, hex_rc_arr, 'fox side sailor'),
#    'fox side kimono': draw_char(13, head_center_col, hex_rc_arr, 'fox side kimono'),
  
}
alpha, add_hex_colors = draw_bkgd(hex_rc_arr,(6, 5, 1), 'zoomin', cgc.hex_to_rgb("#0f2b62"), 0.05 )# (4, 3,1)(5, 4, 1)
hex_colors = (alpha * add_hex_colors ) + ((1 - alpha) * hex_colors) 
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
            print('is_striped')
            stripe_sort = 'row' if 'row' in colors[-1] else 'col'
            STRIPE_WIDTH = int(''.join(filter(str.isdigit, colors[-1])) or 1)
            stripe_target_colors = cgc.color_stripe(hex_rc_arr, STRIPE_WIDTH=STRIPE_WIDTH,
                                                    STRIPE_PALETTE=[colors[0], colors[1]], sort=stripe_sort)
            hex_colors[select_part] = np.array([cgc.select_normal_color([True], c, np.ones(3)*sigma_color*sigmafactor)[0]
                                                  for c in stripe_target_colors[select_part]
                                                 ])

            continue
   
        elif len(colors) == 1 or is_single_with_modifier:
            hex_colors[select_part] = cgc.select_normal_color(select_part, colors[0], np.ones(3)*sigma_color*sigmafactor) 

        else:
            if len(colors) == len(hex_rc_arr):
                #FULLY DEFINED COLORS
                for idx in np.where(select_part)[0]:
                    hex_colors[idx] = cgc.select_normal_color([True], colors[idx], np.ones(3) * sigma_color*sigmafactor)[0]
            else:
                sort_info = colors[-1]
                if 'hex' in str(sort_info):
                    print('sored by hex')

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
            
#alpha, add_hex_colors = draw_bkgd(hex_rc_arr, (3, 2, 0))
#hex_colors = (alpha * add_hex_colors ) + ((1 - alpha) * hex_colors)
pc.set_facecolor(hex_colors)
pc = PatchCollection(patches, facecolor=hex_colors,
                        edgecolor='#bbba90', linewidth=0.4, zorder=z_order_max-1)
ax.add_collection(pc)
pc.set_facecolor(hex_colors)
OUTPUT_FOLDER = 'RESULT'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_FILE   = os.path.join(OUTPUT_FOLDER, 'NuraGumi_scene.'+DOC)

plt.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches='tight')
print('saved')