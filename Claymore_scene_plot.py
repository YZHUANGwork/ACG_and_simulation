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
    IMG_W=1280, IMG_H=720, HEX_R=8, DPI=DPI, hex_index = HEX_INDEX, z_order_max = z_order_max)
IMG_W_SCENE, IMG_H_SCENE, HEX_R, dx_hex_center, dy_hex_center = detail_info
sigma_color = 0.05

background_hex_colors = hex_colors.copy()


def draw_char(pivot_row, pivot_col, hex_rc_arr, version, other_info = None):

    if 'Riful' in version:
        
        grid_length = 2
        nose_length = grid_length*3
        eyebrow_center_loc = (pivot_row, pivot_col)
        face_center_line = cgd.draw_block((pivot_row, (pivot_col,pivot_col)), pivot_row-nose_length-nose_length-nose_length-nose_length
                          )+cgd.draw_block((pivot_row, (pivot_col,pivot_col)), pivot_row+nose_length+nose_length+nose_length+nose_length
                          )
        nose_start_loc = (pivot_row+grid_length, min(c for r,c in face_center_line if r==pivot_row+grid_length))
        nose_end_loc = (pivot_row+nose_length, min(c for r,c in face_center_line if r==pivot_row+nose_length))
        
        eye_line_loc = (pivot_row+grid_length, min(c for r,c in face_center_line if r==pivot_row+grid_length))
        mouth_loc = (nose_end_loc[0]+grid_length, min(c for r,c in face_center_line if r==nose_end_loc[0]+grid_length))
        bottom_lip_loc = (mouth_loc[0]+grid_length, min(c for r,c in face_center_line if r==mouth_loc[0]+grid_length))
        face_circle =cg.hex_neighbours_n(pivot_row, pivot_col, n=grid_length*4)


        jaw_circle = cg.hex_neighbours_n(nose_end_loc[0], nose_end_loc[1], n=nose_length)
        jaw_end_loc = (max(r for r,c in jaw_circle), min(c for r,c in face_center_line if r==max(r for r,c in jaw_circle)))
        head_Full = face_circle+jaw_circle
        grid_width = (max(c for r,c in head_Full if r==pivot_row)- min(c for r,c in head_Full if r==pivot_row))/5
        print('grid_width', grid_width, int(grid_width))
        grid_width = int(grid_width)
        
        nose_width = cgd.horizontal_lines([(nose_end_loc[0], (nose_end_loc[1]-grid_width//2,nose_end_loc[1]+grid_width//2 )),])
        nose = cgd.verticle_line(nose_start_loc[0], nose_start_loc[1], nose_end_loc[0], bend = 'left'
                                )+cgd.verticle_line(nose_start_loc[0], nose_start_loc[1], nose_end_loc[0], bend = 'right'
                                )+nose_width
        eyes = cg.hex_neighbours_n(eye_line_loc[0], pivot_col-grid_width-grid_width//2, n=1
                )+cg.hex_neighbours_n(eye_line_loc[0], pivot_col+grid_width+grid_width//2, n=1
                )+ cgd.horizontal_lines([(eye_line_loc[0], (pivot_col-grid_width-grid_width//2-2,pivot_col-grid_width-grid_width//2+2)),
                                        (eye_line_loc[0], (pivot_col+grid_width+grid_width//2-2,pivot_col+grid_width+grid_width//2+2)),])
        eyebrows = cgd.horizontal_lines([(eyebrow_center_loc[0], 
                                          (pivot_col-grid_width-grid_width,pivot_col-grid_width+grid_width//2)),
                                        (eyebrow_center_loc[0], 
                                         (pivot_col+grid_width-grid_width//2, pivot_col+grid_width+grid_width)),]
                  )+cg.hex_neighbours_n(eyebrow_center_loc[0], eyebrow_center_loc[1], n=grid_width//2)
        
        mouth = cgd.horizontal_lines([(mouth_loc[0], (mouth_loc[1]-grid_width//2,mouth_loc[1]+grid_width//2 )),])
        remove = [(pivot_row, min(c for r,c in head_Full if r==pivot_row)), (pivot_row, max(c for r,c in head_Full if r==pivot_row))]
        head_Full = [pt for pt in head_Full if pt not in remove]
        
        face_light = cg.hex_neighbours_n(pivot_row, pivot_col, n=grid_length*3
                     )+cg.hex_neighbours_n(nose_end_loc[0], nose_end_loc[1], n=nose_length//2
                     )+cg.hex_neighbours_n(mouth_loc[0], mouth_loc[1], n=nose_length//2
                     )
        neck = [pt for pt in  cgd.draw_block((pivot_row, (pivot_col-grid_width-grid_width//2, pivot_col+grid_width+grid_width//2)), 
                              max(r for r,c in head_Full)+nose_length) if pt not in head_Full]
        neck_left = [pt for pt in neck if pt[1]<=pivot_col]
        neck_right = [pt for pt in neck if pt[1]>=pivot_col]
        
        head_size = (max(r for r,c in head_Full)-min(r for r,c in head_Full))
        skull_size = int(head_size*(2/3))
        print('head_size', head_size, 'skull_size', skull_size)
        skull_end_r = min(r for r,c in head_Full)+skull_size
        shoulder_joint_r = skull_end_r+skull_size
        print('head_size', head_size, 'skull_size', skull_size, 'shoulder_joint_r', shoulder_joint_r, )
        shoulder = cgd.draw_trapezoid(jaw_end_loc[0], 
                                      min(c for r,c in head_Full if r==jaw_end_loc[0]), 
                                      max(c for r,c in head_Full if r==jaw_end_loc[0]), shoulder_joint_r, 
                                      slope_left = '1.5', slope_right = '1.5', direction = 'lr',
                  bend_left = 'left', bend_right = 'right', 
                   shift_gap_left = None, shift_amount_left = None, 
                  shift_gap_right = None, shift_amount_right = None, 
                  )[-2]
        left_shoulder_joint = cg.hex_neighbours_n(shoulder_joint_r+grid_length, min(c for r,c in shoulder if r==shoulder_joint_r), 
                                             n=grid_length*2)
        right_shoulder_joint = cg.hex_neighbours_n(shoulder_joint_r+grid_length, max(c for r,c in shoulder if r==shoulder_joint_r), 
                                           n=grid_length*2)
        shoulder+=left_shoulder_joint+right_shoulder_joint
        
        chest = [pt for pt in cg.hex_neighbours_n(shoulder_joint_r, pivot_col,  n=head_size//2+grid_length ) if pt[0]>=shoulder_joint_r ]
        chest_light = [pt for pt in cgd.draw_trapezoid(shoulder_joint_r, 
                                      min(c for r,c in chest if r==shoulder_joint_r)+grid_length+grid_length, 
                                      max(c for r,c in chest if r==shoulder_joint_r)-grid_length-grid_length, max(r for r,c in chest), 
                                      slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'rl',
                  bend_left = 'left', bend_right = 'right', 
                   shift_gap_left = 5, shift_amount_left = -1, 
                  shift_gap_right = 5, shift_amount_right = -1, 
                  )[-2] if pt in chest]
        
        left_arm = cgd.draw_trapezoid(max(r for r,c in left_shoulder_joint), 
                                      min(c for r,c in left_shoulder_joint if r==max(r for r,c in left_shoulder_joint))+grid_length//2, 
                                      max(c for r,c in left_shoulder_joint if r==max(r for r,c in left_shoulder_joint))+grid_length, 
                                      max(r for r,c in chest), slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'll',
                                      shift_gap_left = 3, shift_amount_left = -1, shift_gap_right = 3, shift_amount_right = -1, 
                                     )[-2]
        right_arm = cgd.draw_trapezoid(max(r for r,c in right_shoulder_joint), 
                                      min(c for r,c in right_shoulder_joint if r==max(r for r,c in right_shoulder_joint))-grid_length, 
                                      max(c for r,c in right_shoulder_joint if r==max(r for r,c in right_shoulder_joint))-grid_length//2, 
                                      max(r for r,c in chest), slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'rr',
                                      shift_gap_left = 3, shift_amount_left = -1, shift_gap_right = 3, shift_amount_right = -1, 
                                     )[-2]
                        
        hair_side_locs = cgd.draw_block((min(r for r,c in head_Full)+grid_length, 
                               (min(c for r,c in head_Full if r==min(r for r,c in head_Full)+grid_length)-1, 
                               min(c for r,c in head_Full if r==min(r for r,c in head_Full)+grid_length)-1)), max(r for r,c in chest)
              )+cgd.draw_block((min(r for r,c in head_Full)+grid_length, 
                               (max(c for r,c in head_Full if r==min(r for r,c in head_Full)+grid_length)+1, 
                               max(c for r,c in head_Full if r==min(r for r,c in head_Full)+grid_length)+1)), max(r for r,c in chest)
              )
        hair_M_locs1 = cgd.draw_slope_0p5_diagonal_shift(min(r for r,c in head_Full), pivot_col-grid_length, jaw_end_loc[0], 
                                                       4, shift_amount=-1, left_down=False, right_down=True, left_up=False, right_up=False)
        

        hair_M_locs2 = cgd.draw_block((max(r for r,c in hair_M_locs1), 
                               (max(c for r,c in hair_M_locs1 if r==max(r for r,c in hair_M_locs1)), 
                               max(c for r,c in hair_M_locs1 if r==max(r for r,c in hair_M_locs1)))), max(r for r,c in chest)
              )
        hair_M_locs = hair_M_locs1+hair_M_locs2
        
        hair_forehead_locs = cgd.draw_slope_0p5_diagonal_shift(min(r for r,c in head_Full), pivot_col, pivot_row, 
                                      3, shift_amount=2, left_down=False, right_down=True, left_up=False, right_up=False
                             )+cgd.draw_slope_0p5_diagonal(min(r for r,c in head_Full), pivot_col-grid_length, pivot_row, 
                                                 left_down=True, right_down=False, left_up=False, right_up=False)
        
        hair_back_locs = cgd.draw_slope_0p5_diagonal_shift(pivot_row, pivot_col-grid_length-grid_length-grid_length//2, 
                              max(r for r,c in chest),4, shift_amount=-1, left_down=True, right_down=False, left_up=False, right_up=False
                   )+cgd.draw_slope_0p5_diagonal_shift(pivot_row, pivot_col+grid_length+grid_length+grid_length//2, 
                              max(r for r,c in chest), 4, shift_amount=-1, left_down=False, right_down=True, left_up=False, right_up=False
                   )
        forehead = [pt for pt in head_Full if pt[0] <=pivot_row]
        
        hair_stripes_back = []
        for hair_back_loc in hair_back_locs:
            hair_stripes_back+=cg.hex_neighbours_n(hair_back_loc[0], hair_back_loc[1],  n=1)
        hair_stripes_back = list(set(hair_stripes_back))    
            
        hair_stripes_forehead = []
        for hair_forehead_loc in hair_forehead_locs:
            hair_stripes_forehead+=cg.hex_neighbours_n(hair_forehead_loc[0], hair_forehead_loc[1],  n=1)
        hair_stripes_forehead = [pt for pt in list(set(hair_stripes_forehead))    if pt in forehead]
        
        hair_stripes_front = []
        for hair_M_loc in hair_M_locs:
            hair_stripes_front+=cg.hex_neighbours_n(hair_M_loc[0], hair_M_loc[1],  n=1)
        hair_stripes_front =  [(r, c) for r, c in list(set(hair_stripes_front))if (r > pivot_row) or ((r, c) in forehead)]
        
        
        hair_stripes_side = []
        for hair_side_loc in hair_side_locs:
            hair_stripes_side+=cg.hex_neighbours_n(hair_side_loc[0], hair_side_loc[1],  n=1)
        hair_stripes_side =  [(r, c) for r, c in list(set(hair_stripes_side))if (r > pivot_row) or ((r, c) in forehead)]
        
        
        keys = ["hair_stripes_back", 
                
                "chest", "chest_light",
                "left_arm", "right_arm", 
                
                "shoulder", 
                "neck_left", "neck_right", 
                
                "head_Full", "face_light",  
                "hair_stripes_forehead", 
                
                
                "eyes", "eyebrows", "nose",   "mouth", 
                
                "hair_stripes_front", "hair_stripes_side", ]

        colors = [[cgc.hex_to_rgb("#037c34") , [0,0,0], 'period=5'],
                  
                  [[0,0,0], 'sigmafactor=2'],[cgc.hex_to_rgb("#082f1b"), 'sigmafactor=2'],
                  [[0,0,0], 'sigmafactor=3'],[[0,0,0], 'sigmafactor=3'],
                  
                  [[0,0,0], 'sigmafactor=2'],
                  [cgc.hex_to_rgb("#0b3821"), [0,0,0], 'col max'],[cgc.hex_to_rgb("#0b3821"), [0,0,0], 'col min'],
                  
                  [[0,0,0], 'sigmafactor=2'],[cgc.hex_to_rgb("#0b3821"), 'sigmafactor=2'],
                  
                  [[0,1,0], 'sigmafactor=2'],
                  
                  [[1,0,0]],[cgc.hex_to_rgb("#4d6358"), 'sigmafactor=2'],[cgc.hex_to_rgb("#0c6638"),'sigmafactor=2'],[[0.9,0.9,0.9]],
                  
                  [[0,1,0], [0,0,0], 'period=5'],[[0,0,0],cgc.hex_to_rgb("#037c34") , 'period=5'],
                  
                 ]

    if 'Cassandra' in version:
        grid_length = 6
        big_torso_part1 = cgd.draw_trapezoid(pivot_row, pivot_col-grid_length-1,pivot_col+grid_length+1,  
                                      pivot_row+grid_length+grid_length, 
                                           slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'lr',
                                      shift_gap_left = 6, shift_amount_left = 1, shift_gap_right = 6, shift_amount_right = 1, 
                                     )[-2]
        big_torso_part2 = cgd.draw_trapezoid(max(r for r,c in big_torso_part1), 
                                 min(c for r,c in big_torso_part1 if r==max(r for r,c in big_torso_part1)),
                                 max(c for r,c in big_torso_part1 if r==max(r for r,c in big_torso_part1)),  
                                 max(r for r,c in big_torso_part1)+grid_length*3, 
                                           slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'lr',
                                      shift_gap_left = 6, shift_amount_left = -1, shift_gap_right =6, shift_amount_right = -1, 
                                     )[-2]
        big_torso = big_torso_part1+big_torso_part2
        
        big_torso_center_part1 = cgd.draw_trapezoid(pivot_row, pivot_col-grid_length,pivot_col+grid_length,  
                                      pivot_row+grid_length+grid_length, 
                                           slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                                      shift_gap_left = 3, shift_amount_left = -1, shift_gap_right = 3, shift_amount_right = -1, 
                                     )[-2]
        big_torso_center_part2 = cgd.draw_trapezoid(max(r for r,c in big_torso_center_part1), 
                                 min(c for r,c in big_torso_center_part1 if r==max(r for r,c in big_torso_center_part1)),
                                 max(c for r,c in big_torso_center_part1 if r==max(r for r,c in big_torso_center_part1)),  
                                 max(r for r,c in big_torso_center_part1)+grid_length*3, 
                                           slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'lr',
                                      shift_gap_left = 3, shift_amount_left = -1, shift_gap_right = 3, shift_amount_right = -1, 
                                     )[-2]
        big_torso_center = big_torso_center_part1+big_torso_center_part2
       
        head_row = pivot_row+10
        raw_body,line_dict = cgf.draw_human_body(head_row, pivot_col, version="7")[1:3]
        ln = SimpleNamespace(**line_dict)
        main_body = [pt for pt in raw_body if pt[0]<=ln.femoral_head_r] 
        ear = cgd.verticle_line(head_row, min(c for r,c in main_body if r== head_row), head_row-1, bend = 'left'
              )+cgd.verticle_line(head_row, max(c for r,c in main_body if r== head_row), head_row-1, bend = 'right'
              )
        hair = [pt for pt in main_body if pt[0]<ln.shoulder_joint_r and pt not in ear]
        
        chest_row = min(max(r for r,c in big_torso_center),  max(r for r,c in main_body))
        chest = [pt for pt in cg.hex_neighbours_n(chest_row, min(c for r,c in big_torso_center if r==chest_row)+grid_length//2, 
                                    n=grid_length
                 )+cg.hex_neighbours_n(chest_row, max(c for r,c in big_torso_center if r==chest_row)-grid_length//2, 
                                    n=grid_length
                 ) if pt[0]>=ln.elbow_r]
        thigh_joint_row= pivot_row+grid_length
        knee_joint_row = pivot_row-grid_length-grid_length-grid_length-grid_length
        
        left_femoral_head_locs = cgd.draw_slope_0p5_diagonal_shift(thigh_joint_row, 
                                     min(c for r,c in big_torso_center if r==thigh_joint_row)-grid_length, 
                                     knee_joint_row, 5, shift_amount=-1,
                                     left_down=False, right_down=False, left_up=True, right_up=False)
        right_femoral_head_locs = cgd.draw_slope_0p5_diagonal(thigh_joint_row, 
                                     max(c for r,c in big_torso_center if r==thigh_joint_row)+grid_length, 
                                     knee_joint_row, 
                                     left_down=False, right_down=False, left_up=False, right_up=True)
        left_calf_locs = cgd.draw_slope_1p5_diagonal(knee_joint_row, 
                                     min(c for r,c in left_femoral_head_locs if r==knee_joint_row), 
                                     knee_joint_row+grid_length+grid_length//2, 
                                     left_down=False, right_down=True, left_up=False, right_up=False)
        left_foot_locs = cgd.draw_slope_0p5_diagonal_shift(max(r for r,c in left_calf_locs), 
                                     min(c for r,c in left_calf_locs if r==max(r for r,c in left_calf_locs)),
                                     max(r for r,c in left_calf_locs)-grid_length-grid_length, 3, shift_amount=-1,
                                     left_down=False, right_down=False, left_up=False, right_up=True)

        
        right_calf_locs = cgd.draw_slope_8p3_diagonal(knee_joint_row, 
                                     min(c for r,c in right_femoral_head_locs if r==knee_joint_row), 
                                     knee_joint_row+grid_length+grid_length//2, 
                                     left_down=True, right_down=False, left_up=False, right_up=False)
        right_foot_locs = cgd.draw_slope_0p5_diagonal_shift(max(r for r,c in right_calf_locs), 
                                     min(c for r,c in right_calf_locs if r==max(r for r,c in right_calf_locs)), 
                                     max(r for r,c in right_calf_locs)-grid_length-grid_length, 3, shift_amount=-1,
                                     left_down=False, right_down=False, left_up=True, right_up=False)
        
        leg_length = knee_joint_row-thigh_joint_row
        left_leg = []
        for loc in left_femoral_head_locs:
            
            if loc[0]==max(r for r,c in left_femoral_head_locs):
                n = 10
            elif loc[0]>=leg_length//3*2:
                n = 7
            elif loc[0]<=leg_length//2:
                n = 4
            left_leg+=cg.hex_neighbours_n(loc[0], loc[1],  n=n)
        left_leg = [pt for pt in list(set(left_leg))    if pt not in big_torso]
        
        calf_length = max(r for r,c in left_calf_locs)-min(r for r,c in left_calf_locs)
        left_calf = []
        for loc in left_calf_locs:
            if loc[0]==min(r for r,c in left_calf_locs):
                n = 7
            elif loc[0]<=min(r for r,c in left_calf_locs)+3:
                n =6
            else:
                n = 4
            left_calf+=cg.hex_neighbours_n(loc[0], loc[1],  n=n)
        left_calf = [pt for pt in list(set(left_calf))    if pt not in big_torso+left_leg]
        
        left_foot= []
        for loc in left_foot_locs:
            if loc[0]==min(r for r,c in left_foot_locs):
                n = 4
            else:
                n=3
            left_foot+=cg.hex_neighbours_n(loc[0], loc[1],  n=n)
        left_foot = [pt for pt in list(set(left_foot))    if pt not in big_torso+left_leg+left_calf ]
        
        
        right_leg = []
        for loc in right_femoral_head_locs:
            
            if loc[0]==max(r for r,c in right_femoral_head_locs):
                n = 10
            elif loc[0]>=leg_length//2:
                n = 7
            elif loc[0]<=leg_length//2:
                n = 4
            right_leg+=cg.hex_neighbours_n(loc[0], loc[1],  n=n)
        right_leg = [pt for pt in list(set(right_leg))    if pt not in big_torso]
        
        right_calf = []
        for loc in right_calf_locs:
            if loc[0]==min(r for r,c in right_calf_locs):
                n = 7
            elif loc[0]<=min(r for r,c in right_calf_locs)+3:
                n =6
            else:
                n=4
            right_calf+=cg.hex_neighbours_n(loc[0], loc[1],  n=n)
        right_calf = [pt for pt in list(set(right_calf))    if pt not in big_torso+right_leg]
        
        right_foot= []
        for loc in right_foot_locs:
            if loc[0]==min(r for r,c in right_foot_locs):
                n = 4
            else:
                n=3
            right_foot+=cg.hex_neighbours_n(loc[0], loc[1],  n=n)
        right_foot = [pt for pt in list(set(right_foot))    if pt not in big_torso+right_leg+right_calf ]
        
        leg = left_leg+right_leg
        foot = left_foot+right_foot
        
        
        skin_center_part1 = cgd.draw_trapezoid(pivot_row, pivot_col-grid_length//3,pivot_col+grid_length//3,  
                                      pivot_row+grid_length+grid_length, 
                                           slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                                      shift_gap_left = 3, shift_amount_left = -1, shift_gap_right = 3, shift_amount_right = -1, 
                                     )[-2]
        skin_center_part2 = cgd.draw_trapezoid(max(r for r,c in skin_center_part1), 
                                 min(c for r,c in skin_center_part1 if r==max(r for r,c in skin_center_part1)),
                                 max(c for r,c in skin_center_part1 if r==max(r for r,c in skin_center_part1)),  
                                 max(r for r,c in skin_center_part1)+grid_length*3, 
                                           slope_left = '0.5 shift', slope_right = '0.5 shift', direction = 'lr',
                                      shift_gap_left = 3, shift_amount_left = -1, shift_gap_right = 3, shift_amount_right = -1, 
                                     )[-2]
        torso_skin = skin_center_part1+skin_center_part2
        flesh = cg.random_walks((min(r for r,c in torso_skin), min(c for r,c in torso_skin if r==min(r for r,c in torso_skin))-3), 8
                                , hex_rc_arr, down_weight=3, left_weight=3, right_weight=1, up_weight=0, seed=1, max_steps=40
                )+cg.random_walks((min(r for r,c in torso_skin), max(c for r,c in torso_skin if r==min(r for r,c in torso_skin))+3), 8
                                , hex_rc_arr, down_weight=3, left_weight=1, right_weight=3, up_weight=0, seed=1, max_steps=40
                )+cg.random_walks((min(r for r,c in big_torso), min(c for r,c in big_torso if r==min(r for r,c in big_torso))), 5
                                , hex_rc_arr, down_weight=0, left_weight=0, right_weight=5, up_weight=2, seed=1, max_steps=20
                )+cg.random_walks((min(r for r,c in big_torso), max(c for r,c in big_torso if r==min(r for r,c in big_torso))), 5
                                , hex_rc_arr, down_weight=0, left_weight=5, right_weight=0, up_weight=2, seed=1, max_steps=20
                )
        flesh = [pt for pt in list(set(list(itertools.chain.from_iterable(flesh)) )) if pt not in leg+left_calf+foot+torso_skin]
        flesh_up = [pt for pt in flesh if pt[0]<=min(r for r,c in torso_skin)]
        flesh_down = [pt for pt in flesh if pt[0]>min(r for r,c in torso_skin)]
        keys = ["torso_skin", "flesh_up", "flesh_down", 
                
                "main_body", "ear",
                
                "hair",  "chest", 
                
                "leg", "left_calf", "right_calf", "foot", 
#                "left_femoral_head_locs", "left_calf_locs", "left_foot_locs", 
#                "right_femoral_head_locs", "right_calf_locs", "right_foot_locs", 
               ]

        colors = [
                  [cgc.hex_to_rgb("#eeebd9"), [0,0,0]] , 
                    [cgc.hex_to_rgb("#410e1d"), [1,0,0], 'row max'] ,
                    [cgc.hex_to_rgb("#410e1d"), cgc.hex_to_rgb("#be0d18"),  'row min'] ,

                  [cgc.hex_to_rgb("#eeebd9"), cgc.hex_to_rgb("#86724e")],[cgc.hex_to_rgb("#eeebd9")],
                  
                  [cgc.hex_to_rgb("#ffe400")],[cgc.hex_to_rgb("#eeebd9"), [0,0,0]] ,
                  [cgc.hex_to_rgb("#eeebd9"), [0,0,0]] , 
                  [cgc.hex_to_rgb("#eeebd9"), [0,0,0], 'col max'] ,
                  [cgc.hex_to_rgb("#eeebd9"), [0,0,0], 'col min'] ,
                  [cgc.hex_to_rgb("#eeebd9"), [0,0,0]] , 
                  [[0.3,0.3,0.3]], [[0.3,0.3,0.3]],[[0.5,0.5,0.5]],[[0.5,0.5,0.5]],
                  [[1,0,0]], [[1,0,0]], [[1,0,0]], [[1,0,0]], [[1,0,0]], [[1,0,0]]
                 ]
    if 'head' in version:    
        grid_length = 1
        head_Full, face_center_line, eyebrow_center_loc, eye_line_loc, nose_start_loc, nose_end_loc, mouth_loc, bottom_lip_loc, jaw_end_loc, face_circle, jaw_circle, nose_length = cgf.draw_face_lines(pivot_row, pivot_col, grid_length,'long',  '+')
        
        face_center_line = [(r, c-1) for r,c in face_center_line]
        
        eyeline = cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1],  eye_line_loc[0]-grid_length-grid_length-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1], eye_line_loc[0]+grid_length+grid_length+grid_length,
                                             left_down=False, right_down=True, left_up=False, right_up= False
                    )
        eyebrowline = cgd.draw_slope_1p5_diagonal(eyebrow_center_loc[0], eyebrow_center_loc[1], 
                                                  eyebrow_center_loc[0]-grid_length-grid_length-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eyebrow_center_loc[0], eyebrow_center_loc[1], 
                                                  eyebrow_center_loc[0]+grid_length+grid_length+grid_length,
                                             left_down=False, right_down=True, left_up=False, right_up= False
                    )
        
        eyes_raw = cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1],  eye_line_loc[0]-grid_length-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1]-1,  eye_line_loc[0]-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1]+1,  eye_line_loc[0]-grid_length-grid_length,
                                                   left_down=False, right_down=False, left_up=True, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1], eye_line_loc[0]+grid_length,
                                             left_down=False, right_down=True, left_up=False, right_up= False
                    )+cgd.draw_slope_1p5_diagonal(eye_line_loc[0], eye_line_loc[1]-1, eye_line_loc[0]+grid_length,
                                             left_down=False, right_down=True, left_up=False, right_up= False
                    )+[(eye_line_loc[0], eye_line_loc[1]+1)]
        eyes = [pt for pt in eyes_raw if pt not in 
                face_center_line+[(r, c+1) for r,c in face_center_line]+[(r, c-1) for r,c in face_center_line]]
        
        left_ear_loc_1 =[(r,c) for r,c in eyeline if (r,c) in head_Full 
                         and r == max(rr for rr,cc in eyeline if (rr,cc) in head_Full)][0]
        left_ear_loc_2 =[(r,c) for r,c in eyebrowline if (r,c) in head_Full 
                         and r == max(rr for rr,cc in eyebrowline if (rr,cc) in head_Full)][0]
        right_ear_loc = [(r,c) for r,c in eyebrowline if (r,c) not in head_Full 
                         and r == min(rr for rr,cc in eyebrowline if (rr,cc) not in head_Full)][0]
        
        left_ear = cgd.horizontal_lines([(left_ear_loc_1[0], (left_ear_loc_1[1], left_ear_loc_1[1]+1)),
                                        (left_ear_loc_2[0], (left_ear_loc_2[1], left_ear_loc_2[1]+2)),
                                        ])
        right_ear = cgd.verticle_line(right_ear_loc[0], right_ear_loc[1], right_ear_loc[0]-2, bend = 'right')
        ears = left_ear +right_ear
        
        hair = list(set([(r,c) for r,c in head_Full if r== min(rr for rr,cc in head_Full) or r== min(rr for rr,cc in head_Full)+1 
               ]+[(R,C) for R,C in [pt  for pt in head_Full if pt[0]<= eyebrow_center_loc[0]] if 
                                 any(r==R for r,c in face_center_line) and
                  (C == max(c for r,c in head_Full if r==R) or C == max(c for r,c in head_Full if r==R)-1)
                 ]+[pt for pt in cg.hex_neighbours_n(eyebrow_center_loc[0], eyebrow_center_loc[1], n=grid_length*5) 
                   if pt not in head_Full]))
        
        
        hair_locs = sorted(list(set([(r,c) for r,c in head_Full if r== min(rr for rr,cc in head_Full) 
                           ]+[(R,C) for R,C in [pt  for pt in head_Full if pt[0]<= eyebrow_center_loc[0]] if 
                                 any(r==R for r,c in face_center_line) and C == max(c for r,c in head_Full if r==R)])))[::2]
                                
        hair_tip_loc = (min(rr for rr,cc in head_Full), max(c for r,c in face_center_line if r==min(rr for rr,cc in head_Full)))
        
        for hair_loc in hair_locs:
            height = nose_length-grid_length
            hair += cgd.draw_slope_0p5_diagonal(hair_loc[0], hair_loc[1], hair_loc[0]+height,
                                                                left_down=True, right_down=False, left_up=False, right_up=True
                             )
        hair+= cgd.draw_slope_0p5_diagonal(hair_tip_loc[0], hair_tip_loc[1], hair_tip_loc[0]+nose_length+grid_length,
                                                                left_down=True, right_down=False, left_up=False, right_up=True
                             )
        hair = list(set(hair))
        mouth_part1 = cgd.draw_slope_1p5_diagonal(mouth_loc[0], mouth_loc[1], mouth_loc[0]-grid_length,
                                                 left_down=False, right_down=False, left_up=True, right_up= False
                 )+ cgd.draw_slope_1p5_diagonal(mouth_loc[0], mouth_loc[1], mouth_loc[0]+grid_length,
                                                 left_down=False, right_down=True, left_up=False, right_up= False
                 )
        mouth_part2 = cgd.draw_slope_1p5_diagonal(min(r for r,c in mouth_part1), 
                                                  min(c for r,c in mouth_part1 if r==min(r for r,c in mouth_part1))+1, 
                                                  min(r for r,c in mouth_part1)+grid_length,
                                                 left_down=False, right_down=True, left_up=False, right_up= False
                 )+[(mouth_loc[0], mouth_loc[1]-1)]
        mouth = mouth_part1+mouth_part2
        
        if 'flip' in version:
            head_Full = cg.flip_wrtcol(pivot_col, head_Full)
            eyes = cg.flip_wrtcol(pivot_col, eyes)
            hair = cg.flip_wrtcol(pivot_col, hair)
            ears = cg.flip_wrtcol(pivot_col, ears)
            mouth = cg.flip_wrtcol(pivot_col, mouth)
        
        neck = []
        neck_start_loc = other_info
        neck_locs = cgd.draw_connect_line(neck_start_loc, (pivot_row, pivot_col), detail_info)
        for neck_loc in neck_locs:
            neck+=cg.hex_neighbours_n(neck_loc[0], neck_loc[1], n=3, keep_origin = True, return_frontier=False)
        neck= list(set(neck))
        if 'Decapitate' in version:    
            head_Full = cg.hex_neighbours_n(pivot_row, pivot_col, n=3, keep_origin = True, return_frontier=False)
            head_Full_COLOR = [cgc.hex_to_rgb("#be0d18"), 'sigmafactor=3.']
            keys = [
                    "neck",  "head_Full", 
                   ]
        else:
            keys = [
                    "neck",  "head_Full", "eyes",  "hair" , "ears", "mouth", 
                   ]
            head_Full_COLOR = [cgc.hex_to_rgb("#9d8863")]
         
        if pivot_col>=neck_start_loc[1]:
            neck_COLOR = [cgc.hex_to_rgb("#410e1d"), cgc.hex_to_rgb("#e7e89e"), [neck_start_loc, 100, 0, 100, 'hex', 'False']]
        else:
            neck_COLOR = [cgc.hex_to_rgb("#410e1d"), cgc.hex_to_rgb("#e7e89e"), [neck_start_loc, 100, 0, 100, 'hex', 'False']]
        
        colors = [neck_COLOR, 
                  head_Full_COLOR,
                  [[0.8,0.8,0.8]],[cgc.hex_to_rgb("#e7e89e")],[cgc.hex_to_rgb("#a48e66")],
                  [cgc.hex_to_rgb("#8f0415")],[[0,0,0]],[[1,0,0]],
                  
                 ]
        
    local_vars = locals()
    return cgc.keep_top_color({k: [local_vars[k], c] for k, c in zip(keys, colors)})

center_row = (max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2
center_col = (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2

pivot_Cassandra = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2,
              (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 3*2)
pivot_Riful = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2,
              (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 4)

print('pivot_Riful', pivot_Riful, 'pivot_Cassandra', pivot_Cassandra)
char_dict_ = {#'head': draw_char(pivot_Cassandra[0], pivot_Cassandra[1]-20, hex_rc_arr, 'head', 
#                                other_info = (center_row, center_col)),
#             
#             'head flip': draw_char(pivot_Cassandra[0], pivot_Cassandra[1]+10, hex_rc_arr, 'head flip', 
 #                                   other_info = (center_row, center_col)),
              
'Cassandra': draw_char(pivot_Cassandra[0], pivot_Cassandra[1], hex_rc_arr, 'Cassandra'),
     'Riful': draw_char(pivot_Riful[0], pivot_Riful[1], hex_rc_arr, 'Riful'),

}

hex_colors = cgc.color_row_gradient(hex_rc_arr, 
                            [0,0,0],cgc.hex_to_rgb("#a44a09"),
                            hex_rc_arr, hex_colors, sort = 'row', sigma_color = sigma_color,
                                                        end_weight= 0.01, mode = 'linear', pivot=None )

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
                    
                    if 'period' in sort_info:
                        
                        period_info= re.search(r"period\s*=\s*([\d.]+)", str(sort_info))
                        print(period_info)
                        period = int(period_info.group(1))
                    else:
                        period = None
                    print('mode', mode, 'pivot', pivot)

                    hex_colors = cgc.color_row_gradient(part, 
                            colors[0],colors[1],
                            hex_rc_arr, hex_colors, sort = 'row', sigma_color = sigma_color*sigmafactor, 
                                                        end_weight= 0.01, mode = mode, pivot=pivot , period = period)
        
        
                
        
        hex_colors[select_part] = (alpha * hex_colors[select_part]) + ((1 - alpha) * old_colors[select_part])     

pc.set_facecolor(hex_colors)
pc = PatchCollection(patches, facecolor=hex_colors,
                        edgecolor='#bbba90', linewidth=0.4, zorder=z_order_max-1)
ax.add_collection(pc)
pc.set_facecolor(hex_colors)
OUTPUT_FOLDER = 'RESULT'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_FILE   = os.path.join(OUTPUT_FOLDER, 'Claymore_scene.'+DOC)

plt.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches='tight')
print('saved')
