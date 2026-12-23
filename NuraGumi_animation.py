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
import astropy.units as u
import astropy.constants as const
import os
import re
import cg_plot_fn as cg
import cg_draw_fn as cgd
import cg_color_fn as cgc
import cg_draw_figure as cgf

import SOLN_HYDROGEN as SOLN
import NuraGumi_scene_plot as N_SCENE
rng = np.random.default_rng(42)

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

# ── UPDATE ──────────────────────────────────────────────────────────────
STATES_tails = [(3, 2, 1),
                (4, 3,1), (4, 3,2), 
               (5, 4, 1),(5, 4, 2),(5, 4, 3),
              (6, 5, 1),(6, 5, 2),(6, 5, 3),(6, 5, 4),
            (7, 6, 1), (7, 6, 2),(7, 6, 3),(7, 6, 4),(7, 6, 5),
          (8, 7, 1),(8, 7, 2),(8, 7, 3),(8, 7, 4),(8, 7, 5),(8, 7, 6),
         (9, 8, 1),(9, 8, 2),(9, 8, 3),(9, 8, 4),(9, 8, 5),(9, 8, 6),(9, 8,7),
         (10, 9, 1),(10, 9, 2),(10, 9, 3),(10, 9, 4),(10, 9, 5),(10, 9, 6),(10, 9,7),(10, 9,8),
         (11, 10, 1),(11, 10, 2),(11, 10, 3),(11, 10, 4),(11, 10, 5),(11, 10, 6),(11, 10,7),(11, 10,8),(11, 10,9),
         (12, 11, 1),(12, 11, 2),(12, 11, 3),(12, 11, 4),(12, 11, 5),(12, 11, 6),(12, 11,7),(12, 11,8),(12, 11,9),(12, 11, 10),
         (13, 12, 1),(13, 12, 2),(13, 12, 3),(13, 12, 4),(13, 12, 5),(13, 12, 6),(13, 12,7),(13, 12,8),(13, 12,9),(13, 12, 10),(13, 12, 11),
               ]

STATES_tails = [(a, b, c) for (a, b), g in itertools.groupby(STATES_tails, key=lambda t: t[:2]) for c in reversed([x[2] for x in g])]
count_dict = {k: len(list(g)) for k, g in itertools.groupby(STATES_tails, key=lambda t: t[:2])}

STATES_water = [(3, 1, 0), (3, 2, 0),
          (4, 1, 0), (4, 2, 0), (4, 3, 0), (4, 2,1), 
          (5, 1, 0), (5, 2, 0), (5, 3, 0),(5, 4, 0), (5, 2, 1), (5, 3, 1),(5, 3, 2),
          (6, 1, 0), (6, 2, 0), (6, 3, 0),(6, 4, 0), (6, 5, 0),(6, 2, 1), (6, 3, 1),(6, 3, 2),(6, 4, 1),(6, 4, 2),(6, 4, 3),
     (7, 1, 0), (7, 2, 0), (7, 3, 0),(7, 4, 0), (7, 5, 0), (7, 6, 0),(7, 2, 1),(7, 3, 1),(7, 3, 2),(7, 4, 1),(7,4, 2),(7, 4, 3),
     (7, 5, 1), (7, 5, 2), (7, 5, 3), (7, 5, 4), 
          
     (8, 1, 0), (8, 2, 0), (8, 3, 0),(8, 4, 0), (8, 5, 0), (8, 6, 0),(8, 7, 0),(8, 2, 1),(8, 3, 1),(8, 3, 2),(8, 4, 1),(8,4, 2),(8, 4, 3),
     (8, 5, 1), (8, 5, 2), (8, 5, 3), (8, 5, 4), (8, 6, 1), (8, 6, 2),(8, 6, 3),(8, 6, 4),(8, 6, 5),
         
     (9, 1, 0), (9, 2, 0), (9, 3, 0),(9, 4, 0), (9, 5, 0), (9, 6, 0),(9, 7, 0), (9, 8, 0), (9, 2, 1),(9, 3, 1),(9, 3, 2),
     (9, 4, 1),(9,4, 2),(9, 4, 3),(9, 5, 1), (9, 5, 2), (9, 5, 3), (9, 5, 4), (9, 6, 1), (9, 6, 2),(9, 6, 3),(9, 6, 4),(9, 6, 5), 
     (9, 7, 1), (9, 7, 2),(9, 7, 3),(9, 7, 4),(9, 7, 5),(9, 7, 6),      
         ]
PIVOT_loc = ((max(r for r,c in hex_rc_arr)+min(r for r,c in hex_rc_arr))//2, 
             (max(c for r,c in hex_rc_arr)+min(c for r,c in hex_rc_arr))//2)
             
total_seconds = 18

Phase_water_start = 0
Phase_water_end = Phase_water_start+len(STATES_water)

Phase_tail_start = Phase_water_end
Phase_tail_end = Phase_tail_start+len(STATES_tails)


total_frames = Phase_tail_end
print("total_frames", total_frames)

def update(snapshot):
    print(snapshot)
    current_hex_colors = background_hex_colors.copy()
    if snapshot>=Phase_water_start and snapshot<Phase_water_end:
        
        current_state_snapshot= snapshot-Phase_water_start
        current_STATES = STATES_water[current_state_snapshot]
        current_alpha, current_add_hex_colors = N_SCENE.draw_bkgd(hex_rc_arr,current_STATES, 'zoomout',
                                      cgc.hex_to_rgb("##0f1b32"), 0.08 )
        picks = [hex_rc_arr[i] for i in rng.choice(len(hex_rc_arr), size=10, replace=False)]
        flower_dict = {str(i+1): N_SCENE.draw_char(r, c, hex_rc_arr, 'yamabuki flower') for i, (r, c) in enumerate(picks)}
        current_dict_ = {    
            'fox top flip': N_SCENE.draw_char(N_SCENE.head_center_row-20, N_SCENE.head_center_col+3, hex_rc_arr, 'fox top fliprow'),
             'fox top': N_SCENE.draw_char(N_SCENE.head_center_row, N_SCENE.head_center_col-3, hex_rc_arr, 'fox top'),**flower_dict
           }
        
    elif  snapshot>=Phase_tail_start and snapshot<Phase_tail_end:
        current_state_snapshot= snapshot-Phase_tail_start
        
        current_STATES = STATES_tails[current_state_snapshot]
        counts = count_dict[current_STATES[:2]]
        current_left_right_boundary= N_SCENE.max_right-counts*3
        current_alpha, current_add_hex_colors = N_SCENE.draw_bkgd(hex_rc_arr,current_STATES, 'zoomin',
                                      cgc.hex_to_rgb("#0f2b62"), 0.08 )
        current_dict_ = {
             'fox side sailor': N_SCENE.draw_char(13, N_SCENE.head_center_col, hex_rc_arr, 'fox side sailor'),
            'fox side kimono': N_SCENE.draw_char(13, N_SCENE.head_center_col, hex_rc_arr, 'fox side kimono'),

            }
    
        print('current_STATES', current_STATES, 'counts', counts)
        print('current_left_right_boundary', current_left_right_boundary)
    
        current_hex_colors= (current_alpha * current_add_hex_colors
                                      ) + ((1 - current_alpha) * background_hex_colors.copy() )
    
    
    for char, dict_ in current_dict_.items(): 
       
        for key in dict_.keys():
            part_RAW  = dict_.get(key)[0]
            part = [pt for pt in part_RAW if pt in hex_rc_arr]
            
            if 'fox side sailor' in char:
                part = [pt for pt in part if pt[1]>=current_left_right_boundary]
            if 'fox side kimono' in char:
                part = [pt for pt in part if pt[1]<=current_left_right_boundary]
            if len(part)==0:
                continue
            select_part= cg.select_mask(part,hex_rc_arr)
            colors = dict_.get(key)[1] 

            m = re.search(r"sigmafactor\s*=\s*([\d.]+)", str(colors))
            sigmafactor = float(m.group(1)) if m else 1.

            m_alpha = re.search(r"alpha\s*=\s*([\d.]+)", str(colors))
            alpha = float(m_alpha.group(1)) if m_alpha else 1.
            old_colors = current_hex_colors.copy()

            is_single_with_modifier = len(colors) == 2 and isinstance(colors[1], str) and ('sigmafactor' in colors[1] or 'alpha' in colors[1])

            is_striped = len(colors) == 3 and isinstance(colors[-1], str) and 'stripe' in colors[-1]
            if is_striped:
                print('is_striped')
                stripe_sort = 'row' if 'row' in colors[-1] else 'col'
                STRIPE_WIDTH = int(''.join(filter(str.isdigit, colors[-1])) or 1)
                stripe_target_colors = cgc.color_stripe(hex_rc_arr, STRIPE_WIDTH=STRIPE_WIDTH,
                                                        STRIPE_PALETTE=[colors[0], colors[1]], sort=stripe_sort)
                current_hex_colors[select_part] = np.array([cgc.select_normal_color([True], c, np.ones(3)*sigma_color*sigmafactor)[0]
                                                      for c in stripe_target_colors[select_part]
                                                     ])

                continue

            elif len(colors) == 1 or is_single_with_modifier:
                current_hex_colors[select_part] = cgc.select_normal_color(select_part, colors[0], np.ones(3)*sigma_color*sigmafactor) 

            else:
                if len(colors) == len(hex_rc_arr):
                    #FULLY DEFINED COLORS
                    for idx in np.where(select_part)[0]:
                        current_hex_colors[idx] = cgc.select_normal_color([True], colors[idx], np.ones(3) * sigma_color*sigmafactor)[0]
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
                            current_hex_colors = cgc.color_hex_gradient(part,colors[0],colors[1], hex_rc_arr, 
                                    current_hex_colors, center, n_layers,
                                    sigma_color=sigma_color*sigmafactor, end_weight=0.01, period=None, mode=mode,
                                    start_n=0, end_n=None, input_boundary=False )
                        else:

                            current_hex_colors = cgc.color_hex_gradient(part,colors[0],colors[1], hex_rc_arr, 
                                current_hex_colors, center, n_layers,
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
                        #print('mode', mode)
                        current_hex_colors = cgc.color_row_gradient(part, 
                                colors[0],colors[1],
                                hex_rc_arr, current_hex_colors, sort = 'col', sigma_color = sigma_color*sigmafactor,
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

                        #print('mode', mode, 'pivot', pivot)

                        current_hex_colors = cgc.color_row_gradient(part, 
                                colors[0],colors[1],
                                hex_rc_arr, current_hex_colors, sort = 'row', sigma_color = sigma_color*sigmafactor, 
                                                            end_weight= 0.01, mode = mode, pivot=pivot )




            current_hex_colors[select_part] = (alpha * current_hex_colors[select_part]) + ((1 - alpha) * old_colors[select_part])   
    
    if snapshot>=Phase_water_start and snapshot<Phase_water_end:
        current_hex_colors= (current_alpha * current_add_hex_colors
                                      ) + ((1 - current_alpha) * old_colors)
    
    pc.set_facecolor(current_hex_colors)
    return (pc,)



FPS = (total_frames / (total_seconds * u.s))
time_gap = ((1 / FPS).to(u.ms)).value
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=time_gap, blit=False)
# ── SAVE ──────────────────────────────────────────────────────────────────
OUTPUT_FOLDER = 'RESULT'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, 'NuraGumi_animation.mp4')

print(f"Encoding {OUTPUT_FILE} ...")
writer = animation.FFMpegWriter(
    fps=float(FPS.value), codec='libvpx-vp9',
    extra_args=['-b:v', '0', '-crf', '33', '-deadline', 'good', '-cpu-used', '2'],
)
ani.save(OUTPUT_FILE, writer=writer, dpi=DPI)
print(f"Saved -> {OUTPUT_FILE}")
