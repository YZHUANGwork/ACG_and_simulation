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
import TokyoGhoul_scene_plot as G_SCENE
import SOLN_MinPath as SOLN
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
sigma_color = 0.03
hex_colors = cgc.color_row_gradient(hex_rc_arr, 
                            [0,0,0],cgc.hex_to_rgb("#7cfbff"),
                            hex_rc_arr, hex_colors, sort = 'row', sigma_color = sigma_color,
                                                        end_weight= 0.01, mode = 'linear', pivot=None ) 

background_hex_colors = hex_colors.copy()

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


chain_pivot = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2+15, max(c for r, c in hex_rc_arr) // 3 )
 
[_, chain_DOMAIN_W, chain_DOMAIN_H, chain_CANVAS_PHYSICAL_W,chain_CANVAS_PHYSICAL_H ] =G_SCENE.draw_soln_functions('chain region', 
                                                     [chain_pivot, bc_left_values[-1], bc_right_values[-1], L_values[-1], 1000] )

foam_x_left_fixed = 0.* u.m   
R0 = 12.0 * u.m    
D_foam_values = np.linspace(0.15, 1.15, N) * R0
foam_pivot = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2, 
              (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2)


[_, foam_DOMAIN_W, foam_DOMAIN_H, foam_CANVAS_PHYSICAL_W,foam_CANVAS_PHYSICAL_H ] =G_SCENE.draw_soln_functions('foam region', 
                                                     [foam_pivot, D_foam_values[-1], 1000, R0, foam_x_left_fixed] )

print(len(D_foam_values))
wing_accum = set()
# ── UPDATE ──────────────────────────────────────────────────────────────
total_seconds = 18

Phase_wing_start = 5
Phase_top_start = Phase_wing_start+N
Phase_bot_start = Phase_top_start+N
Phase_bot_end = Phase_bot_start+N
total_frames = Phase_bot_end
print("total_frames", total_frames)

def update(snapshot):
    current_hex_colors = background_hex_colors.copy()
    current_top_snapshot = min(len(frac)-1, snapshot-Phase_top_start)
    current_bot_snapshot = min(len(frac)-1, snapshot-Phase_bot_start)
    current_wing_snapshot = min(len(frac)-1, snapshot-Phase_wing_start)
    
    if snapshot<Phase_wing_start:
        current_dict = {"Touka mask": G_SCENE.draw_char(chain_pivot[0]-5, chain_pivot[1], hex_rc_arr,"Touka mask")}
    else:
        if snapshot>=Phase_wing_start:
            current_dict = {}
            current_bc_left = bc_left_values[current_wing_snapshot]
            current_bc_right = bc_right_values[current_wing_snapshot]
            current_L = L_values[current_wing_snapshot]
            [chain_grid_hex_rc, weightx_left, weighty_left, weightx_right, weighty_right] = G_SCENE.draw_soln_functions('chain', 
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


            right_wing = list(set(right_wing))
            left_wing = list(set(left_wing))

            global wing_accum
            wing_accum |= set(left_wing + right_wing)
            
            current_dict['chain'] = {'global wing': [wing_accum, 
                                              [cgc.hex_to_rgb("#983a46"),cgc.hex_to_rgb("#4a171d"), 'sigmafactor=2.', 
                                               [chain_pivot, 100, 0, 100, 'hex', 'False'] ]
                                                        ],
                                         'local wing': [left_wing+right_wing, 
                                              [cgc.hex_to_rgb("#dc5a6a"),cgc.hex_to_rgb("#48040d"), 'sigmafactor=2.', 
                                               [chain_pivot, 100, 0, 100, 'hex', 'False']]
                                                       ]
                                        }
            current_dict["Touka ghoul"] = G_SCENE.draw_char(chain_pivot[0]-5, chain_pivot[1], hex_rc_arr,"Touka ghoul")
                                               
        if snapshot >=Phase_top_start:
            print("current_top_snapshot", current_top_snapshot)
            
            current_D_foam_value = D_foam_values[current_top_snapshot]
            [foam_top_grid_hex_rc, foam_bot_grid_hex_rc] = G_SCENE.draw_soln_functions('foam', [foam_pivot, current_D_foam_value,800, R0, 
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
            current_hex_colors = cgc.color_hex_gradient(top_,cgc.hex_to_rgb("#78715c"),cgc.hex_to_rgb("#f3e494"), hex_rc_arr, 
                                    current_hex_colors, foam_pivot, 100,
                                    sigma_color=sigma_color, end_weight=0.1, period=None, mode='linear',
                                    start_n=0, end_n=None, input_boundary=False)
            current_hex_colors = cgc.color_hex_gradient(top_skeleton,cgc.hex_to_rgb("#a16f7f"),cgc.hex_to_rgb("#d84233"), hex_rc_arr, 
                                    current_hex_colors, foam_pivot, 100,
                                    sigma_color=sigma_color*2, end_weight=0.1, period=None, mode='linear',
                                    start_n=0, end_n=None, input_boundary=False)
           
            current_dict['top_'] = {'top_': [top_, 
                                              [cgc.hex_to_rgb("#78715c"),cgc.hex_to_rgb("#f3e494"), 
                                               [foam_pivot, 100, 0, 100, 'hex', 'False'] ]
                                                        ],
                                         'top_skeleton': [top_skeleton, 
                                              [cgc.hex_to_rgb("#a16f7f"),cgc.hex_to_rgb("#d84233"), 'sigmafactor=2.', 
                                               [foam_pivot, 100, 0, 100, 'hex', 'False']]
                                                       ]
                                        }
            current_dict['hinami'] = G_SCENE.draw_char(foam_pivot[0]-8, foam_pivot[1], hex_rc_arr,"Hinami human")
        
        if snapshot >=Phase_bot_start:
            print("current_bot_snapshot", current_bot_snapshot)


            current_D_foam_value = D_foam_values[current_bot_snapshot]
            [foam_top_grid_hex_rc, foam_bot_grid_hex_rc] = G_SCENE.draw_soln_functions('foam', [foam_pivot, current_D_foam_value,800, R0, 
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
            
            current_dict['bot_'] = {'top_': [bot_, 
                                              [cgc.hex_to_rgb("#78715c"),cgc.hex_to_rgb("#c8c5b6"), 
                                               [foam_pivot, 100, 0, 100, 'hex', 'False'] ]
                                                        ],
                                         'bot_skeleton': [bot_skeleton, 
                                              [cgc.hex_to_rgb("#d84233"), 'sigmafactor=2.', ]
                                                       ]
                                        }
            current_dict.pop('hinami', None)
            
            current_dict['hinami'] = G_SCENE.draw_char(foam_pivot[0]-8, foam_pivot[1], hex_rc_arr,"Hinami ghoul")
        
      
    for char, dict_ in current_dict.items(): 
        for key in dict_.keys():

            part  = dict_.get(key)[0]
            
            colors = dict_.get(key)[1] 

            m = re.search(r"sigmafactor\s*=\s*([\d.]+)", str(colors))
            sigmafactor = float(m.group(1)) if m else 1.

            is_single_with_modifier = len(colors) == 2 and isinstance(colors[1], str) and 'sigmafactor' in colors[1]


            is_striped = len(colors) == 3 and isinstance(colors[-1], str) and 'stripe' in colors[-1]
            if is_striped:
                select_part= cg.select_mask(part,hex_rc_arr)
                stripe_target_colors = cgc.color_stripe(hex_rc_arr, STRIPE_WIDTH=1, 
                                                        STRIPE_PALETTE=[np.array(colors[0]), np.array(colors[1])])
                current_hex_colors[select_part] = np.array([cgc.select_normal_color([True], c, np.ones(3)*sigma_color*2)[0]
                                                        for c in stripe_target_colors[select_part] 
                                                       ])

                continue
            if len(colors) == 1 or is_single_with_modifier:

                select_part= cg.select_mask(part,hex_rc_arr)
                current_hex_colors[select_part] = cgc.select_normal_color(select_part, colors[0], np.ones(3)*sigma_color*sigmafactor) 

            else:
                if len(colors) == len(hex_rc_arr):
                    print('FULLY DEFINED COLORS')
                    select_part = cg.select_mask(part, hex_rc_arr)

                    for idx in np.where(select_part)[0]:
                        current_hex_colors[idx] = cgc.select_normal_color([True], colors[idx], np.ones(3) * sigma_color*sigmafactor)[0]
                else:
                    sort_info = colors[-1]
                    if 'hex' in str(sort_info):
                        #print('sored by hex')
                        #print(part)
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

                        current_hex_colors = cgc.color_row_gradient(part, 
                                colors[0],colors[1],
                                hex_rc_arr, current_hex_colors, sort = 'row', sigma_color = sigma_color*sigmafactor, 
                                                            end_weight= 0.01, mode = mode, pivot=pivot )

    pc.set_facecolor(current_hex_colors)
    return (pc,)



FPS = (total_frames / (total_seconds * u.s))
time_gap = ((1 / FPS).to(u.ms)).value
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=time_gap, blit=False)
# ── SAVE ──────────────────────────────────────────────────────────────────
OUTPUT_FOLDER = 'RESULT'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, 'TokyoGhoul_animation.mp4')

print(f"Encoding {OUTPUT_FILE} ...")
writer = animation.FFMpegWriter(
    fps=float(FPS.value), codec='libvpx-vp9',
    extra_args=['-b:v', '0', '-crf', '33', '-deadline', 'good', '-cpu-used', '2'],
)
ani.save(OUTPUT_FILE, writer=writer, dpi=DPI)
print(f"Saved -> {OUTPUT_FILE}")
