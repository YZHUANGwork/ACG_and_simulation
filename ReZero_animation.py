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

import astropy.units as u
import astropy.constants as const
import os
import re
import cg_plot_fn as cg
import cg_draw_fn as cgd
import cg_color_fn as cgc
import cg_draw_figure as cgf
import SOLN_Npendulum as SOLN
import ReZero_scene_plot as R_SCENE
rng = np.random.default_rng(42)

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
sigma_color = 0.03
hex_colors = cgc.color_row_gradient(hex_rc_arr, 
                            cgc.hex_to_rgb("#ff34e5"),[0,0,0],
                            hex_rc_arr, hex_colors, sort = 'col', sigma_color = sigma_color*2,
                                                        end_weight= 0.05, mode = 'linear', pivot=None ) 

background_hex_colors = hex_colors.copy()

def draw_soln_functions(version, other_info ):
    if version == 'Petelgeuse':
        [PIVOT_loc, t] = other_info
        
        

        sol = SOLN.NPendulum(l=[1.0 * u.m, 0.7 * u.m], m=[1.0 * u.kg, 0.5 * u.kg],
                     theta0=[0 * u.deg, 0 * u.deg], omega0=[np.pi * SOLN.angvel_UNIT, 2*np.pi * SOLN.angvel_UNIT])
        x2, y2 = sol.trajectory(t)
        x1_obj, y1_obj = x2[0], y2[0]   # object 1's x,y over time
        x2_obj, y2_obj = x2[1], y2[1]   # object 2's x,y over time

       
        grid_hex_rc_1, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H = cg.fn2grid( x1_obj, y1_obj,
                                        DOMAIN_W_SCALE=2, DOMAIN_H_SCALE=2.5,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, return_DOMAIN = True
                                    )
        grid_hex_rc_2= cg.fn2grid( x2_obj, y2_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        result = [grid_hex_rc_1, grid_hex_rc_2]
    elif version == 'Shiriusu':
        [PIVOT_loc, t] = other_info
        sol = SOLN.NPendulum(l=[1.0 * u.m, 0.4 * u.m], m=[1.0 * u.kg, 0.5 * u.kg],
                     theta0=[-120 * u.deg, -120 * u.deg], omega0=[np.pi * SOLN.angvel_UNIT, 2*np.pi * SOLN.angvel_UNIT])
        x2, y2 = sol.trajectory(t)
        x1_obj, y1_obj = x2[0], y2[0]   # object 1's x,y over time
        x2_obj, y2_obj = x2[1], y2[1]   # object 2's x,y over time

        _, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H = cg.fn2grid( x2.ravel(),  y2.ravel(),
                                        DOMAIN_W_SCALE=1.5, DOMAIN_H_SCALE=1.2,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, return_DOMAIN = True
                                    )
        grid_hex_rc_1= cg.fn2grid( x1_obj, y1_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        grid_hex_rc_2= cg.fn2grid( x2_obj, y2_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        result = [grid_hex_rc_1, grid_hex_rc_2]
        
    elif 'invisible hands' in version:
        [PIVOT_loc, t] = other_info
        if 'left' in version:
            sol = SOLN.NPendulum(l=[1.0 * u.m, 0.8 * u.m, 0.6 * u.m],
                     m=[3.0 * u.kg, 0.3 * u.kg, 0.2 * u.kg],
                     theta0=[0 * u.deg, 0 * u.deg, 0 * u.deg], 
                    omega0=[np.pi/3 * SOLN.angvel_UNIT, np.pi * SOLN.angvel_UNIT, np.pi*2 * SOLN.angvel_UNIT])
        elif 'right' in version:
            sol = SOLN.NPendulum(l=[1.0 * u.m, 0.8 * u.m, 0.6 * u.m],
                     m=[3.0 * u.kg, 0.3 * u.kg, 0.2 * u.kg],
                     theta0=[0 * u.deg, 0 * u.deg, 0 * u.deg], 
                    omega0=[-np.pi/3 * SOLN.angvel_UNIT, -np.pi * SOLN.angvel_UNIT, -np.pi*2 * SOLN.angvel_UNIT])
            
        x3, y3 = sol.trajectory(t)
        
        x1_obj, y1_obj = x3[0], y3[0]   # object 1's x,y over time
        x2_obj, y2_obj = x3[1], y3[1]   # object 2's x,y over time
        x3_obj, y3_obj = x3[2], y3[2]   # object 3's x,y over time

        _, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H = cg.fn2grid( x3.ravel(),  y3.ravel(),
                                        DOMAIN_W_SCALE=2, DOMAIN_H_SCALE=1,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, return_DOMAIN = True
                                    )
        grid_hex_rc_1= cg.fn2grid( x1_obj, y1_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        grid_hex_rc_2= cg.fn2grid( x2_obj, y2_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        grid_hex_rc_3= cg.fn2grid( x3_obj, y3_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        result = [grid_hex_rc_1, grid_hex_rc_2, grid_hex_rc_3]
        
    elif 'chain' in version:
        [PIVOT_loc, t] = other_info
        sol = SOLN.NPendulum(l=[1.0 * u.m, 0.8 * u.m, 0.6 * u.m],
                     m=[1 * u.kg, 0.3 * u.kg, 0.2 * u.kg],
                     theta0=[0 * u.deg, 0 * u.deg, 0 * u.deg], 
                    omega0=[np.pi * SOLN.angvel_UNIT, 3*np.pi * SOLN.angvel_UNIT, np.pi*2 * SOLN.angvel_UNIT])
       
        x3, y3 = sol.trajectory(t)
        
        x1_obj, y1_obj = x3[0], y3[0]   # object 1's x,y over time
        x2_obj, y2_obj = x3[1], y3[1]   # object 2's x,y over time
        x3_obj, y3_obj = x3[2], y3[2]   # object 3's x,y over time

        _, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H = cg.fn2grid( x3.ravel(),  y3.ravel(),
                                        DOMAIN_W_SCALE=0.8, DOMAIN_H_SCALE=0.8,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, return_DOMAIN = True
                                    )
        grid_hex_rc_1= cg.fn2grid( x1_obj, y1_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        grid_hex_rc_2= cg.fn2grid( x2_obj, y2_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        grid_hex_rc_3= cg.fn2grid( x3_obj, y3_obj,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H )
                                    )
        result = [grid_hex_rc_1, grid_hex_rc_2, grid_hex_rc_3]
    return result


t_half = np.linspace(0, 8, 300) * u.s

t_full = np.linspace(0, 16, 600) * u.s

def get_dynamic_invisible_hands(start_loc, end_loc,detail_info):
    locs_raw = cgd.draw_connect_line(start_loc, end_loc, detail_info)
    hands = []
    for loc in locs_raw:
        n = 2 if loc[0]<(start_loc[0]+end_loc[0])//2 else 1
        hands +=cg.hex_neighbours_n(loc[0], loc[1], n=n, keep_origin = True, return_frontier=False)
    keys = ['hands']
    colors = [[ [0,0,0], cgc.hex_to_rgb("#6e00dc"),'row'],  ]
    local_vars = locals()
                
    return cgc.keep_top_color({k: [local_vars[k], c] for k, c in zip(keys, colors)})

Petelgeuse_pivot_loc = (15, max(c for r,c in hex_rc_arr)//2)
[Petelgeuse_grid_hex_rc_head, Petelgeuse_grid_hex_rc_eye] = draw_soln_functions('Petelgeuse', [Petelgeuse_pivot_loc, t_half] )

Shiriusu_pivot_loc = R_SCENE.calf_pivot
[Shiriusu_grid_hex_rc_calf,  Shiriusu_grid_hex_rc_foot] = draw_soln_functions('Shiriusu', [Shiriusu_pivot_loc, t_half] )


left_hand_pivot_loc = (0, max(c for r,c in hex_rc_arr)//4)
[left_hand_grid_hex_rc_1, left_hand_grid_hex_rc_2, left_hand_grid_hex_rc_3] = draw_soln_functions('invisible hands left', 
                                                                                                  [left_hand_pivot_loc, t_full] )
right_hand_pivot_loc = (0, max(c for r,c in hex_rc_arr)//4*3)
[right_hand_grid_hex_rc_1, right_hand_grid_hex_rc_2, right_hand_grid_hex_rc_3] = draw_soln_functions('invisible hands right', 
                                                                                                  [right_hand_pivot_loc, t_full] )
chain_pivot_loc = (max(r for r,c in hex_rc_arr)//2, max(c for r,c in hex_rc_arr)//2)
[chain_grid_hex_rc_1, chain_grid_hex_rc_2, chain_grid_hex_rc_3] = draw_soln_functions('chain',  [chain_pivot_loc, t_half] )

# ── UPDATE ──────────────────────────────────────────────────────────────
total_seconds = 18

total_frames = max(len(t_half), len(t_full))
print("total_frames", total_frames)

def update(snapshot):
    current_hex_colors = background_hex_colors.copy()
    current_snapshot = snapshot
    print("current_snapshot", current_snapshot)
    
    left_loc_1 = left_hand_grid_hex_rc_1[snapshot]
    left_loc_2 = left_hand_grid_hex_rc_2[snapshot]
    left_loc_3 = left_hand_grid_hex_rc_3[snapshot]
    
    right_loc_1 = right_hand_grid_hex_rc_1[snapshot]
    right_loc_2 = right_hand_grid_hex_rc_2[snapshot]
    right_loc_3 = right_hand_grid_hex_rc_3[snapshot]
    
    
    left_connect_lines = cgd.draw_connect_line(left_hand_pivot_loc, left_loc_1, detail_info
                         )+cgd.draw_connect_line(left_loc_1, left_loc_2, detail_info
                         )+cgd.draw_connect_line(left_loc_2, left_loc_3, detail_info
                         )
    left_hands = []
    for loc in set(left_connect_lines):
        if loc[0]<max(r for r,c in left_connect_lines)//4:
            n = 3
        elif loc[0]>=max(r for r,c in left_connect_lines)//4 and loc[0]< max(r for r,c in left_connect_lines)//2:
            n=2
        else:
            n=1
        left_hands +=cg.hex_neighbours_n(loc[0], loc[1], n=n, keep_origin = True, return_frontier=False)
    
    right_connect_lines = cgd.draw_connect_line(right_hand_pivot_loc, right_loc_1, detail_info
                         )+cgd.draw_connect_line(right_loc_1, right_loc_2, detail_info
                         )+cgd.draw_connect_line(right_loc_2, right_loc_3, detail_info
                         )
    right_hands = []
    for loc in set(right_connect_lines):
        if loc[0]<max(r for r,c in right_connect_lines)//4:
            n = 3
        elif loc[0]>=max(r for r,c in right_connect_lines)//4 and loc[0]< max(r for r,c in right_connect_lines)//2:
            n=2
        else:
            n=1
        right_hands +=cg.hex_neighbours_n(loc[0], loc[1], n=n, keep_origin = True, return_frontier=False)
    
    if snapshot < total_frames // 2:
        current_snapshot = snapshot
        loc_head = Petelgeuse_grid_hex_rc_head[current_snapshot]
        loc_eye = Petelgeuse_grid_hex_rc_eye[current_snapshot]
        Petelgeuse_connect_line = cgd.draw_connect_line((loc_head[0], loc_head[1]+3), (loc_eye[0], loc_eye[1]+3), detail_info)
    
        current_dict = {'left_hands': {'left_hands': [left_hands,[ [0,0,0], cgc.hex_to_rgb("#6e00dc"),'row']] },
                   'right_hands': {'right_hands': [right_hands,[ [0,0,0], cgc.hex_to_rgb("#6e00dc"),'row']] },
       "invisible hands dynamic": get_dynamic_invisible_hands(Petelgeuse_pivot_loc, loc_head,detail_info),
       "Petelgeuse dynamic head": R_SCENE.draw_char(loc_head[0], loc_head[1], hex_rc_arr, "Petelgeuse dynamic head"),
                   'connect line': {'line': [Petelgeuse_connect_line,[cgc.hex_to_rgb("#440105"),cgc.hex_to_rgb("#96040c"), 'col']  ] },
                   "Petelgeuse dynamic eyeball": R_SCENE.draw_char(loc_eye[0], loc_eye[1], hex_rc_arr, "Petelgeuse dynamic eyeball"),
                 }
    else:   
        current_snapshot = snapshot - total_frames // 2
        loc_calf = Shiriusu_grid_hex_rc_calf[current_snapshot]
        loc_foot = Shiriusu_grid_hex_rc_foot[current_snapshot]


        calf_connect_lines = cgd.draw_connect_line(Shiriusu_pivot_loc, loc_calf, detail_info)
        foot = cgd.draw_connect_line(loc_calf, loc_foot, detail_info)+cg.hex_neighbours_n(loc_calf[0], loc_calf[1], n=1, 
                                                                                          keep_origin = True, return_frontier=False)
        calf = []
        for loc in calf_connect_lines:
            if loc in cg.hex_neighbours_n(Shiriusu_pivot_loc[0], Shiriusu_pivot_loc[1], n=6):
                n= 1
            else: n=0
            calf +=cg.hex_neighbours_n(loc[0], loc[1], n=n, keep_origin = True, return_frontier=False)


        chain_loc_1 = chain_grid_hex_rc_1[current_snapshot]
        chain_loc_2 = chain_grid_hex_rc_2[current_snapshot]
        chain_loc_3 = chain_grid_hex_rc_3[current_snapshot]
        chain_connect_lines = cgd.draw_connect_line(chain_pivot_loc, chain_loc_1, detail_info
                             )+cgd.draw_connect_line(chain_loc_1, chain_loc_2, detail_info
                             )+cgd.draw_connect_line(chain_loc_2, chain_loc_3, detail_info
                             )
        chain = []
        for loc in list(set(chain_connect_lines))[::3]:
            chain +=cg.hex_neighbours_n(loc[0], loc[1], n=1, keep_origin = False, return_frontier=True)[-1]

        current_dict = {'left_hands': {'left_hands': [left_hands,[ [0,0,0]]] },
                       'right_hands': {'right_hands': [right_hands,[ [0,0,0]]] },
                       'chain': {'chain': [chain,[cgc.hex_to_rgb("#ffde00")]] },
           "Shiriusu static": R_SCENE.draw_char(10, max(c for r, c in hex_rc_arr)-10, hex_rc_arr, "Shiriusu static"),
                        'Shiriusu leg': {'calf': [calf,[ [0.95,0.95,0.95]]] ,'foot': [foot,[ [0.95,0.95,0.95]]]},

      }
   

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

                        #print(mode)
                        current_hex_colors = cgc.color_hex_gradient(part,colors[0],colors[1], hex_rc_arr, 
                                current_hex_colors, center, n_layers,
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


    pc.set_facecolor(current_hex_colors)
    return (pc,)



FPS = (total_frames / (total_seconds * u.s))
time_gap = ((1 / FPS).to(u.ms)).value
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=time_gap, blit=False)
# ── SAVE ──────────────────────────────────────────────────────────────────
OUTPUT_FOLDER = 'RESULT'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, 'ReZero_animation.mp4')

print(f"Encoding {OUTPUT_FILE} ...")
writer = animation.FFMpegWriter(
    fps=float(FPS.value), codec='libvpx-vp9',
    extra_args=['-b:v', '0', '-crf', '33', '-deadline', 'good', '-cpu-used', '2'],
)
ani.save(OUTPUT_FILE, writer=writer, dpi=DPI)
print(f"Saved -> {OUTPUT_FILE}")