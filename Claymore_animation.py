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


import CALC_ORBITLIMITS as CALC
import Claymore_scene_plot as C_SCENE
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

hex_colors = cgc.color_row_gradient(hex_rc_arr, 
                            [0,0,0],cgc.hex_to_rgb("#a44a09"),
                            hex_rc_arr, hex_colors, sort = 'row', sigma_color = sigma_color,
                                                        end_weight= 0.01, mode = 'linear', pivot=None )


background_hex_colors = hex_colors.copy()
def draw_soln_functions(version, other_info = None ):
    PIVOT_loc = other_info
    M_primary = 5.972e24 * u.kg

    # ── third body (the Sun), needed only for hill_radius() ────────────────────
    M_outer = 1.989e30 * u.kg
    r_outer = 1.496e11 * u.m

    body = CALC.OrbitLimits(s_cm=3.844e8 * u.m)  # real Earth-Moon distance, all else default

    roche = body.roche_limit_rigid()
    hill = body.hill_radius(M_outer, r_outer)

    
    s_cm_list = np.geomspace(hill, roche, 50)

    # ── delta_radius of that distance list ──────────────────────────────────────
    delta_radius_list = np.array([
                                    CALC.OrbitLimits(s_cm=s * u.m).delta_radius()
                                    for s in s_cm_list
                                ])
    s_cm_moon = body.s_cm
    delta_radius_moon = body.delta_radius()


    if version == 'deltaR':
        X = np.log10(delta_radius_list)
        Y = np.zeros(X.shape)

        DOMAIN_W_SCALE = 1.5
        DOMAIN_H_SCALE = 1.5

        grid_hex_rc = cg.fn2grid(X, Y,
                                 DOMAIN_W_SCALE=DOMAIN_W_SCALE, DOMAIN_H_SCALE=DOMAIN_H_SCALE,
                                 PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                 PIVOT_ROW_X=np.log10(delta_radius_moon), PIVOT_COL_Y=0,
                                 detail_info=detail_info, square=False, return_DOMAIN = False
                                        )
    elif version == 'distance':
        X = np.log10(s_cm_list)
        Y = np.zeros(X.shape)

        DOMAIN_W_SCALE = 1.5
        DOMAIN_H_SCALE = 1.5

        grid_hex_rc = cg.fn2grid(X, Y,
                                 DOMAIN_W_SCALE=DOMAIN_W_SCALE, DOMAIN_H_SCALE=DOMAIN_H_SCALE,
                                 PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                 PIVOT_ROW_X=np.log10(s_cm_moon), PIVOT_COL_Y=0,
                                 detail_info=detail_info, square=False, return_DOMAIN = False
                                        )
    return grid_hex_rc
head_left_col = 0
head_right_col = 0 
min_col_pivot = 0

# ── UPDATE ──────────────────────────────────────────────────────────────
def color_dict(dict_, hex_rc_arr ,hex_colors):
    dict_colored = {}
    for key in dict_.keys():
            
        part_RAW  = dict_.get(key)[0]
        part = list(set([pt for pt in part_RAW if pt in hex_rc_arr]))
        if key == 'head_Full':
            global head_left_col, head_right_col  
            head_left_col = min(c for r,c in part)
            head_right_col = max(c for r,c in part)
        if key == "shoulder" :
            global min_col_pivot
            min_col_pivot = min(c for r,c in part)+3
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
            dict_colored['DEFINED '+key] = [part,
                                       np.array([cgc.select_normal_color([True], c, np.ones(3)*sigma_color*sigmafactor)[0]
                                                  for c in stripe_target_colors[select_part]
                                                 ])]
            continue
   
        elif len(colors) == 1 or is_single_with_modifier:
            hex_colors[select_part] = cgc.select_normal_color(select_part, colors[0], np.ones(3)*sigma_color*sigmafactor) 
            dict_colored['DEFINED '+key] = [part,
                                       cgc.select_normal_color(select_part, colors[0], np.ones(3)*sigma_color*sigmafactor) ]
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
        dict_colored['DEFINED '+key] = [part,
                                       (alpha * hex_colors[select_part]) + ((1 - alpha) * old_colors[select_part])     ]
    return dict_colored

#------------------------------------------------------------------
PIVOT_loc = ((max(r for r,c in hex_rc_arr)+min(r for r,c in hex_rc_arr))//2, 
             (max(c for r,c in hex_rc_arr)+min(c for r,c in hex_rc_arr))//2)
             
dict_original_Riful = C_SCENE.draw_char(PIVOT_loc[0], PIVOT_loc[1], hex_rc_arr, 'Riful')
dict_colored_Riful = color_dict(dict_original_Riful, hex_rc_arr ,hex_colors)

dict_original_Cassandra = C_SCENE.draw_char(PIVOT_loc[0], PIVOT_loc[1], hex_rc_arr, 'Cassandra')
dict_colored_Cassandra = color_dict(dict_original_Cassandra, hex_rc_arr ,hex_colors)

    
    
grid_hex_rc_deltaR = draw_soln_functions('deltaR', other_info = PIVOT_loc )
grid_hex_rc_distance = draw_soln_functions('distance', other_info = PIVOT_loc )

bound_loc_min = sorted(grid_hex_rc_distance)[0]
bound_loc_max = sorted(grid_hex_rc_distance)[-1]

HEAD_PIVOT = (PIVOT_loc[0]-5,PIVOT_loc[1])

roch_end_locs = [(max(r for r,c in hex_rc_arr)//4, bound_loc_min[1]), (max(r for r,c in hex_rc_arr)//4*3, bound_loc_min[1])]
hill_end_locs = [(max(r for r,c in hex_rc_arr)//4, bound_loc_max[1]), (max(r for r,c in hex_rc_arr)//4*3, bound_loc_max[1])]

roch_head_lines = [cgd.draw_connect_line(HEAD_PIVOT, roch_end_loc, detail_info) for roch_end_loc in roch_end_locs]
hill_head_lines = [cgd.draw_connect_line(HEAD_PIVOT, hill_end_loc, detail_info) for hill_end_loc in hill_end_locs]

head_lines = {}
for i, (rl, hl) in enumerate(zip(roch_head_lines, hill_head_lines)):
    head_lines[f'roch_{i}'] = rl
    head_lines[f'hill_{i}'] = hl

keys = list(head_lines.keys())
cum_lens = np.cumsum([len(head_lines[k]) for k in keys])

_FINISHED_HEADS_CACHE = {}

#------------------------------------------------------------------

Phase_deltaR_start = 5
n_frames_deltaR = len(grid_hex_rc_deltaR)*2
Phase_detlaR_end =Phase_deltaR_start+n_frames_deltaR

Phase_distance_start = Phase_detlaR_end+10
n_frames_distance = cum_lens[-1]
Phase_distance_end =Phase_distance_start+n_frames_distance
total_seconds = 18

print('head_right_col', head_right_col, 'head_left_col', head_left_col, 'min_col_pivot', min_col_pivot, )

total_frames = Phase_distance_end
print("total_frames", total_frames)

def update(snapshot):
    print(snapshot)
    current_hex_colors = background_hex_colors.copy()
    current_deltaR_snapshot =min(n_frames_deltaR-1,  max(0, snapshot-Phase_deltaR_start))
    current_distance_snapshot =min(n_frames_distance-1,  max(0, snapshot-Phase_distance_start))
    
    if snapshot<Phase_deltaR_start:
        current_dict_ = {'Riful': dict_original_Riful}
        
    if snapshot>=Phase_deltaR_start and snapshot<Phase_detlaR_end:
        #current_loc = grid_hex_rc_deltaR[min(current_deltaR_snapshot//2, len(grid_hex_rc_deltaR)-1)] if snapshot % 2 == 0 else PIVOT_loc
        
        if current_deltaR_snapshot % 2 == 0:
            current_loc = grid_hex_rc_deltaR[min(current_deltaR_snapshot//2, len(grid_hex_rc_deltaR)-1)]
            C_snapshot = current_loc[1]
            shifted_dict_colored = {}
            if C_snapshot<=PIVOT_loc[1]:
                magnitude_left = max(0, head_left_col - C_snapshot)
                print('head_left_col', head_left_col, 'C_snapshot', C_snapshot, ', magnitude_left', magnitude_left)


                for k, (part, colors) in dict_colored_Riful.items():
                    c_min = min(c for r, c in part)
                    hex_rc_set = set(map(tuple, hex_rc_arr))

                    new_part = [(r, c - max(0, magnitude_left - max(0, c - head_left_col)//2)) for r, c in part]

                    valid_new_part = [pt for pt in new_part if pt in hex_rc_set]
                    valid_new_colors = [col for pt, col in zip(new_part, colors) if pt in hex_rc_set]
                    shifted_dict_colored[k] = [valid_new_part, valid_new_colors]

            elif C_snapshot>=PIVOT_loc[1]:
                magnitude_right = abs(head_right_col - C_snapshot)
                steps = max(1, (head_right_col - min_col_pivot)//2)
                gap = -(-magnitude_right // steps)   # ceil division
                #new_part = [(r, c + max(0, magnitude_right - gap*(max(0, head_right_col - c)//2))) for r, c in part]
                print('head_right_col', head_right_col, 'C_snapshot', C_snapshot, ', magnitude_right', magnitude_right, 'gap', gap, )


                for k, (part, colors) in dict_colored_Riful.items():
                    c_max = max(c for r, c in part)
                    hex_rc_set = set(map(tuple, hex_rc_arr))

                    new_part = [(r, c + max(0, magnitude_right - gap*(max(0, head_right_col - c)//2))) for r, c in part]

                    valid_new_part = [pt for pt in new_part if pt in hex_rc_set]
                    valid_new_colors = [col for pt, col in zip(new_part, colors) if pt in hex_rc_set]
                    shifted_dict_colored[k] = [valid_new_part, valid_new_colors]

        else:
            shifted_dict_colored = dict_colored_Riful
        current_dict_ = {'Riful': shifted_dict_colored}
    
    if snapshot>=Phase_detlaR_end and snapshot<Phase_distance_start:
        current_dict_ = {'Cassandra': dict_colored_Cassandra}
    if snapshot>=Phase_distance_start and snapshot<Phase_distance_end:
        
 
        current_phase = np.searchsorted(cum_lens, current_distance_snapshot, side='right')
        key = keys[current_phase]
        head_line = head_lines[key]
        current_local_snapshot = current_distance_snapshot - (cum_lens[current_phase-1] if current_phase>0 else 0)
        current_head_loc = head_line[current_local_snapshot]

        if 'roch' in key:
            version = 'head Decapitate' if current_head_loc==head_line[-1] else 'head'
        if 'hill' in key:
            version = 'head flip Decapitate' if current_head_loc==head_line[-1] else 'head flip'

        global _FINISHED_HEADS_CACHE
        if current_head_loc==head_line[-1]:
            _FINISHED_HEADS_CACHE[key] = C_SCENE.draw_char(current_head_loc[0], current_head_loc[1], hex_rc_arr, version,
                                    other_info = HEAD_PIVOT)

        current_dict_ = {
                        'Cassandra': dict_colored_Cassandra,
                    **{f'head_{k}': v for k, v in _FINISHED_HEADS_CACHE.items()},
                    'head': C_SCENE.draw_char(current_head_loc[0], current_head_loc[1], hex_rc_arr, version, 
                                    other_info = HEAD_PIVOT)}
        
    for char, dict_ in current_dict_.items(): 
       
        for key in dict_.keys():
            part  = dict_.get(key)[0]
            
            if len(part)==0:
                continue
            select_part= cg.select_mask(part,hex_rc_arr)
            colors = dict_.get(key)[1] 

            m = re.search(r"sigmafactor\s*=\s*([\d.]+)", str(colors))
            sigmafactor = float(m.group(1)) if m else 1.

            m_alpha = re.search(r"alpha\s*=\s*([\d.]+)", str(colors))
            alpha = float(m_alpha.group(1)) if m_alpha else 1.
            old_colors = current_hex_colors.copy()

            is_single_with_modifier = len(colors) == 2 and isinstance(colors[1], str
                                                                     ) and ('sigmafactor' in colors[1] or 'alpha' in colors[1])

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
                    print('#FULLY DEFINED COLORS len(colors) = len(hex_rc_arr)')
                    print('sigmafactor', sigmafactor)
                    for idx in np.where(select_part)[0]:
                        current_hex_colors[idx] = cgc.select_normal_color([True], colors[idx], np.ones(3) * sigma_color*sigmafactor)[0]
                elif 'DEFINED' in key:
                    #print('#FULLY DEFINED COLORS DEFINED in key')
                    #print('sigmafactor', sigmafactor)
                    current_hex_colors[select_part] = np.array([cgc.select_normal_color([True], c, 
                                                                   np.ones(3) * sigma_color * sigmafactor)[0] for c in colors])
                elif 'COVER' in key:
                    print('#FULLY DEFINED COLORS COVER in key no sigma')
                    current_hex_colors[select_part] = colors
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
                        
                        if 'period' in sort_info:
                        
                            period_info= re.search(r"period\s*=\s*([\d.]+)", str(sort_info))
                            print(period_info)
                            period = int(period_info.group(1))
                        else:
                            period = None
                    
                        #print('mode', mode, 'pivot', pivot)

                        current_hex_colors = cgc.color_row_gradient(part, 
                                colors[0],colors[1],
                                hex_rc_arr, current_hex_colors, sort = 'row', sigma_color = sigma_color*sigmafactor, 
                                                            end_weight= 0.01, mode = mode, pivot=pivot , period = period)




            current_hex_colors[select_part] = (alpha * current_hex_colors[select_part]) + ((1 - alpha) * old_colors[select_part])   

            pc.set_facecolor(current_hex_colors)
    
    return (pc,)




FPS = (total_frames / (total_seconds * u.s))
time_gap = ((1 / FPS).to(u.ms)).value
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=time_gap, blit=False)
# ── SAVE ──────────────────────────────────────────────────────────────────
OUTPUT_FOLDER = 'RESULT'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, 'Claymore_animation.mp4')

print(f"Encoding {OUTPUT_FILE} ...")
writer = animation.FFMpegWriter(
    fps=float(FPS.value), codec='libvpx-vp9',
    extra_args=['-b:v', '0', '-crf', '33', '-deadline', 'good', '-cpu-used', '2'],
)
ani.save(OUTPUT_FILE, writer=writer, dpi=DPI)
print(f"Saved -> {OUTPUT_FILE}")
