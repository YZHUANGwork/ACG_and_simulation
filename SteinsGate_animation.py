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
import SteinsGate_scene_plot as G_SCENE
import SOLN_WavePacket as SOLN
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


hex_colors = cgc.color_row_gradient([(r,c) for r,c in hex_rc_arr if c<12], 
                           cgc.hex_to_rgb("#5b8676"),cgc.hex_to_rgb("#3d605d"),
                            hex_rc_arr, hex_colors, sort = 'row', sigma_color = sigma_color,                                                       end_weight= 0.01, mode = 'linear', pivot=None )
select_screen_valid_region = cg.select_mask([(r,c) for r,c in hex_rc_arr if c>=12],hex_rc_arr)
hex_colors[select_screen_valid_region] = [0.5, 0.5, 0.5]


background_hex_colors = hex_colors.copy()

#----------soln------------------------------------------

def draw_soln_functions(version, other_info ):
    if version == 'wave packet propagating':
        [PIVOT_loc, N_FRAMES ]= other_info
        wave_packet = SOLN.WavePacket(x=np.linspace(-10, 100, 1000) * u.nm,
                             x0=0 * u.nm, sigma_x=1.5 * u.nm, k0=10 * u.rad / u.nm)
        x_input = wave_packet.x.to_value(SOLN.len_UNIT)
        t_frames = np.linspace(0, 80, N_FRAMES) * u.fs
        
        grid_hex_rc = []
        for t in t_frames:
            grid_hex_rc_t = cg.fn2grid( x_input, wave_packet.solve(t=t).real,
                                        DOMAIN_W_SCALE=1.3, DOMAIN_H_SCALE=3,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=x_input.mean(), PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, return_DOMAIN = False
                                    )
            grid_hex_rc.append(list(set(grid_hex_rc_t)))
        return grid_hex_rc
    if version == 'wave packet position':
        [PIVOT_loc, N_FRAMES ]= other_info
        sigma_list = np.geomspace(0.3, 6.0, N_FRAMES) * u.nm
        x_input = np.linspace(-40, 40, 1000) * u.nm
        
        wave_packet_boundary = SOLN.WavePacket(x=x_input, x0=0 * u.nm, sigma_x=sigma_list[0], k0=10 * u.rad / u.nm)
            
        _, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H = cg.fn2grid( x_input.value, wave_packet_boundary.psi0().real,
                                        DOMAIN_W_SCALE=1.3, DOMAIN_H_SCALE=1.2,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=x_input.value.mean(), PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, return_DOMAIN = True
                                    )
        grid_hex_rc = []
        for sigma in sigma_list:
            wave_packet = SOLN.WavePacket(x=x_input, x0=0 * u.nm, sigma_x=sigma, k0=10 * u.rad / u.nm)
            
            
            grid_hex_rc_sigmax = cg.fn2grid( x_input.value, wave_packet.psi0().real,
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=x_input.value.mean(), PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H)
                                    )
            grid_hex_rc.append(list(set(grid_hex_rc_sigmax))) 
        return grid_hex_rc
    if version == 'momentum space':
        [PIVOT_loc, N_FRAMES ]= other_info
        sigma_list = np.geomspace(0.3, 6.0, N_FRAMES) * u.nm
        x_input = np.linspace(-40, 40, 1000) * u.nm
        wave_packet_boundary = SOLN.WavePacket(x=x_input, x0=0 * u.nm, sigma_x=sigma_list[-1], k0=10 * u.rad / u.nm)
        psi0 = wave_packet_boundary.psi0()
        k_grid, phi0 = wave_packet_boundary.fourier_transform(psi=psi0)    
        _, DOMAIN_W, DOMAIN_H, CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H = cg.fn2grid( k_grid.value, np.abs(phi0.real),
                                        DOMAIN_W_SCALE=0.1, DOMAIN_H_SCALE=1.6,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=10, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, return_DOMAIN = True
                                    )
        
        k_pm_v = None
        grid_hex_rc = []
        for sigma in sigma_list:
            wave_packet = SOLN.WavePacket(x=x_input, x0=0 * u.nm, sigma_x=sigma, k0=10 * u.rad / u.nm)
            
            k_grid, phi0 = wave_packet.fourier_transform(psi=wave_packet.psi0())
            grid_hex_rc_sigmax = cg.fn2grid( k_grid.value, np.abs(phi0.real),
                                        DOMAIN_W_SCALE=DOMAIN_W, DOMAIN_H_SCALE=DOMAIN_H,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=10, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False, input_PHYSICAL_size = (CANVAS_PHYSICAL_W, CANVAS_PHYSICAL_H)
                                    )
            grid_hex_rc.append(list(set(grid_hex_rc_sigmax))) 
        return grid_hex_rc
    if '2d' in version:
        [PIVOT_loc, N_FRAMES]= other_info
        x_input = np.linspace(-20, 20,800) * u.nm
        y_input = np.linspace(-20, 20,800) * u.nm
        sigma_list = np.geomspace(1, 6.0, N_FRAMES) * u.nm
        
        probs =[]
        if 'position' in version:

            X_grid, Y_grid = np.meshgrid(x_input.value, y_input.value, indexing='ij')
            X_flat, Y_flat = X_grid.ravel(), Y_grid.ravel()
            grid_hex_rc_sigmax = cg.fn2grid( X_flat, Y_flat,
                                        DOMAIN_W_SCALE=0.5, DOMAIN_H_SCALE=0.5,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=0, PIVOT_COL_Y=0,
                                        detail_info=detail_info, square=False
                                    )


            for sigma in sigma_list:
                wave_packet_2d = SOLN.WavePacket2D(x=x_input, y=y_input, x0=0 * u.nm, y0=0 * u.nm,
                             sigma_x=sigma, sigma_y=sigma,
                             k0x=10 * u.rad / u.nm, k0y=10 * u.rad / u.nm)
                prob = np.abs(wave_packet_2d.psi0()) ** 2   # shape (200, 200)


                probs.append(prob.ravel())        
            return grid_hex_rc_sigmax, np.array(probs) 
    
        if 'momentum' in version:
            for sigma in sigma_list:
                wave_packet_2d = SOLN.WavePacket2D(x=x_input, y=y_input, x0=0 * u.nm, y0=0 * u.nm,
                             sigma_x=sigma, sigma_y=sigma,
                             k0x=10 * u.rad / u.nm, k0y=10 * u.rad / u.nm)
                kx_grid, ky_grid, phi2d = wave_packet_2d.fourier_transform()
                prob_k2d = np.abs(phi2d) ** 2     
                probs.append(prob_k2d.ravel())   


            X_grid, Y_grid = np.meshgrid(kx_grid.value, ky_grid.value, indexing='ij')
            X_flat, Y_flat = X_grid.ravel(), Y_grid.ravel()

            grid_hex_rc = cg.fn2grid( X_flat, Y_flat,
                                        DOMAIN_W_SCALE=0.3, DOMAIN_H_SCALE=0.3,
                                        PIVOT_ROW=PIVOT_loc[0], PIVOT_COL=PIVOT_loc[1],
                                        PIVOT_ROW_X=10, PIVOT_COL_Y=10,
                                        detail_info=detail_info, square=False
                                    )
            return grid_hex_rc, np.array(probs) 
    
# ── UPDATE ──────────────────────────────────────────────────────────────
N_FRAMES = 100


grid_hex_rc_moving  = draw_soln_functions('wave packet propagating', 
                                   other_info= [(int(np.mean([r for r,c in G_SCENE.screen_valid_region]))+5, 
                                              int(np.mean([c for r,c in G_SCENE.screen_valid_region]))), N_FRAMES] )

grid_hex_rc_x  = draw_soln_functions('wave packet position', 
                                   other_info= [(int(np.mean([r for r,c in G_SCENE.screen_valid_region])), 
                                              int(np.mean([c for r,c in G_SCENE.screen_valid_region]))), N_FRAMES] )
                                              
grid_hex_rc_p  = draw_soln_functions('momentum space', 
                                   other_info= [(max(r for r,c in G_SCENE.screen_valid_region), 
                                              int(np.mean([c for r,c in G_SCENE.screen_valid_region]))), N_FRAMES] )

grid_hex_rc_x_2d, RESULT_x = draw_soln_functions('2d position', 
                                   other_info= [(int(np.mean([r for r,c in G_SCENE.screen_valid_region])), 
                                              int(np.mean([c for r,c in G_SCENE.screen_valid_region]))), N_FRAMES] )
_, avg_val0_x = cg.average_to_hex(grid_hex_rc_x_2d, hex_rc_arr, RESULT_x[0])

grid_hex_rc_p_2d, RESULT_p = draw_soln_functions('2d momentum', 
                                   other_info= [(int(np.mean([r for r,c in G_SCENE.screen_valid_region])), 
                                              int(np.mean([c for r,c in G_SCENE.screen_valid_region]))), N_FRAMES] )
_, avg_val0_p = cg.average_to_hex(grid_hex_rc_p_2d, hex_rc_arr, RESULT_p[-1])


total_seconds = 18

Phase_moving_start = 5
Phase_moving_end = Phase_moving_start+N_FRAMES

Phase_xp_start = Phase_moving_end+5
Phase_xp_end = Phase_xp_start+N_FRAMES

Phase_2D_start = Phase_xp_end+20
Phase_2D_end = Phase_2D_start+N_FRAMES

total_frames = Phase_2D_end+20

print("total_frames", total_frames)

def update(snapshot):
    current_hex_colors = background_hex_colors.copy()
    current_alpha_x = np.full(len(hex_rc_arr), None)
    current_alpha_p = np.full(len(hex_rc_arr), None)
    
    current_xp_snapshot = min(max(0, snapshot-Phase_xp_start), N_FRAMES-1)
    current_moving_snapshot = min(max(0, snapshot-Phase_moving_start), N_FRAMES-1)
    
    current_2D_snapshot = min(max(0, snapshot-Phase_2D_start), N_FRAMES-1)
    
    
    
    version = 'dark' if (snapshot // 4) % 2 == 0 else 'bright'
    current_dict = {
                    'microwave': G_SCENE.draw_bkgd(hex_rc_arr,version ),}
    
    if snapshot >Phase_moving_start and snapshot <=Phase_moving_end:
        current_grid_hex_rc_move = [pt for pt in grid_hex_rc_moving[current_moving_snapshot] if pt in G_SCENE.screen_valid_region]      
        
        select_grid_move  = cg.select_mask(current_grid_hex_rc_move,hex_rc_arr)
        
        current_hex_colors[select_grid_move] = cgc.select_normal_color(select_grid_move, 
                                                                       cgc.hex_to_rgb("#ebff00"), np.ones(3)*sigma_color*5) 
    
    if snapshot >Phase_xp_start and snapshot <=Phase_xp_end:
        current_grid_hex_rc_x = [pt for pt in grid_hex_rc_x[current_xp_snapshot]if pt in G_SCENE.screen_valid_region]
        current_grid_hex_rc_p = [pt for pt in grid_hex_rc_p[current_xp_snapshot]if pt in G_SCENE.screen_valid_region]

        select_grid_x = cg.select_mask(current_grid_hex_rc_x,hex_rc_arr)
        current_hex_colors[select_grid_x] = cgc.select_normal_color(select_grid_x, cgc.hex_to_rgb("#9fff34"), np.ones(3)*sigma_color*5) 

        select_grid_p = cg.select_mask(current_grid_hex_rc_p,hex_rc_arr)
        current_hex_colors[select_grid_p] = cgc.select_normal_color(select_grid_p, cgc.hex_to_rgb("##ff6434"), np.ones(3)*sigma_color*5) 
    
    if snapshot >Phase_xp_end:
        print('current_2D_snapshot', current_2D_snapshot)
        hex_positions_x, avg_val_x = cg.average_to_hex(grid_hex_rc_x_2d, hex_rc_arr, RESULT_x[current_2D_snapshot])
        ratio_x = avg_val_x / avg_val0_x
        current_alpha_x = np.ones(len(hex_rc_arr))
        current_alpha_x[hex_positions_x] =np.exp(-3*np.abs(ratio_x - 1.0))

        hex_positions_p, avg_val_p = cg.average_to_hex(grid_hex_rc_p_2d, hex_rc_arr, RESULT_p[current_2D_snapshot])
        ratio_p = avg_val_p / avg_val0_p
        current_alpha_p = np.ones(len(hex_rc_arr))
        current_alpha_p[hex_positions_p] =np.exp(-3*np.abs(ratio_p - 1.0))

        current_dict = { 
                    'mayuri': G_SCENE.draw_char((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) 
                                                 )// 2+10,
                                                 (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2,hex_rc_arr, 'mayuri'),
                    'kurisu': G_SCENE.draw_char((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) 
                                                 )// 2+4,
                                                 (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2+5,hex_rc_arr, 'kurisu'),
                    
                        'microwave': G_SCENE.draw_bkgd(hex_rc_arr,version ),
                        }
        
    
    
    
    for char, dict_ in current_dict.items(): 
        for key in dict_.keys():
            part_RAW  = dict_.get(key)[0]
            part = [pt for pt in part_RAW if pt in hex_rc_arr]

            if char != 'microwave':
                part = [pt for pt in part if pt in G_SCENE.screen_valid_region]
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
                stripe_sort = 'row' if 'row' in colors[-1] else 'col'
                stripe_target_colors = cgc.color_stripe(hex_rc_arr, STRIPE_WIDTH=1,
                                                        STRIPE_PALETTE=[colors[0], colors[1]], sort=stripe_sort)
                current_hex_colors[select_part] = np.array([cgc.select_normal_color([True], c, np.ones(3)*sigma_color*sigmafactor)[0]
                                                      for c in stripe_target_colors[select_part]
                                                     ])
                pc.set_facecolor(current_hex_colors)
                continue
            if len(colors) == 1 or is_single_with_modifier:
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
                        print('mode', mode)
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

                        
                        current_hex_colors = cgc.color_row_gradient(part, 
                                colors[0],colors[1],
                                hex_rc_arr, current_hex_colors, sort = 'row', sigma_color = sigma_color*sigmafactor, 
                                                            end_weight= 0.01, mode = mode, pivot=pivot )

            if char == 'mayuri' and (current_alpha_x != None).all():

                current_alpha = current_alpha_x
                current_alpha_part = current_alpha[select_part][:, None]
                
                current_hex_colors[select_part] = (current_alpha_part * current_hex_colors[select_part]
                                                  ) + ((1 - current_alpha_part) * old_colors.copy()[select_part])
                
            elif char == 'kurisu' and (current_alpha_p != None).all():

                current_alpha = current_alpha_p
                current_alpha_part = current_alpha[select_part][:, None]
                
                current_hex_colors[select_part] = (current_alpha_part * current_hex_colors[select_part]
                                                  ) + ((1 - current_alpha_part) * old_colors.copy()[select_part])
                
            else:
                current_hex_colors[select_part] = (alpha * current_hex_colors[select_part]) + ((1 - alpha) * old_colors[select_part])  
            pc.set_facecolor(current_hex_colors)
        
    return (pc,)



FPS = (total_frames / (total_seconds * u.s))
time_gap = ((1 / FPS).to(u.ms)).value
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=time_gap, blit=False)
# ── SAVE ──────────────────────────────────────────────────────────────────
OUTPUT_FOLDER = 'RESULT'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, 'SteinsGate_animation.mp4')

print(f"Encoding {OUTPUT_FILE} ...")
writer = animation.FFMpegWriter(
    fps=float(FPS.value), codec='libvpx-vp9',
    extra_args=['-b:v', '0', '-crf', '33', '-deadline', 'good', '-cpu-used', '2'],
)
ani.save(OUTPUT_FILE, writer=writer, dpi=DPI)
print(f"Saved -> {OUTPUT_FILE}")
