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

screen_valid_region = []

    
def draw_bkgd(hex_rc_arr, version):
    
    
    microwave_region = cgd.draw_block((-1, (10, max(c for r,c in hex_rc_arr)+1)), max(r for r,c in hex_rc_arr))
    cell_phone = cgd.draw_block((max(r for r,c in hex_rc_arr)//2, 
                                 (2, min(c for r,c in microwave_region)-2)),max(r for r,c in hex_rc_arr)//2-12
                 )+cgd.draw_block((max(r for r,c in hex_rc_arr)//2, 
                                 (2, min(c for r,c in microwave_region)-2)),max(r for r,c in hex_rc_arr)//2+12
                 )
    shelf = cgd.draw_block((max(r for r,c in hex_rc_arr)//2, 
                                 (min(c for r,c in cell_phone)-2, min(c for r,c in microwave_region)+2)),
                           max(r for r,c in hex_rc_arr)//2-3
                 )+cgd.draw_block((max(r for r,c in hex_rc_arr)//2, 
                                 (min(c for r,c in cell_phone)-2, min(c for r,c in microwave_region)+2)),
                           max(r for r,c in hex_rc_arr)//2+3
                 )+cgd.draw_block((max(r for r,c in hex_rc_arr)//2, 
                                 (min(c for r,c in cell_phone if r==max(r for r,c in hex_rc_arr)//2)-1, 
                                  max(c for r,c in cell_phone if r==max(r for r,c in hex_rc_arr)//2)+1)),
                           max(r for r,c in cell_phone)+2
                 )
    cell_phone_screen = cgd.draw_block((min(r for r,c in cell_phone)+2, 
                                 (min(c for r,c in cell_phone if r==min(r for r,c in cell_phone)+2)+1, 
                                  max(c for r,c in cell_phone if r==min(r for r,c in cell_phone)+2)-1)),
                                       max(r for r,c in hex_rc_arr)//2-3
                 )+cgd.draw_block((min(r for r,c in cell_phone), 
                                 (min(c for r,c in cell_phone if r==min(r for r,c in cell_phone))+2, 
                                  max(c for r,c in cell_phone if r==min(r for r,c in cell_phone))-2)),
                                 min(r for r,c in cell_phone)
                 )
    button_region = cgd.draw_block((max(r for r,c in hex_rc_arr)//2, 
                                 (min(c for r,c in cell_phone if r==max(r for r,c in hex_rc_arr)//2+2)+1, 
                                  max(c for r,c in cell_phone if r==max(r for r,c in hex_rc_arr)//2+2)-1)),
                                   max(r for r,c in cell_phone)-2
                 )
    len_button = len(button_region)//4
    button_rdm = [button_region[i] for i in rng.choice(len(button_region), size=len_button, replace=False)]
    
    top_panel = [(r,c) for r,c in microwave_region if r<=6]
    led_screen = cgd.draw_block((1, (min(c for r,c in microwave_region)+3, max(c for r,c in hex_rc_arr)//3*2)), 
                                max(r for r,c in top_panel)-1)
    lighter_length = len(led_screen)//3
    led_screen_rdm = [led_screen[i] for i in rng.choice(len(led_screen), size=lighter_length, replace=False)]
    
    
    top_panel_buttons = cgd.draw_block((1, (max(c for r,c in led_screen)+3,max(c for r,c in led_screen)+6)),2
                        )+cgd.draw_block((4, (max(c for r,c in led_screen)+3,max(c for r,c in led_screen)+6)),5
                        )+cgd.draw_block((1, (max(c for r,c in led_screen)+8,max(c for r,c in led_screen)+11)),2
                        )+cgd.draw_block((4, (max(c for r,c in led_screen)+8,max(c for r,c in led_screen)+11)),5
                        )+cgd.draw_block((1, (max(c for r,c in led_screen)+18,max(c for r,c in led_screen)+21)),1
                        )
    on_off_button = cgd.draw_block((3, (max(c for r,c in led_screen)+20,max(c for r,c in led_screen)+21)),5
                        )
    right_panel= [(r,c) for r,c in microwave_region if r>max(rr for rr,cc in top_panel)+2 and 
                 c>=max(cc for rr,cc in microwave_region)-10]
    
    circle_knob_centers = [(max(r for r,c in right_panel)-6, 
                          min(c for r,c in right_panel if r==max(r for r,c in right_panel)-6)+4),
                           (max(r for r,c in right_panel)-16,
                                       min(c for r,c in right_panel if r==max(r for r,c in right_panel)-16)+4)
                          ]
    circle_knobs = []
    circle_knob_handles = []
    for circle_knob_center in circle_knob_centers:
        
        circle_knob = cg.hex_neighbours_n(circle_knob_center[0],circle_knob_center[1], n=3)
        circle_knob_handle = cgd.verticle_line(circle_knob_center[0], circle_knob_center[1], 
                                               min(r for r,c in circle_knob)+1, bend = 'left'
                             )+cgd.verticle_line(circle_knob_center[0], circle_knob_center[1], 
                                               min(r for r,c in circle_knob)+1, bend = 'right'
                             )+cgd.verticle_line(circle_knob_center[0], circle_knob_center[1], 
                                               max(r for r,c in circle_knob)-1, bend = 'left'
                             )+cgd.verticle_line(circle_knob_center[0], circle_knob_center[1], 
                                               max(r for r,c in circle_knob)-1, bend = 'right'
                             )
        circle_knobs+=circle_knob
        circle_knob_handles+=circle_knob_handle
        
    vertial_knob_start_row = min(r for r,c in right_panel)+2
    vertial_knob_end_row = min(r for r,c in right_panel)+8
    vertial_knob_cols = [min(c for r,c in right_panel if r==vertial_knob_start_row)+1, 
                        min(c for r,c in right_panel if r==vertial_knob_start_row)+3, 
                        min(c for r,c in right_panel if r==vertial_knob_start_row)+5, 
                        min(c for r,c in right_panel if r==vertial_knob_start_row)+7, ]
    vertical_knobs = []
    red_vertical_knobs, orange_vertical_knobs = [], []
    for vertial_knob_col in vertial_knob_cols:
        
        vertical_knob = cgd.verticle_line(vertial_knob_start_row, vertial_knob_col, vertial_knob_end_row, bend = 'left'
                       )
        vertical_knobs+=vertical_knob
        red_vertical_knobs+=[(r,c) for r,c in vertical_knob if r>vertial_knob_start_row+2 and r<vertial_knob_end_row-2]
        orange_vertical_knobs+=[(r,c) for r,c in vertical_knob if r>=vertial_knob_start_row+2 and r<=vertial_knob_end_row-2]
        
    black_right_led_panel =  [(r,c) for r,c in right_panel if r>vertial_knob_end_row+2 and r<min(rr for rr,cc in circle_knobs)-2 and
                 c>=min(vertial_knob_cols)]
    timer_length = len(black_right_led_panel)//3
    timer = [black_right_led_panel[i] for i in rng.choice(len(black_right_led_panel), size=timer_length, replace=False)]
    
    door_handle = cgd.draw_block((max(r for r,c in top_panel)+3, 
                                  (min(c for r,c in microwave_region)+3,min(c for r,c in right_panel)-3)),max(r for r,c in top_panel)+5
                        )
    black_frame = cgd.draw_block((max(r for r,c in door_handle)+2, 
                                  (min(c for r,c in microwave_region)+3,min(c for r,c in right_panel)-3)),
                                 max(r for r,c in microwave_region)-2
                        )
    global screen_valid_region
    screen = cgd.draw_block((min(r for r,c in black_frame)+2, 
                                  (min(c for r,c in black_frame)+3,max(c for r,c in black_frame)-3)),
                                 max(r for r,c in black_frame)-2
                        )
    screen_valid_region = screen
    if version == 'dark':
        screen_COLOR = [cgc.add_alpha([0.5, 0.5, 0.5], 0.4), 'sigmafactor=0.3']
    elif version == 'bright':
        screen_COLOR = [cgc.add_alpha([1,1,1], 0.3), 'sigmafactor=0.3']
    keys = ["shelf", "microwave_region","cell_phone", 
            
            "cell_phone_screen", "button_region", "button_rdm", 
            
            "top_panel", "right_panel", "black_right_led_panel", 
            "door_handle", "black_frame", "screen", 
            
            "led_screen","led_screen_rdm", "top_panel_buttons", "on_off_button", 
            "circle_knobs", "circle_knob_handles", "vertical_knobs", "orange_vertical_knobs", "red_vertical_knobs", "timer", 
           ]

    colors = [[[0.7, 0.7, 0.7], [0.4, 0.4, 0.4], 'col max'],[[0.7, 0.7, 0.7]],[[0.25, 0.25, 0.25]],
              
               [[0, 0, 0]],[[0.4, 0.4, 0.4], 'sigmafactor=2'],[[0.7, 0.7, 0.7], 'sigmafactor=0.5'],
              
              [[0, 0, 0]],[[0, 0, 0], [0.5, 0.5, 0.5]],[[0, 0, 0]],
              [[0.85, 0.85, 0.85]],[[0, 0, 0]],screen_COLOR,
                  
                  [cgc.hex_to_rgb("#fffbdb")],[cgc.hex_to_rgb("##ffb76d"), 'sigmafactor=2'],[[0.4, 0.4, 0.4]],[cgc.hex_to_rgb("##a20f0f")],
                  [[0, 0, 0]],[[0.3, 0.3, 0.3]],
                 [[0.6, 0.6, 0.6]],[cgc.hex_to_rgb("##ffbf1c")] ,[cgc.hex_to_rgb("#eb4426")] ,[cgc.hex_to_rgb("#fffab2"), 'sigmafactor=2'] ,
                  #[cgc.hex_to_rgb("##a20f0f"), cgc.hex_to_rgb("#250a48")],
                 [[1,0,0]]
                 ]
        
        
    local_vars = locals()
    return cgc.keep_top_color({k: [local_vars[k], c] for k, c in zip(keys, colors)})

def draw_char(head_center_row, head_center_col, hex_rc_arr, version):
    
    
    if version == 'kurisu':
        head_line = cgd.draw_slope_0p5_diagonal(head_center_row, head_center_col, head_center_row+6, 
                                            left_down=True , right_down=False, left_up=False, right_up=False
                )+cgd.draw_slope_0p5_diagonal(head_center_row, head_center_col, head_center_row-3, 
                                            left_down=False, right_down=False, left_up=False, right_up=True 
                )
        head_line = sorted(head_line)
        eye_region_line =cg.hex_neighbours_n(head_center_row,head_center_col, n=3, keep_origin =False , return_frontier=True)[-1]
        face = cg.hex_neighbours_n(head_center_row,head_center_col, n=6
                                  )+cg.hex_neighbours_n(head_line[-5][0],head_line[-5][1], n=5
                                  )
        eyes = cg.hex_neighbours_n(head_center_row+1,max(c for r,c in eye_region_line if r==head_center_row+1), n=1
                                  )+cg.hex_neighbours_n(min(r for r,c in eye_region_line)+1,
                                                        min(c for r,c in eye_region_line if r==min(r for r,c in eye_region_line)+1), n=1
                                  )
        mouth_loc = head_line[-4]
        mouth = cgd.horizontal_lines([(mouth_loc[0], (mouth_loc[1]-2, mouth_loc[1]))]
                   )+cgd.draw_slope_0p5_diagonal(mouth_loc[0], mouth_loc[1], mouth_loc[0]+2, 
                                                 left_down=False, right_down=True, left_up=False, right_up=False)
        hair_raw = [pt for pt in cg.hex_neighbours_n(head_line[0][0],head_line[0][1], n=8
                                  ) if pt  in cg.hex_neighbours_n(head_line[2][0],head_line[2][1], n=8
                                  ) and pt not in face]
        
        
        hair_center_locs = cgd.draw_slope_0p5_diagonal(min(r for r,c in face), 
                                                      max(c for r,c in face if r==min(r for r,c in face)) , min(r for r,c in face)+6, 
                                                 left_down=True, right_down=False , left_up=False, right_up=False)
        hair_center = []
        for hair_center_loc in hair_center_locs:
            if hair_center_loc[0]<=min(r for r,c in hair_center_locs)+1:
                n=2
            elif hair_center_loc[0]<max(r for r,c in hair_center_locs)-2:
                n=1
            else:
                n=0
            hair_center+=cg.hex_neighbours_n(hair_center_loc[0],hair_center_loc[1], n=n)
        hair_center=list(set(hair_center))    
        hair_left_locs = [(r,c) for (r,c) in hair_raw if (r,c) not in face+hair_center and c<max(cc for rr,cc in head_line)
                         and (r,c) in cg.hex_neighbours_n(head_center_row, head_center_col, n=7,
                                                          keep_origin =False , return_frontier=True)[-1]]
        hair_left = []
        for h, hair_left_loc in enumerate(hair_left_locs):
            hair_left+=cg.random_walks(hair_left_loc, 1, hex_rc_arr, 
                                                down_weight=1, left_weight=3, right_weight=0, up_weight=0, seed=h,
                                               max_steps=6)[0]
        hair_left =[pt for pt in list(set(hair_left)) if pt not in eyes+mouth+hair_center+hair_raw]
        
        hair_right = []
        hair_right_locs = [(r,c) for (r,c) in hair_raw if (r,c) not in face+hair_center and c>max(cc for rr,cc in head_line)
                         and (r,c) in cg.hex_neighbours_n(head_center_row, head_center_col, n=7,
                                                          keep_origin =False , return_frontier=True)[-1]]
        for h, hair_right_loc in enumerate(hair_right_locs):
            hair_right+=cg.random_walks(hair_right_loc, 1, hex_rc_arr, 
                                                down_weight=3, left_weight=0, right_weight=1, up_weight=0, seed=h,
                                               max_steps=6)[0]
        hair_right =[pt for pt in list(set(hair_right)) if pt not in eyes+mouth+hair_center+hair_raw]
        
        hair_left_right = hair_left+hair_right
        
        hair_full = hair_left_right+hair_center+hair_raw
        head_line_extra = cgd.draw_slope_0p5_diagonal(min(r for r,c in head_line), 
                                                      max(c for r,c in head_line if r==min(r for r,c in head_line)), 
                                                      min(r for r,c in head_line)-3, 
                                            left_down=False , right_down=False, left_up=False, right_up=True
                ) 
        hair_top = [pt for pt in cg.hex_neighbours_n(head_line_extra[0][0],head_line_extra[0][1], n=9
                                  ) if pt  in cg.hex_neighbours_n(head_line_extra[2][0],head_line_extra[2][1], n=9
                                  ) and pt not in face+hair_raw+hair_full]
        
        body_line = cgd.draw_slope_0p5_diagonal(max(r for r,c in head_line), 
                                  max(c for r,c in head_line if r==max(r for r,c in head_line)), max(r for r,c in head_line)+8, 
                                  left_down=True , right_down=False, left_up=False, right_up=False
                    )
        neck = [pt for pt in cg.hex_neighbours_n(body_line[0][0],body_line[0][1],n=6) if pt not in face+hair_full]
        collar_bias =[pt for pt in  cgd.horizontal_lines([(body_line[0][0], (body_line[0][1]-6, body_line[0][1]))]
                      )+cgd.draw_slope_0p5_diagonal(body_line[0][0], body_line[0][1], body_line[0][0]+6, 
                                  left_down=False, right_down=True, left_up=False, right_up=False
                    )+cgd.draw_slope_0p5_diagonal(body_line[0][0], min(c for r,c in neck if r==body_line[0][0]), 
                                                  min(r for r,c in neck ), left_down=False, right_down=False, left_up=False, right_up=True
                    )+cgd.draw_slope_0p5_diagonal(max(r for r,c in neck ), max(c for r,c in neck if r==max(r for r,c in neck )), 
                                                  body_line[0][0], left_down=False, right_down=False, left_up=False, right_up=True
                    )if pt not in face+hair_full]
        chest_region = cg.hex_neighbours_n(body_line[5][0],body_line[5][1],n=10)
        chest = [pt for pt in  chest_region
                 if pt in cg.hex_neighbours_n(body_line[3][0],body_line[3][1],n=10
                                                 ) and pt not in face+hair_full+neck]
        bottom= [pt for pt in   cg.hex_neighbours_n(body_line[7][0],body_line[7][1],n=9)
                 if pt not in face+hair_full+neck+chest]
        
        body_line_extra = cgd.draw_slope_0p5_diagonal(max(r for r,c in body_line), 
                                                      max(c for r,c in body_line if r==max(r for r,c in body_line)), 
                                                      max(r for r,c in body_line)+5, 
                                            left_down=True , right_down=False, left_up=False, right_up=False
                ) 
        leg = [pt for pt in  cg.hex_neighbours_n(body_line_extra[-1][0],body_line_extra[-1][1],n=7)
               if pt not in face+hair_full+neck+chest+bottom]
        
        neck_tie = cg.hex_neighbours_n(body_line[0][0],body_line[0][1],n=1)
        for loc in sorted(body_line):
            if loc[0]<max(r for r,c in body_line)-4:
                n=1
            else:
                n=2
            neck_tie+=  cg.hex_neighbours_n(loc[0],loc[1],n=n)  
        neck_tie = [pt for pt in list(set(neck_tie)) if pt not in face]
        
        left_sleeves_loc = (min(r for r,c in chest_region)+3, 
                           min(c for r,c in chest_region if r==min(r for r,c in chest_region)+3))
        
        right_sleeves_loc = (body_line[5][0]+3, max(c for r,c in chest_region if r==body_line[5][0]+3))
        
        right_sleeves = [pt for pt in cg.hex_neighbours_n(right_sleeves_loc[0],right_sleeves_loc[1], n=3)
                         if pt not in face+hair_full+neck+chest]

        left_sleeves = [pt for pt in cg.hex_neighbours_n(left_sleeves_loc[0],left_sleeves_loc[1], n=3)
                         if pt not in face+hair_full+neck+chest]
        sleeves = left_sleeves+right_sleeves

        
        left_outer_loc = (max(r for r,c in left_sleeves)-1, 
                           min(c for r,c in left_sleeves if r==max(r for r,c in left_sleeves)-1))
        right_outer_loc = (max(r for r,c in right_sleeves)-1, 
                           min(c for r,c in right_sleeves if r==max(r for r,c in right_sleeves)-1))
        
        right_outer_sleeves = [pt for pt in cg.hex_neighbours_n(right_outer_loc[0],right_outer_loc[1], n=5)
                         if pt not in face+hair_full+neck+chest+sleeves]
        left_outer_sleeves = [pt for pt in cg.hex_neighbours_n(left_outer_loc[0],left_outer_loc[1], n=5)
                         if pt not in face+hair_full+neck+chest+sleeves]
        outer_sleeves = right_outer_sleeves+left_outer_sleeves
        
        outer = [pt for pt in cg.hex_neighbours_n(body_line[5][0],body_line[5][1], n=12)
                         if pt not in face+hair_full+neck+chest+sleeves+outer_sleeves+bottom+leg]
        
        documents_loc = sorted(body_line_extra+body_line)[10]
        document=cg.hex_neighbours_n(documents_loc[0],documents_loc[1], n=5)
        
  
        right_hand_part1 = cgd.draw_trapezoid(documents_loc[0]-2, 
                                        min(c for r,c in document if r==documents_loc[0]-2), 
                                        min(c for r,c in document if r==documents_loc[0]-2)+4, 
                                        documents_loc[0], slope_left = '0.5', slope_right = '1.5', direction = 'lr',
                   )[-2]
        right_hand_part2 = cgd.draw_trapezoid(max(r for r,c in right_hand_part1), 
                                        min(c for r,c in right_hand_part1 if r==max(r for r,c in right_hand_part1)), 
                                        max(c for r,c in right_hand_part1 if r==max(r for r,c in right_hand_part1)), 
                                        max(r for r,c in right_hand_part1)+3, slope_left = '1.5', slope_right = '0.5', direction = 'rl',
                   )[-2]
        right_hand = right_hand_part1+right_hand_part2
        right_hand_sleeves = [pt for pt in cg.hex_neighbours_n(max(r for r,c in right_hand_part1)-1,
                                           min(c for r,c in right_hand_part1 if r==max(r for r,c in right_hand_part1)-1)-1, n=3)
                         if pt not in face+hair_full+right_hand]
        
        keys = [ "face","hair_raw", 
                
                "hair_top", "hair_center", "hair_left_right", 

               "eyes","mouth" , 
                
                "neck","collar_bias", "chest",  "neck_tie",
                
                "sleeves",  "bottom", "leg", "outer" , "outer_sleeves", 
                
                "document", "right_hand", "right_hand_sleeves", 
               ]

        colors = [[cgc.hex_to_rgb("#f8eecd"), 'sigmafactor=0.6'],  [cgc.hex_to_rgb("##b53b1a"), 'sigmafactor=2'], 
                  
                  [cgc.hex_to_rgb("##7c2e1a"), 'sigmafactor=2'], [cgc.hex_to_rgb("##b53b1a"), 'sigmafactor=2'], [cgc.hex_to_rgb("###7c2e1a"), 'sigmafactor=2'],
                  
                  [cgc.hex_to_rgb("##bedfdf"),cgc.hex_to_rgb("##6d7b9f"), [head_line[-4], 3, 3, 6, 'hex' ]], [cgc.hex_to_rgb("#f8c9a6")],
                  
             [[0.96, 0.96, 0.96]], [cgc.hex_to_rgb("#7f2fc5")],[[0.9, 0.9, 0.9]], [cgc.hex_to_rgb("#d30a04"), 'sigmafactor=2'],
              
                  [[0.9, 0.9, 0.9]],  [[0,0,0]],[[0.3, 0.3, 0.3]], [cgc.hex_to_rgb("#96845d")], [cgc.hex_to_rgb("#c1ae85")],
               
                  [cgc.hex_to_rgb("#daac47")],[cgc.hex_to_rgb("#f8eecd"), 'sigmafactor=0.6'],[cgc.hex_to_rgb("#96845d")],


                 ]


    if version == 'mayuri':
        head_line = cgd.draw_slope_0p5_diagonal(head_center_row, head_center_col, head_center_row+6, 
                                            left_down=False, right_down=True, left_up=False, right_up=False
                )+cgd.draw_slope_0p5_diagonal(head_center_row, head_center_col, head_center_row-3, 
                                            left_down=False, right_down=False, left_up=True, right_up=False
                )
        head_line = sorted(head_line)
        
        eye_region_line =cg.hex_neighbours_n(head_center_row,head_center_col, n=3, keep_origin =False , return_frontier=True)[-1]
    
        eyes = cg.hex_neighbours_n(head_center_row+1,min(c for r,c in eye_region_line if r==head_center_row+1), n=1
                                  )+cg.hex_neighbours_n(min(r for r,c in eye_region_line)+1,
                                                        max(c for r,c in eye_region_line if r==min(r for r,c in eye_region_line)+1), n=1
                                  )
        face = cg.hex_neighbours_n(head_center_row,head_center_col, n=6
                                  )+cg.hex_neighbours_n(head_line[-5][0],head_line[-5][1], n=5
                                  )
        mouth_loc = head_line[-2]
        mouth = cgd.horizontal_lines([(mouth_loc[0], (mouth_loc[1]-2, mouth_loc[1]))]
                   )+cgd.draw_slope_0p5_diagonal(mouth_loc[0], mouth_loc[1], mouth_loc[0]-2, 
                                                 left_down=True, right_down=True, left_up=False, right_up=True)
        hair_raw = [pt for pt in cg.hex_neighbours_n(head_line[0][0],head_line[0][1], n=8
                                  ) if pt  in cg.hex_neighbours_n(head_line[2][0],head_line[2][1], n=8
                                  )]
        hair_center_locs = [pt for pt in hair_raw if pt not in face and pt in cg.hex_neighbours_n(head_line[0][0],head_line[0][1], n=6
                                  )]

        hair_center_pieces = []
        for h, hair_center_loc in enumerate(hair_center_locs):
            hair_center_pieces+=cg.random_walks(hair_center_loc, 1, hex_rc_arr, 
                                                down_weight=4, left_weight=0, right_weight=2, up_weight=0, seed=h,
                                               max_steps=6)[0]
        hair_center_pieces = list(set(hair_center_pieces))
        hair_left = [(r,c) for (r,c) in hair_raw if (r,c) not in face+hair_center_locs and c<min(cc for rr,cc in head_line)]
        hair_left_pieces = []
        for h, hair_left_loc in enumerate(hair_left):
            hair_left_pieces+=cg.random_walks(hair_left_loc, 1, hex_rc_arr, 
                                                down_weight=3, left_weight=2, right_weight=0, up_weight=0, seed=len(hair_center_locs)+h,
                                               max_steps=8)[0]
        hair_left_pieces =[pt for pt in list(set(hair_left_pieces)) if pt not in face]

        hair_right = [(r,c) for (r,c) in hair_raw if (r,c) not in face+hair_center_locs and c>min(cc for rr,cc in head_line)]
        hair_right_pieces = []
        for h, hair_right_loc in enumerate(hair_right):
            hair_right_pieces+=cg.random_walks(hair_right_loc, 1, hex_rc_arr, 
                                                down_weight=2, left_weight=0, right_weight=3, up_weight=0,
                                              seed=len(hair_center_locs)+len(hair_left)+h,
                                               max_steps=8)[0]
        hair_right_pieces = [pt for pt in list(set(hair_right_pieces)) if pt not in face]

        hair_full = list(set(hair_center_pieces+hair_left_pieces+hair_right_pieces))
        hat_front = [pt for pt in  cg.hex_neighbours_n(head_line[0][0],head_line[0][1], n=10
                                  ) if pt not in cg.hex_neighbours_n(head_line[5][0],head_line[5][1], n=10
                                  )]

        hat_ribbon = [pt for pt in hat_front if pt  in cg.hex_neighbours_n(head_line[2][0],head_line[2][1], n=10
                                  )]
        hat_back = [pt for pt in  cg.hex_neighbours_n(head_line[0][0],head_line[0][1], n=10
                                  ) if pt not in cg.hex_neighbours_n(head_line[10][0],head_line[10][1], n=10
                                  )+face+hair_full]
        hat = hat_front+hat_back
        hat_center_region =cg.hex_neighbours_n(head_line[5][0],head_line[5][1], n=10) 
        hat_center_loc = (min(r for r,c in hat_center_region), min(c for r,c in hat_center_region if r==min(r for r,c in hat_center_region)))
        hat_frill_locs_right= cgd.horizontal_lines([(hat_center_loc[0], (hat_center_loc[1],hat_center_loc[1]+12 ))]
                        )[::3]
        hat_frill_locs_left =cgd.draw_slope_0p5_diagonal(hat_center_loc[0], hat_center_loc[1], hat_center_loc[0]+12, 
                                                 left_down=True, right_down=False, left_up=False, right_up=True)[::3]

        hat_frill = []
        for  hat_frill_loc in hat_frill_locs_right:
            hat_frill+=cg.hex_neighbours_n(hat_frill_loc[0],hat_frill_loc[1], n=1)

        for  hat_frill_loc in hat_frill_locs_left:
            hat_frill+=cg.hex_neighbours_n(hat_frill_loc[0],hat_frill_loc[1], n=1)

        body_line = cgd.draw_slope_0p5_diagonal(max(r for r,c in head_line), 
                                                max(c for r,c in head_line if r==max(r for r,c in head_line)), max(r for r,c in head_line)+6, 
                                                left_down=False, right_down=True, left_up=False, right_up=False
                    )
        neck = [pt for pt in cg.hex_neighbours_n(body_line[0][0],body_line[0][1],n=6) if pt not in 
                face]
        hair_full = [pt for pt in list(set(hair_center_pieces+hair_left_pieces+hair_right_pieces)) if pt not in 
                neck]
        neck_center_region =cg.hex_neighbours_n(body_line[0][0],body_line[0][1], n=6) 
        neck_center_loc = (max(r for r,c in neck_center_region), 
                           max(c for r,c in neck_center_region if r==max(r for r,c in neck_center_region)))
        neck_frill_locs_right= cgd.horizontal_lines([(neck_center_loc[0], (neck_center_loc[1]-6,neck_center_loc[1] ))] )[::3]
        neck_frill_locs_left =sorted(cgd.draw_slope_0p5_diagonal(neck_center_loc[0], neck_center_loc[1], neck_center_loc[0]-6, 
                                                 left_down=True, right_down=False, left_up=False, right_up=True))[::3]
        neck_frill = []
        for neck_frill_loc in neck_frill_locs_right:
            neck_frill+=cg.hex_neighbours_n(neck_frill_loc[0],neck_frill_loc[1], n=1)

        for  neck_frill_loc in neck_frill_locs_left:
            neck_frill+=cg.hex_neighbours_n(neck_frill_loc[0],neck_frill_loc[1], n=1)

        black_bias = [pt for pt in cg.hex_neighbours_n(body_line[0][0],body_line[0][1], n=7,
                                                       keep_origin =False , return_frontier=True
                                )[-1]+cg.hex_neighbours_n(body_line[0][0],body_line[0][1], n=8,
                                                       keep_origin =False , return_frontier=True)[-1]
                      if pt not in face+hair_full+hat+hat_frill+hair_raw]

        chest_region = cg.hex_neighbours_n(body_line[5][0],body_line[5][1],n=10)
        chest = [pt for pt in  chest_region
                 if pt in cg.hex_neighbours_n(body_line[3][0],body_line[3][1],n=10
                                                 ) and pt not in face+hair_full+hat+hat_frill+hair_raw+neck+black_bias+neck_frill]


        
        body_region_line = cg.hex_neighbours_n(body_line[5][0],body_line[5][1],n=10, 
                                               keep_origin =False , return_frontier=True)[-1]

        right_sleeves_loc = (min(r for r,c in chest_region), 
                           max(c for r,c in chest_region if r==min(r for r,c in chest_region)))
        left_sleeves_loc = (body_line[5][0], min(c for r,c in chest_region if r==body_line[5][0]))
        right_sleeves = [pt for pt in cg.hex_neighbours_n(right_sleeves_loc[0],right_sleeves_loc[1], n=3)
                         if pt not in face+hair_full+hat+hat_frill+hair_raw+neck+black_bias+neck_frill+chest]

        left_sleeves = [pt for pt in cg.hex_neighbours_n(left_sleeves_loc[0],left_sleeves_loc[1], n=3)
                         if pt not in face+hair_full+hat+hat_frill+hair_raw+neck+black_bias+neck_frill+chest]
        sleeves = left_sleeves+right_sleeves

        right_arm_locs = sorted(cgd.draw_slope_0p5_diagonal(right_sleeves_loc[0], right_sleeves_loc[1]+1, max(r for r,c in right_sleeves)+3, 
                                                 left_down=False, right_down=True, left_up=False, right_up=True))
        right_arm = []
        for right_arm_loc in right_arm_locs:
            right_arm+=cg.hex_neighbours_n(right_arm_loc[0],right_arm_loc[1], n=1)
        right_arm = [pt for pt in list(set(right_arm)) if pt not in 
                     face+hair_full+hat+hat_frill+hair_raw+neck+black_bias+neck_frill+chest+sleeves]

        bag_strap =[pt for pt in cgd.draw_slope_0p5_diagonal(right_sleeves_loc[0], right_sleeves_loc[1], max(r for r,c in right_sleeves), 
                                                 left_down=False, right_down=True, left_up=False, right_up=True
                   )+cgd.draw_slope_0p5_diagonal(right_sleeves_loc[0], right_sleeves_loc[1], min(r for r,c in right_sleeves), 
                                                 left_down=False, right_down=True, left_up=True, right_up=False
                   )+cgd.draw_slope_0p5_diagonal(right_sleeves_loc[0], right_sleeves_loc[1]+1, max(r for r,c in right_sleeves)+1, 
                                                 left_down=False, right_down=True, left_up=False, right_up=True
                   )+cgd.draw_slope_0p5_diagonal(right_sleeves_loc[0], right_sleeves_loc[1]+1, min(r for r,c in right_sleeves)+1, 
                                                 left_down=False, right_down=True, left_up=True, right_up=False
                   )if pt not in 
                     face+hair_full+hat+hat_frill+hair_raw+neck]
        bag_inside_locs = cgd.draw_slope_1p5_diagonal(max(r for r,c in bag_strap), 
                                              max(c for r,c in bag_strap if r==max(r for r,c in bag_strap)),
                                              max(r for r,c in bag_strap)+3, 
                                                 left_down=False, right_down=True, left_up=False, right_up=True
                   )
        bag_locs = cgd.draw_slope_1p5_diagonal(max(r for r,c in bag_strap), 
                                              max(c for r,c in bag_strap if r==max(r for r,c in bag_strap)),
                                              max(r for r,c in bag_strap)+3, 
                                                 left_down=False, right_down=True, left_up=False, right_up=True
                   )
        bag_inside = []
        bag = []
        for bag_inside_loc in bag_inside_locs:
            bag_inside+=cg.hex_neighbours_n(bag_inside_loc[0],bag_inside_loc[1], n=1)
        bag_inside = [pt for pt in list(set(bag_inside)) if pt not in chest+sleeves+bag_strap]

        for bag_loc in bag_locs:
            bag+=cg.hex_neighbours_n(bag_loc[0]+1,bag_loc[1], n=2)
        bag = [pt for pt in list(set(bag)) if pt not in chest+sleeves+bag_inside+bag_strap]

        right_hand_locs = cgd.horizontal_lines([(max(r for r,c in bag_strap), 
                                                 (max(c for r,c in bag_strap if r==max(r for r,c in bag_strap))-1, 
                                                 max(c for r,c in bag_strap if r==max(r for r,c in bag_strap))+3))])
        right_hand_part1 = cgd.draw_trapezoid(max(r for r,c in bag_strap)-1, 
                                        max(c for r,c in bag_strap if r==max(r for r,c in bag_strap)-1)+2, 
                                        max(c for r,c in bag_strap if r==max(r for r,c in bag_strap)-1)+4, 
                                        max(r for r,c in bag_strap)+1, slope_left = '1.5', slope_right = '0.5', direction = 'lr',
                   )[-2]
        right_hand_part2 = cgd.draw_trapezoid(max(r for r,c in right_hand_part1), 
                                        min(c for r,c in right_hand_part1 if r==max(r for r,c in right_hand_part1))-1, 
                                        max(c for r,c in right_hand_part1 if r==max(r for r,c in right_hand_part1)), 
                                        max(r for r,c in right_hand_part1)+3, slope_left = '0.5', slope_right = '1.5', direction = 'rl',
                   )[-2]
        right_hand = right_hand_part1+right_hand_part2
        keys = [  "neck",  "face","hair_full",

               "hat", "hat_ribbon", "hat_frill", 

               "eyes","mouth", 
              "neck_frill", "black_bias", "chest", 
               "sleeves", "right_arm", 

               "bag_strap", "bag_inside","bag", 

               "right_hand", 

               ]

        colors = [[cgc.hex_to_rgb("##d4ccb3")], [cgc.hex_to_rgb("#f8eecd"), 'sigmafactor=0.6'], [[0,0,0]],

                  [cgc.hex_to_rgb("#c0e1ed")],[cgc.hex_to_rgb("##e7f4f8")], [cgc.hex_to_rgb("#a7d7e8"), 'sigmafactor=2'],

                  [cgc.hex_to_rgb("#c9dfbe"),cgc.hex_to_rgb("#6d9f92"), [head_line[-4], 3, 3, 6, 'hex' ]], [cgc.hex_to_rgb("#f8c9a6")],

                   [cgc.hex_to_rgb("#ffe7f3")],[cgc.hex_to_rgb("#0f2b62")],  [cgc.hex_to_rgb("#c0e1ed")],
                  [cgc.hex_to_rgb("#b2dbea")], [cgc.hex_to_rgb("#f8eecd")],

                  [cgc.hex_to_rgb("##fea1d0"), 'sigmafactor=2'],[cgc.hex_to_rgb("#98637e")], [cgc.hex_to_rgb("##ce7fa7")],

                  [cgc.hex_to_rgb("#f8eecd"), 'sigmafactor=0.6'], [[1,0,0]],
                 [[0,0,0]], [[0,0,0]], [[0,0,0]],

                 ]


    local_vars = locals()
    return cgc.keep_top_color({k: [local_vars[k], c] for k, c in zip(keys, colors)})


hex_colors = cgc.color_row_gradient([(r,c) for r,c in hex_rc_arr if c<12], 
                           cgc.hex_to_rgb("#5b8676"),cgc.hex_to_rgb("#3d605d"),
                            hex_rc_arr, hex_colors, sort = 'row', sigma_color = sigma_color,                                                       end_weight= 0.01, mode = 'linear', pivot=None )
select_screen_valid_region = cg.select_mask([(r,c) for r,c in hex_rc_arr if c>=12],hex_rc_arr)
hex_colors[select_screen_valid_region] = [0.5, 0.5, 0.5]

mayuri_pivot = ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2+10, 
              (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2-15)

kurisu_pivot =        ((max(r for r, c in hex_rc_arr)+min(r for r, c in hex_rc_arr) )// 2+4, 
              (max(c for r, c in hex_rc_arr)+min(c for r, c in hex_rc_arr) )// 2+20)
char_dict_ = {

    'mayuri': draw_char(mayuri_pivot[0], mayuri_pivot[1], hex_rc_arr, 'mayuri'),
   'kristina': draw_char(kurisu_pivot[0], kurisu_pivot[1], hex_rc_arr, 'kurisu'),
        'microwave': draw_bkgd(hex_rc_arr, 'bright', ),
}

for char, dict_ in char_dict_.items(): 
        
    for key in dict_.keys():
        part_RAW  = dict_.get(key)[0]
        part = [pt for pt in part_RAW if pt in hex_rc_arr]
        
        if char != 'microwave':
            part = [pt for pt in part if pt in screen_valid_region]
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
OUTPUT_FILE   = os.path.join(OUTPUT_FOLDER, 'SteinsGate_scene.'+DOC)

plt.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches='tight')
print('saved')