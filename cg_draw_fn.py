import numpy as np
import matplotlib
import math
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.colors import LinearSegmentedColormap
import cg_plot_fn as cg
import itertools

rng = np.random.default_rng(42)


def draw_triangle(start_row, start_col,  end_row, slope_left = '0.5', slope_right = '0.5', direction = 'lr', 
                 bend_left = 'left', bend_right = 'right'):   
    left_LINE, right_LINE, start_LINE, end_LINE, entire_region, details = draw_trapezoid(start_row, start_col, start_col, end_row, 
                                                                                         slope_left = slope_left,
                                                                                        slope_right = slope_right,
                                                                                        direction = direction,
                                                                                        bend_left = bend_left,
                                                                                        bend_right = bend_right)
    [(start_row, start_col), (start_row, start_col), end_left_vertex,  end_right_vertex] = details
    
    return left_LINE, right_LINE, end_LINE, entire_region, [(start_row, start_col), end_left_vertex,  end_right_vertex]

def draw_trapezoid(start_row, start_left_col, start_right_col, end_row, slope_left = '0.5', slope_right = '0.5', direction = 'lr',
                  bend_left = 'left', bend_right = 'right', 
                   shift_gap_left = None, shift_amount_left = None, 
                  shift_gap_right = None, shift_amount_right = None, 
                  ):
    
    if direction == 'lr':
        left_line_dir = [True, False, False, False]
        right_line_dir = [False, True, False, False]
        if end_row<start_row:
            left_line_dir = [ False, False,True, False]
            right_line_dir = [False,  False, False,True]
    if direction == 'rl':
        left_line_dir = [False, True , False, False]
        right_line_dir = [True , False, False , False]
        if end_row<start_row:
            left_line_dir = [ False, False,False, True ]
            right_line_dir = [False,  False,True, False]
            
    elif direction == 'll':
        left_line_dir = [True, False, False, False]
        right_line_dir = [True, False, False, False]
        if end_row<start_row:
            left_line_dir = [ False, False,True, False]
            right_line_dir = [False,  False, True,False]
            
    elif direction == 'rr':
        left_line_dir = [False, True, False, False]
        right_line_dir = [False, True, False, False]
        if end_row<start_row:
            left_line_dir = [ False, False,False, True]
            right_line_dir = [False,  False, False,True]        
    if slope_left == '0.5':
        
        left_LINE  = draw_slope_0p5_diagonal(start_row, start_left_col, end_row, 
                                          left_down=left_line_dir[0], 
                                          right_down=left_line_dir[1], 
                                          left_up=left_line_dir[2], 
                                          right_up=left_line_dir[3])
    if slope_left == '0.5 shift':
        left_LINE  = draw_slope_0p5_diagonal_shift(start_row, start_left_col, end_row, shift_gap_left, shift_amount=shift_amount_left, 
                                                  left_down=left_line_dir[0], 
                                                  right_down=left_line_dir[1], 
                                                  left_up=left_line_dir[2], 
                                                  right_up=left_line_dir[3])

        
    if slope_left == '1.5':
        left_LINE  = draw_slope_1p5_diagonal(start_row, start_left_col, end_row, 
                                          left_down=left_line_dir[0], 
                                          right_down=left_line_dir[1], 
                                          left_up=left_line_dir[2], 
                                          right_up=left_line_dir[3])
    if slope_left == '1.5 shift':
        left_LINE  = draw_slope_1p5_diagonal_shift(start_row, start_left_col, end_row, shift_gap_left, shift_amount=shift_amount_left, 
                                                  left_down=left_line_dir[0], 
                                                  right_down=left_line_dir[1], 
                                                  left_up=left_line_dir[2], 
                                                  right_up=left_line_dir[3])

    if slope_left == '8/3':
        left_LINE  = draw_slope_8p3_diagonal(start_row, start_left_col, end_row, 
                                          left_down=left_line_dir[0], 
                                          right_down=left_line_dir[1], 
                                          left_up=left_line_dir[2], 
                                          right_up=left_line_dir[3])
    if slope_left == '8/3 shift':
        left_LINE  = draw_slope_8p3_diagonal(start_row, start_left_col, end_row, 
                                          left_down=left_line_dir[0], 
                                          right_down=left_line_dir[1], 
                                          left_up=left_line_dir[2], 
                                          right_up=left_line_dir[3], shift_amount=shift_amount_left)
        
         
    if slope_left == 'inf':
        #line_info = (start_row, (start_left_col, start_left_col)) 
        left_LINE  = verticle_line(start_row, start_left_col, end_row, bend  =bend_left)
        
    if slope_right == '0.5':
        right_LINE = draw_slope_0p5_diagonal(start_row, start_right_col, end_row, 
                                          left_down=right_line_dir[0], 
                                          right_down=right_line_dir[1] , 
                                          left_up=right_line_dir[2], 
                                          right_up=right_line_dir[3])
    if slope_right == '0.5 shift':
        right_LINE  = draw_slope_0p5_diagonal_shift(start_row, start_right_col, end_row, shift_gap_right, shift_amount=shift_amount_right, 
                                                  left_down=right_line_dir[0], 
                                                  right_down=right_line_dir[1] , 
                                                  left_up=right_line_dir[2], 
                                                  right_up=right_line_dir[3])

    if slope_right == '1.5':
        right_LINE = draw_slope_1p5_diagonal(start_row, start_right_col, end_row, 
                                          left_down=right_line_dir[0], 
                                          right_down=right_line_dir[1] , 
                                          left_up=right_line_dir[2], 
                                          right_up=right_line_dir[3])
    if slope_right == '1.5 shift':
        right_LINE  = draw_slope_1p5_diagonal_shift(start_row, start_right_col, end_row, shift_gap_right, shift_amount=shift_amount_right, 
                                                  left_down=right_line_dir[0], 
                                                  right_down=right_line_dir[1] , 
                                                  left_up=right_line_dir[2], 
                                                  right_up=right_line_dir[3])

    if slope_right == '8/3':
        right_LINE = draw_slope_8p3_diagonal(start_row, start_right_col, end_row, 
                                          left_down=right_line_dir[0], 
                                          right_down=right_line_dir[1] , 
                                          left_up=right_line_dir[2], 
                                          right_up=right_line_dir[3])
        
    if slope_right == '8/3 shift':
        right_LINE  = draw_slope_8p3_diagonal(start_row, start_right_col, end_row, 
                                          left_down=right_line_dir[0], 
                                          right_down=right_line_dir[1] , 
                                          left_up=right_line_dir[2], 
                                          right_up=right_line_dir[3], shift_amount=shift_amount_right)
         
        
        
    if slope_right == 'inf':
        #line_info = (start_row, (start_right_col, start_right_col)) 
        right_LINE  = verticle_line(start_row, start_right_col, end_row, bend  =bend_right)
        
    
    
    end_left_vertex  = (end_row, min(c for r, c in left_LINE if r ==end_row))                      
    end_right_vertex = (end_row, max(c for r, c in right_LINE if r ==end_row))    
    #print('end_left_vertex=',end_left_vertex, 'end_right_vertex = ',end_right_vertex)
    
    
    sorted_left_LINE  = sorted(left_LINE,  key=lambda x: x[0])
    sorted_right_LINE = sorted(right_LINE, key=lambda x: x[0])
    
    entire_region = horizontal_lines([( r1, (c1, c2)) 
                                            for (r1, c1), (r2, c2) in zip(sorted_left_LINE, sorted_right_LINE)])
    
    start_LINE = horizontal_lines([( start_row, (start_left_col, start_right_col)) ])
    end_LINE = horizontal_lines([( end_row, (end_left_vertex[1], end_right_vertex[1])) ])
    
    return left_LINE, right_LINE, start_LINE, end_LINE, entire_region, [(start_row, start_left_col), 
                                                                        (start_row, start_right_col),
                                                                        end_left_vertex, 
                                                                        end_right_vertex]


def horizontal_lines(lines_info):
    result = []
    for row, (col_1, col_2) in lines_info:
        col_start = min(col_1, col_2)
        col_end = max(col_1, col_2)
        result.extend((row, col) for col in range(col_start, col_end + 1))
    return result

def verticle_line(start_row, start_col, end_row, bend = 'left'):
    result = [(start_row, start_col)]
    step = 1 if end_row > start_row else -1
    for row in range(start_row, end_row, step):
        if bend == 'left':
            if start_row % 2 == 1:
                next_col = start_col
            else:
                next_col = start_col-1 if row % 2 == 0 else start_col
        elif bend == 'right':
            if start_row % 2 == 1:
                next_col = start_col + 1 if row % 2 == 1 else start_col
            else:
                next_col = start_col
        result.append((row + step, next_col))
    
    return result

            
def draw_block(line_info, end_row):
    """
    Generate a filled hexagonal block between two rows.

    Starting from a horizontal line of hexes, extends it row by row
    toward end_row, adjusting column bounds at each step to account
    for the hex grid's alternating row offset. Returns all hex
    coordinates covered by the block.

    Parameters
    ----------
    line_info : tuple (start_row, (col1, col2))
        The starting row and the inclusive column range of the first line.
    end_row : int
        The row to extend toward (exclusive). Can be above or below start_row.

    Returns
    -------
    Result of horizontal_lines() — all hex (row, col) coordinates in the block.
    """
    
    start_row, (orig_col1, orig_col2) = line_info
    result = [tuple(line_info)]
    step = 1 if end_row > start_row else -1
    for row in range(start_row, end_row, step):
        if start_row % 2 == 1:
            next_cols = (orig_col1+1, orig_col2) if row % 2 == 1 else (orig_col1, orig_col2)
        else:
            next_cols = (orig_col1, orig_col2-1) if row % 2 == 0 else (orig_col1, orig_col2)
        if next_cols[0] <= next_cols[1]:
            result.append((row + step, next_cols))
    return horizontal_lines(result)

def draw_slope_8p3_diagonal(start_row, start_col, end_row, left_down=True, right_down=True, left_up=True, right_up=True, shift_amount=1):
    
    step = 1 if end_row > start_row else -1
    shift = -shift_amount if (left_down or left_up) else shift_amount
    result = [(start_row, start_col)]
    
    for next_row in range(start_row + step, end_row + step, step):
        #print(draw_slope_1p5_diagonal(start_row, start_col, next_row, left_down, right_down, left_up, right_up))
        
        start_col = draw_slope_1p5_diagonal(start_row, start_col, next_row, left_down, right_down, left_up, right_up)[-1][1] + shift
        #print(start_col, start_row)
        start_row = next_row
        result.append((start_row, start_col))
        #print((start_row, start_col))
    
    return result
'''
def draw_slope_8p3_diagonal(start_row, start_col, end_row, left_down=True, right_down=True, left_up=True, right_up=True):
    
    step = 1 if end_row > start_row else -1
    shift = -1 if (left_down or left_up) else 1
    result = [(start_row, start_col)]
    
    for next_row in range(start_row + step, end_row + step, step):
        #print(draw_slope_1p5_diagonal(start_row, start_col, next_row, left_down, right_down, left_up, right_up))
        
        start_col = draw_slope_1p5_diagonal(start_row, start_col, next_row, left_down, right_down, left_up, right_up)[-1][1] + shift
        #print(start_col, start_row)
        start_row = next_row
        result.append((start_row, start_col))
        #print((start_row, start_col))
    
    return result
'''
def draw_slope_1p5_diagonal(start_row, start_col, end_row, left_down=True, right_down=True, left_up=True, right_up=True):
    slope = 1.5
    is_odd = start_row % 2 == 1
    result = [(start_row, start_col)]
    
    def left_col(diff):
        d = abs(diff)
        return math.floor(start_col - d*slope + 0.5) if is_odd else math.ceil(start_col - d*slope - 0.5)
    
    def right_col(diff):
        d = abs(diff)
        return math.floor(start_col + d*slope + 0.5) if is_odd else math.ceil(start_col + d*slope - 0.5)
    
    if end_row > start_row:
        step = 1
        if left_down:
            result += [(row, left_col(row - start_row)) for row in range(start_row + step, end_row + step, step)]
        if right_down:
            result += [(row, right_col(row - start_row)) for row in range(start_row + step, end_row + step, step)]
    
    if end_row < start_row:
        step = -1
        if left_up:
            result += [(row, left_col(row - start_row)) for row in range(start_row + step, end_row + step, step)]
        if right_up:
            result += [(row, right_col(row - start_row)) for row in range(start_row + step, end_row + step, step)]
    
    return result

def draw_slope_1p5_diagonal_shift(start_row, start_col, end_row, shift_gap, shift_amount=1, left_down=True, right_down=True, left_up=True, right_up=True):
    shift = -shift_amount if (left_down or left_up) else shift_amount
    line = draw_slope_1p5_diagonal(start_row, start_col, end_row, left_down, right_down, left_up, right_up)
    return [(row, col + shift * (abs(row - start_row) // shift_gap)) for row, col in line]

def draw_slope_0p5_diagonal_shift(start_row, start_col, end_row, shift_gap, shift_amount=1, left_down=True, right_down=True, left_up=True, right_up=True):
    shift = -shift_amount if (left_down or left_up) else shift_amount
    line = draw_slope_0p5_diagonal(start_row, start_col, end_row, left_down, right_down, left_up, right_up)
    return [(row, col + shift * (abs(row - start_row) // shift_gap)) for row, col in line]

def draw_slope_0p5_diagonal(start_row, start_col, end_row, left_down=True, right_down=True, left_up=True, right_up=True):
    is_odd = start_row % 2 == 1
    result = [(start_row, start_col)]
    for row in range(min(start_row, end_row), max(start_row, end_row) + 1):
        if row == start_row:
            continue
        rows_away = abs(row - start_row)
        if row > start_row:
            if left_down:  result.append((row, start_col - (math.floor(rows_away/2) if is_odd else math.ceil(rows_away/2))))
            if right_down: result.append((row, start_col + (math.ceil(rows_away/2) if is_odd else math.floor(rows_away/2))))
        if row < start_row:
            if left_up:    result.append((row, start_col - (math.floor(rows_away/2) if is_odd else math.ceil(rows_away/2))))
            if right_up:   result.append((row, start_col + (math.ceil(rows_away/2) if is_odd else math.floor(rows_away/2))))
    return result

def draw_connect_line(start_rc, end_rc, detail_info):
    """Ordered list of (row, col) hex cells from start_rc to end_rc, one
    cell per row as row steps from r1 to r2 (odd-row-shifted-right offset,
    same convention as hex_neighbours/hex_center_pixel).
    """
    IMG_W, IMG_H, HEX_R, dx_hex_center, dy_hex_center = detail_info

    x0, y0 = cg.hex_center_pixel(start_rc[0], start_rc[1], detail_info)
    x1, y1 = cg.hex_center_pixel(end_rc[0], end_rc[1], detail_info)

    dist_px = np.hypot(x1 - x0, y1 - y0)
    step = min(dx_hex_center, dy_hex_center) / 4.0
    n_samples = max(int(np.ceil(dist_px / step)), 1)

    t = np.linspace(0.0, 1.0, n_samples + 1)
    xs = x0 + t * (x1 - x0)
    ys = y0 + t * (y1 - y0)

    rows, cols = cg.pixel_to_nearest_hex(xs, ys, detail_info)
    line_rc = [rc for rc, _ in itertools.groupby(zip(rows.tolist(), cols.tolist()))]
    return line_rc


def draw_divide(center_row, center_col,region_rc_arr, n_divide=6, start = 0, input_minmax_row  = None):
    
    if input_minmax_row ==None:
        min_row = min(r for r,c in region_rc_arr)
        max_row = max(r for r,c in region_rc_arr)
    else:
        [min_row, max_row] = input_minmax_row
   
    divide_6angle_dict = {'0':horizontal_lines([(center_row, (center_col, max(c for r,c in region_rc_arr)))]),
                            '60':draw_slope_0p5_diagonal(center_row, center_col, min_row, 
                                         left_down=False, right_down=False, left_up=False, right_up=True),
                             '120':draw_slope_0p5_diagonal(center_row, center_col, min_row, 
                                     left_down=False, right_down=False, left_up=True, right_up=False),
                             '180':horizontal_lines([(center_row, (min(c for r,c in region_rc_arr), center_col))]),
                             '240':draw_slope_0p5_diagonal(center_row, center_col, max_row, 
                                     left_down=True, right_down=False, left_up=False, right_up=False),
                             '300':draw_slope_0p5_diagonal(center_row, center_col, max_row, 
                                         left_down=False, right_down=True, left_up=False, right_up=False)
                             
                            }
    if n_divide==6 and start == 0:
        divide_angle_dict = divide_6angle_dict
        
    elif n_divide==6 and start == 30:   
        divide_angle_dict = {
            '30': draw_slope_1p5_diagonal(center_row, center_col, min_row, 
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_1p5_diagonal(center_row, center_col+1, min_row, 
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_1p5_diagonal(center_row, center_col-1, min_row, 
                                             left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '90':verticle_line(center_row, center_col, min_row, bend = 'left'
                )+verticle_line(center_row, center_col, min_row, bend = 'right'
                ),
            '150':draw_slope_1p5_diagonal(center_row, center_col, min_row, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col+1, min_row, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col-1, min_row, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '210':draw_slope_1p5_diagonal(center_row, center_col, max_row, 
                                          left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col+1, max_row, 
                                          left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col-1, max_row, 
                                              left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '270':verticle_line(center_row, center_col, max_row, bend = 'left'
                )+verticle_line(center_row, center_col, max_row, bend = 'right'
                ),
            '330':draw_slope_1p5_diagonal(center_row, center_col, max_row, 
                                          left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col+1, max_row, 
                                          left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col-1, max_row, 
                                              left_down=False, right_down=True, left_up=False, right_up=False
                ),
        }
      
    elif n_divide==12 and start == 0:
        
        divide_12angle_dict = {
            '30': draw_slope_1p5_diagonal(center_row, center_col, min_row, 
                                             left_down=False, right_down=False, left_up=False, right_up=True
                 )+draw_slope_1p5_diagonal(center_row, center_col+1, min_row, 
                                                    left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '90': verticle_line(center_row, center_col, min_row, bend = 'left'
                )+verticle_line(center_row, center_col, min_row, bend = 'right'
                ),
            '150': draw_slope_1p5_diagonal(center_row, center_col, min_row, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                 )+draw_slope_1p5_diagonal(center_row, center_col-1, min_row, 
                                                    left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '210': draw_slope_1p5_diagonal(center_row, center_col, max_row, 
                                                left_down=True, right_down=False, left_up=False, right_up=False
                )+ draw_slope_1p5_diagonal(center_row, center_col-1, max_row, 
                                                    left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '270': verticle_line(center_row, center_col, max_row, bend = 'left'
                )+ verticle_line(center_row, center_col,  max_row, bend = 'right'
                ),
            '330': draw_slope_1p5_diagonal(center_row, center_col,  max_row, 
                                                left_down=False, right_down=True, left_up=False, right_up=False
                )+ draw_slope_1p5_diagonal(center_row, center_col+1, max_row, 
                                                    left_down=False, right_down=True, left_up=False, right_up=False
                ),
                                               }
        divide_angle_dict = {**divide_6angle_dict, **divide_12angle_dict}
    
    
    elif n_divide==18 and start ==0:    
    
        divide_18angle_dict = {
            '20': draw_slope_8p3_diagonal(center_row, center_col, min_row, 
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_8p3_diagonal(center_row, center_col+1, min_row, 
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_8p3_diagonal(center_row, center_col+2, min_row, 
                                             left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '40': draw_slope_1p5_diagonal_shift(center_row, center_col, min_row, 4, shift_amount=-2, 
                                                    left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '80':  draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 3, shift_amount=-1, 
                                                   left_down=False, right_down=False, left_up=False, right_up=True),
            '100': draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 3, shift_amount=-1, 
                                               left_down=False, right_down=False, left_up=True, right_up=False),
            '140': draw_slope_1p5_diagonal_shift(center_row, center_col, min_row, 4, shift_amount=-2, 
                                                    left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '160':draw_slope_8p3_diagonal(center_row, center_col, min_row, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+1, min_row, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+2, min_row, 
                                             left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '200':draw_slope_8p3_diagonal(center_row, center_col, max_row, 
                                         left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+1, max_row, 
                                         left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+2, max_row, 
                                             left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '220': draw_slope_1p5_diagonal_shift(center_row, center_col, max_row, 4, shift_amount=-2, 
                                                    left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '260': draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 3, shift_amount=-1, 
                                               left_down=True, right_down=False, left_up=False, right_up=False),
            '280': draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 3, shift_amount=-1, 
                                               left_down=False, right_down=True, left_up=False, right_up=False),
            '320': draw_slope_1p5_diagonal_shift(center_row, center_col, max_row, 4, shift_amount=-2, 
                                                    left_down=False, right_down=True, left_up=False, right_up=False
                ),
            '340':draw_slope_8p3_diagonal(center_row, center_col, max_row, 
                                         left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col-1, max_row, 
                                         left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col-2, max_row, 
                                             left_down=False, right_down=True, left_up=False, right_up=False
                )
        }
        divide_angle_dict = {**divide_6angle_dict, **divide_18angle_dict}
        
    elif n_divide==18 and start == 10:
        divide_angle_dict = {
            '10': draw_slope_8p3_diagonal(center_row, center_col, min_row, shift_amount=4, 
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_8p3_diagonal(center_row, center_col+1, min_row, shift_amount=4, 
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_8p3_diagonal(center_row, center_col+2, min_row, shift_amount=4, 
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_8p3_diagonal(center_row, center_col+3, min_row, shift_amount=4, 
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_8p3_diagonal(center_row, center_col+4, min_row, shift_amount=4, 
                                             left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '30': draw_slope_1p5_diagonal(center_row, center_col, min_row, 
                                                left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_1p5_diagonal(center_row, center_col+1, min_row, 
                                                    left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '50':draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 4, shift_amount=1, 
                                                   left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '70':draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 6, shift_amount=-1, 
                                                       left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '90': verticle_line(center_row, center_col,  min_row, bend = 'left'
                )+verticle_line(center_row, center_col, min_row, bend = 'right'
                ),
            '110':draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 6, shift_amount=-1, 
                                                   left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '130':draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 4, shift_amount=1, 
                                                   left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '150':draw_slope_1p5_diagonal(center_row, center_col, min_row, 
                                                left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col-1, min_row, 
                                                    left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '170':draw_slope_8p3_diagonal(center_row, center_col, min_row, shift_amount=4, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+1, min_row, shift_amount=4, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+2, min_row, shift_amount=4, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+3, min_row, shift_amount=4, 
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+4, min_row, shift_amount=4, 
                                             left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '190':draw_slope_8p3_diagonal(center_row, center_col,   max_row, shift_amount=4, 
                                         left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+1, max_row, shift_amount=4, 
                                         left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+2, max_row, shift_amount=4, 
                                         left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+3, max_row, shift_amount=4, 
                                         left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+4, max_row, shift_amount=4, 
                                         left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '210':draw_slope_1p5_diagonal(center_row, center_col, max_row, 
                                                left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col-1, max_row, 
                                                    left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '230':draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 4, shift_amount=1, 
                                                   left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '250':draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 6, shift_amount=-1, 
                                                   left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '270':verticle_line(center_row, center_col, max_row, bend = 'left'
                )+verticle_line(center_row, center_col, max_row, bend = 'right'
                ),
            '290':draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 6, shift_amount=-1, 
                                                   left_down=False, right_down=True, left_up=False, right_up=False
                ),
            '310':draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 4, shift_amount=1, 
                                                   left_down=False, right_down=True, left_up=False, right_up=False
                ),
            '330':draw_slope_1p5_diagonal(center_row, center_col, max_row, 
                                                left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col+1, max_row, 
                                                    left_down=False, right_down=True, left_up=False, right_up=False
                ),
            '350':draw_slope_8p3_diagonal(center_row, center_col, max_row, shift_amount=4, 
                                         left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+1, max_row, shift_amount=4, 
                                         left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+2, max_row, shift_amount=4, 
                                         left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+3, max_row, shift_amount=4, 
                                         left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+4, max_row, shift_amount=4, 
                                             left_down=False, right_down=True, left_up=False, right_up=False
                ), }

    elif n_divide==24:
        divide_angle24_dict = {
            '15': draw_slope_8p3_diagonal(center_row, center_col, min_row, shift_amount=2,
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_8p3_diagonal(center_row, center_col+1, min_row, shift_amount=2,
                                         left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_8p3_diagonal(center_row, center_col+2, min_row, shift_amount=2,
                                             left_down=False, right_down=False, left_up=False, right_up=True
                ),
        
            '30': draw_slope_1p5_diagonal(center_row, center_col, min_row, 
                                                left_down=False, right_down=False, left_up=False, right_up=True
                )+draw_slope_1p5_diagonal(center_row, center_col-1, min_row, 
                                                    left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '45': draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 3, shift_amount=1, 
                                                   left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '75': draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 4, shift_amount=-1, 
                                                       left_down=False, right_down=False, left_up=False, right_up=True
                ),
            '90': verticle_line(center_row, center_col, min_row, bend = 'left'
                )+verticle_line(center_row, center_col, min_row, bend = 'right'
                ),
            
            '105':draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 4, shift_amount=-1, 
                                                   left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '135':draw_slope_0p5_diagonal_shift(center_row, center_col, min_row, 3, shift_amount=1, 
                                                       left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '150': draw_slope_1p5_diagonal(center_row, center_col, min_row, 
                                                left_down=False, right_down=False, left_up=True, right_up=False
                )+ draw_slope_1p5_diagonal(center_row, center_col+1, min_row, 
                                                    left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '165': draw_slope_8p3_diagonal(center_row, center_col, min_row, shift_amount=2,
                                             left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col-1, min_row, shift_amount=2,
                                         left_down=False, right_down=False, left_up=True, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col-2, min_row, shift_amount=2,
                                             left_down=False, right_down=False, left_up=True, right_up=False
                ),
            '195': draw_slope_8p3_diagonal(center_row, center_col, max_row, shift_amount=2,
                                             left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col-1, max_row, shift_amount=2,
                                         left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col-2, max_row, shift_amount=2,
                                             left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '210':draw_slope_1p5_diagonal(center_row, center_col, max_row, 
                                                left_down=True, right_down=False, left_up=False, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col+1, max_row, 
                                                    left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '225': draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 3, shift_amount=1, 
                                                   left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '255': draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 4, shift_amount=-1, 
                                                       left_down=True, right_down=False, left_up=False, right_up=False
                ),
            '270':verticle_line(center_row, center_col, max_row, bend = 'left'
                )+verticle_line(center_row, center_col, max_row, bend = 'right'
                ),
            '285': draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 4, shift_amount=-1, 
                                                       left_down=False, right_down=True, left_up=False, right_up=False
                ),
            '315':draw_slope_0p5_diagonal_shift(center_row, center_col, max_row, 3, shift_amount=1, 
                                                   left_down=False, right_down=True, left_up=False, right_up=False
                ),
            '330':draw_slope_1p5_diagonal(center_row, center_col, max_row, 
                                                left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_1p5_diagonal(center_row, center_col-1, max_row, 
                                                    left_down=False, right_down=True, left_up=False, right_up=False
                ),
            '345':draw_slope_8p3_diagonal(center_row, center_col, max_row, shift_amount=2,
                                         left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+1, max_row, shift_amount=2,
                                         left_down=False, right_down=True, left_up=False, right_up=False
                )+draw_slope_8p3_diagonal(center_row, center_col+2, max_row, shift_amount=2,
                                             left_down=False, right_down=True, left_up=False, right_up=False
                ),
        }
        divide_angle_dict = {**divide_6angle_dict, **divide_angle24_dict}
        
        
        
    else:
        print('n_divide unavailable, it needs to be 6,12,18,24 ')
        divide_angle_dict = dict()
        
    divide = [x for v in divide_angle_dict.values() for x in v]
    return divide, divide_angle_dict