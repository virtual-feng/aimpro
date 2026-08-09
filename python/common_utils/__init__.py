import logging
import sys
import datetime
import subprocess
import pandas as pd
import os 

def setup_logger(log_level, log_file=None):
    logger=logging.getLogger()

    for handler in logger.handlers:
        logger.removeHandler(handler)
    
    f=logging.Formatter('%(asctime)s\t%(name)s\t %(levelname)s\t%(module)s\t%(funcName)s\t%(message)s')
    
    h=logging.StreamHandler(sys.stdout)
    if log_file:
        path, file_name=os.path.split(log_file)
        if not os.path.exists(path):
            os.makedirs(path) 
        h=logging.FileHandler(log_file, encoding='utf-8')

    h.setFormatter(f)
    l=logging.getLogger()
    l.setLevel(log_level)
    l.addHandler(h)

def call_command_line(cmd_line):
    logging.info(f"start run : {cmd_line}")
    process=subprocess.Popen(cmd_line,
                         stdin=None,
                         stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE,
                         universal_newlines=True,
                         text=True, 
                         bufsize=0,
                         shell=True)
    stdout, stderr = process.communicate()
    if stderr:
        logging.error(stderr)
    logging.info(f"end run : {cmd_line}")
    return stdout, stderr

def smooth_active_camera_index(ts, min_sequence_len=2): #2 means 1 second. 
    
    # Step 1: Compress array into explicit segments: [{'val': camera_id, 'len': frame_count}, ...]
    segments = []
    curr_val = ts[0]
    curr_len = 1
    
    for val in ts[1:]:
        if val == curr_val:
            curr_len += 1
        else:
            segments.append({'val': curr_val, 'len': curr_len})
            curr_val = val
            curr_len = 1
    segments.append({'val': curr_val, 'len': curr_len})
    
    # Step 2: Iteratively resolve segments shorter than the threshold
    changed = True
    while changed:
        changed = False
        for i in range(len(segments)):
            if segments[i]['len'] < min_sequence_len:
                has_left = i > 0
                has_right = i < len(segments) - 1
                
                if has_left and has_right:
                    left_valid = segments[i-1]['len'] >= min_sequence_len
                    right_valid = segments[i+1]['len'] >= min_sequence_len
                    
                    # Rule 1: Prioritise a valid neighbour over an invalid one
                    if left_valid and not right_valid:
                        target_idx = i - 1
                    elif right_valid and not left_valid:
                        target_idx = i + 1
                    else:
                        # Rule 2 & 3: Compare lengths. If equal, tie-break to the left (i-1)
                        if segments[i-1]['len'] >= segments[i+1]['len']:
                            target_idx = i - 1
                        else:
                            target_idx = i + 1
                elif has_left:
                    target_idx = i - 1
                elif has_right:
                    target_idx = i + 1
                else:
                    # Entire array is shorter than the threshold
                    break
                
                # Absorb the short segment's duration into the target neighbour
                segments[target_idx]['len'] += segments[i]['len']
                segments.pop(i)
                
                # Cleanup: Collapse adjacent segments that now share the same value
                j = 0
                while j < len(segments) - 1:
                    if segments[j]['val'] == segments[j+1]['val']:
                        segments[j]['len'] += segments[j+1]['len']
                        segments.pop(j+1)
                    else:
                        j += 1
                        
                changed = True
                break  # Restart scanning loop with updated segments
                
    # Step 3: Reconstruct the flat array from the smoothed segments
    smoothed_ac = []
    for seg in segments:
        smoothed_ac.extend([seg['val']] * seg['len'])
    return smoothed_ac


def save_df(df, csv_file): 
    #automatically save a parquet file for easier read back. 
    if csv_file.lower().endswith('.csv'): 
        parquet_file=csv_file[:-4]+ ".parquet"
        df.to_csv(csv_file, index=False)
        df.to_parquet(parquet_file)
        

if __name__ == "__main__":
    import argparse
    setup_logger('INFO')
    stdout, stderror = call_command_line("ls -latr")
    print("----------------stdout------------------")
    print(stdout)
    print("----------------stderror------------------")
    if stderror: 
        print(stderror)
    else: 
        print("stderror is None ")
        
    stdout, stderror = call_command_line("Bla Bal")
    print("----------------stdout------------------")
    print(stdout)
    print("----------------stderror------------------")
    print(stderror)
    

