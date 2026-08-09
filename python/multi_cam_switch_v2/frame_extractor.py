import logging
import fnmatch
import shutil
from pathlib import Path
import os 
from ml.detectors_v2 import ObjectDetector
from video.ffmpeg_wrapper import  extract_frames_from_synched_video
from multi_cam_switch.workspace import Workspace
import glob
from common_utils import save_df, smooth_active_camera_index
from video.synchronizer import find_offset_seconds, format_seconds_to_hhmmss
from video.ffmpeg_wrapper import get_video_duration, extract_frames_from_video
import pandas  as pd
import numpy as np  
import re 
import cv2 

extract_fps=6
extract_img_fmt="jpg"

def s_ms_offset_to_frame_file_name(s, ms, offset,ext): 
    return f"{s}-{ms}-({offset}).{ext}"

file_name_pattern = re.compile(r"^(\d+)-(\d+)-\((-?[\d.]+)\).+$")

def frame_file_name_to_s_ms_offset(f): 
    m = file_name_pattern.match(f)
    if m : 
        return int(m.group(1)), int(m.group(2)), float(m.group(3))
    return None, None, None 
                    

class FrameExtractor(): 
    def __init__(self, 
                 video_files,
                 workspace):
        self.video_files=video_files
        self.workspace=workspace
        
    def synchroize(self): 
        #use video 0 as reference, all offset of video 1, 2... are related to  video 0. 
        ref_video_file=self.video_files[0]
        def calc_offset(video): 
            if ref_video_file==video: 
                return 0 
            else: 
                offset, meaning = find_offset_seconds(self.workspace.dir,ref_video_file,video)
                logging.info(f"{video} offset related to ref_video: {offset}, {meaning}")
                return offset
        
        offsets=[calc_offset(f) for f in self.video_files]
        the_latest_start_time=max(offsets)
        
        #if we assume ref video started at time 0, thenn ref video finished at 0+ref_duration. 
        #similarly, a video with offset to ref video, then video started at offset, and complete at offset +duration. 
        video_durations =[get_video_duration(f) for f in self.video_files]
        video_finish_time =[o+d for o,d in zip(offsets, video_durations)]
        the_earliest_finish_time=min(video_finish_time)
        usable_duration = the_earliest_finish_time-the_latest_start_time
        
        self.offset_and_usable_windows= list(zip (
            self.video_files, 
            #the start and end of the usable window.
            [ (the_latest_start_time-o, the_latest_start_time-o+usable_duration) for o in offsets] 
        ))
        #for video below 
        #A:----12345678# 
        #B:-------1234567890#  
        #C:--123456789
        #Videos:                A,  B,   C
        #offset:                0,  3,   -2 
        #duration:              8,  10,  9 
        #finish time(absolute): 8,  13,  7
        #latest start time(absolute): 3 (max offset)
        #earlist finish time (absolute): 7
        #usable duration: 7-3=4
        #usable windows: (3,7), (0,4),(5,9)    
        #offset to itself original: 3, 0, 5 


    def extract_frames(self): 
        file_name_pattern=f"%d.{extract_img_fmt}"
        for i, (video_file,  (start_seconds,end_seconds))  in enumerate(self.offset_and_usable_windows): 
            ith_video_frame_dir=os.path.join(self.workspace.dir, f"frames_of_video_{i}")
            Path(ith_video_frame_dir).mkdir(parents=True, exist_ok=True)

            frames = list(fnmatch.filter(os.listdir(ith_video_frame_dir), f"*.{extract_img_fmt}") )    
            if not frames:
                ouput_path_pattern = os.path.join(ith_video_frame_dir, file_name_pattern)
                start, end = format_seconds_to_hhmmss(start_seconds), format_seconds_to_hhmmss(end_seconds)
                extract_frames_from_video(video_file, start, end, extract_fps, ouput_path_pattern) 
            else:
                logging.info(f"frames found, assume extraction has ever been done. ")
                continue 
        
            def rename_img_file_to_s_ms(file_name):
                parts=file_name.split(".")
                file_index, ext=int(parts[0])-1, parts[1]
                s, index_in_second=divmod(file_index,extract_fps)
                ms=int(index_in_second*1000/extract_fps)
                new_file_name=s_ms_offset_to_frame_file_name(s, ms, start_seconds, ext)
                shutil.move(os.path.join(ith_video_frame_dir, file_name), os.path.join(ith_video_frame_dir,new_file_name))
            
            frames = list(fnmatch.filter(os.listdir(ith_video_frame_dir), f"*.{extract_img_fmt}") )    
            [rename_img_file_to_s_ms(fn) for fn in frames]

            frames = list(fnmatch.filter(os.listdir(ith_video_frame_dir), f"*.{extract_img_fmt}") )    
            df=pd.DataFrame(data=frames, columns=['file_name'])
            def to_time_ms(s):
                s, ms, _ =frame_file_name_to_s_ms_offset(s)
                return s*1000 +ms 
            def round_ms_to_half_second(ms):
                hs_2_ms=500
                s, only_ms= divmod(ms, hs_2_ms)
                only_ms=0 if only_ms<hs_2_ms else hs_2_ms 
                return s*hs_2_ms + only_ms
            df.insert(loc=0, column=f"ms", value=df.file_name.apply(to_time_ms))
            df.insert(loc=1, column=f"ms_rounded", value=df.ms.apply(round_ms_to_half_second))
            df.sort_values(by='ms', inplace=True)
            save_df(df, os.path.join(ith_video_frame_dir,'frames.csv'))

    def process(self): 
        self.synchroize()
        self.extract_frames()    

if __name__ == "__main__":
    from dotenv import load_dotenv
    from common_utils import setup_logger
    from common_utils.workspace import Workspace
    import argparse
    def analyze_args():
        parser = argparse.ArgumentParser()
        parser.add_argument("-r", "--root_folder", type=str,   help="the root dir of all video files, optional.")
        parser.add_argument("-v", "--video_files", nargs="+" , type=str,   help="video files from 2 or more camerasl. If root_folder specified, we assume all video files are under the same root folder.")
        return parser.parse_args()
    
    script_name = Path(__file__).name
    installation_dir=Path(__file__).resolve().parent.parent.parent
    load_dotenv(dotenv_path=os.path.join(installation_dir,'.env'))
    setup_logger('INFO')
    args = analyze_args()
    wsp = Workspace(script_name)
    
    video_files = args.video_files
    if len(video_files)<2: 
        print (f"please provide at least two  video files.")
        exit(0)

    if args.root_folder: 
        video_files=[os.path.join(args.root_folder, v) for v in video_files]


    #two tests
    # f1 ="123-45-(6.789).jpg"
    # print(frame_file_name_to_s_ms_offset(f1) )

    # f1 ="123-45-(-0.789).jpg"
    # print(frame_file_name_to_s_ms_offset(f1) )
    

        
    cp =FrameExtractor(video_files, wsp )
    cp.process()
