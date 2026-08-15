import os 
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path
import shutil
from common_utils import call_command_line
from ml.detectors_v2 import ObjectDetector
from video.synchronizer import * 
from video.ffmpeg_wrapper import * 
import pandas as pd 
import fnmatch
import logging
from common_utils.workspace import Workspace
from multi_cam_switch_v2.ffmpeg_cmd_string_gen import * 

script_name = Path(__file__).name
installation_dir=Path(__file__).resolve().parent.parent.parent
load_dotenv(dotenv_path=os.path.join(installation_dir,'.env'))
video_fps=60


class VideoComposer(): 
    def __init__(self,workspace,ouput_video_file, active_index_decision_file, pip=True, watermark=True):
        self.workspace=workspace
        self.output_video_file=ouput_video_file
        self.active_index_decision_file=active_index_decision_file
        self.pip=pip 
        self.watermark=watermark
    
    @staticmethod
    def gen_cmds_from_ac_df(mdf, output_fps=60, logo_file_path_name=None, pip=True ):
        def gen_cmd(start_row, end_row):
            start_row, end_row=start_row._asdict(), end_row._asdict()

            #if timeout or break, don't bother produce any command. 
            active_camera_index = start_row['active_camera_index']
            if active_camera_index==-1: 
                return None 

            #start offset . 
            video_start_offset = start_row[f'start_offset_{active_camera_index}']
            start_hhmmss=format_seconds_to_hhmmss(start_row['ms_rounded']/1000 + video_start_offset) 
            end_hhmmss=format_seconds_to_hhmmss(end_row['ms_rounded']/1000 + video_start_offset )
            main_video_file_name=start_row[f"video_file_{active_camera_index}"]
                
            if pip: 
                pip_camera_index=1 if active_camera_index==0 else 0
                pip_video_offset = start_row[f'start_offset_{pip_camera_index}']                
                
                pip_start_hhmmss=format_seconds_to_hhmmss(start_row["ms_rounded"]/1000 + pip_video_offset )
                pip_video_file_name=start_row[f"video_file_{pip_camera_index}"]
                duration = (end_row["ms_rounded"]-start_row["ms_rounded"])/1000.0
            
                if logo_file_path_name: 
                    cmd= cut_watermark_pip_encode_cmd( 
                            main_video_file_name, start_hhmmss, duration, 
                            pip_video_file_name, pip_start_hhmmss,
                            logo_file_path_name,
                            "part_to_be_replaced", output_fps=output_fps)
                else: 
                    cmd=  cut_pip_encode_cmd( main_video_file_name, start_hhmmss, duration, 
                            pip_video_file_name, pip_start_hhmmss,
                            "part_to_be_replaced", output_fps=output_fps)
            else: 
                if logo_file_path_name: 
                    cmd=cut_watermark_encode_cmd(main_video_file_name, logo_file_path_name, start_hhmmss, end_hhmmss, "part_to_be_replaced", output_fps=output_fps)
                else: 
                    cmd= cut_encode_cmd(main_video_file_name, start_hhmmss, end_hhmmss, "part_to_be_replaced", output_fps=output_fps)
            logging.info(f"{cmd}")
            return cmd 
        start_r, last_r=None, None  
        cmds=[]
        for r in mdf.itertuples():
            if start_r is None: 
                start_r, last_r=r, r 
                continue
            else: 
                if r.active_camera_index!=last_r.active_camera_index: 
                    cmds.append(gen_cmd(start_r, last_r))
                    start_r, last_r=r, r 
                else:
                    last_r=r 

        if start_r and last_r: 
            cmds.append(gen_cmd(start_r,last_r))       
        return [ c for c in cmds if c is not None]

    @staticmethod
    def post_process_extract_cmds(extract_cmds, workspace_dir): 
        def rpl(index, cmd): 
            part=os.path.join(workspace_dir, f"part-{index}.MP4")
            return cmd.replace('part_to_be_replaced', part)
        extract_cmds= [rpl(i,c) for i, c in enumerate(extract_cmds) ]
        text="\n".join(extract_cmds)
        with open(os.path.join(workspace_dir,'extract_part.sh'), 'w') as h: 
            h.write(text)
        return extract_cmds

    @staticmethod
    def gen_concat_command(workspace_dir, part_file_name_pattern, output_file_name_path): 
            part_list=list(fnmatch.filter(os.listdir(workspace_dir), part_file_name_pattern))
            part_list.sort(key=lambda fn: int(fn.split(".")[0].split("-")[-1]))
            list_file_name=os.path.join(workspace_dir, 'part-list.txt')
            with open(list_file_name, 'w') as h: 
                for p in part_list:
                    h.write(f"file '{p}' \n")
            return   f"ffmpeg -f concat -safe 0 -i {list_file_name} -c copy {output_file_name_path}"


    def process(self):
        if self.watermark: 
            logo_file_path_name=self.workspace.logo_file_path_name
        else: 
            logo_file_path_name=None 

        mdf=pd.read_parquet(os.path.join(self.workspace.dir, self.active_index_decision_file))
        
        effective_active_camera_indexes= [i for i in mdf.active_camera_index.unique() if i>=0]
        pip=self.pip and len(effective_active_camera_indexes)==2
        
        cmds = VideoComposer.gen_cmds_from_ac_df(mdf, 
                                   output_fps=video_fps, 
                                   logo_file_path_name=logo_file_path_name, 
                                   pip=pip )
        
        VideoComposer.post_process_extract_cmds(cmds, self.workspace.dir)
        cmd_line=f"bash {self.workspace.dir}/extract_part.sh"
        call_command_line(cmd_line)
        
        cmd =  VideoComposer.gen_concat_command(self.workspace.dir, "part*.MP4",self.output_video_file)
        call_command_line(cmd)
        

import argparse
def analyze_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--root_folder", type=str,   help="the root dir of all video files, optional.")
    parser.add_argument("-i", "--input_files", nargs="+" , type=str,   help="video files from 2 or more cameras. If root_folder specified, we assume all video files are under the same root folder.")
    parser.add_argument("-o", "--output_file", type=str,   help="the output file name. If root_folder specified , the output file will be under the root folder.")
    parser.add_argument("-s", "--active_cam_strategy", choices=['N', 'A'], default="N")
        
    parser.add_argument('-p', '--pip', choices=['Y', 'N'], default="Y")
    parser.add_argument('-w', '--watermark', choices=['Y', 'N'], default="Y")
    parser.add_argument('-c', '--cleanup', choices=['Y', 'N'], default="Y")
    
    return parser.parse_args()
    
import time
def time_it(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        delta = end-start
        minutes, seconds = int(delta//60), int(delta%60) 
        print(f"{func.__name__} took {minutes} minutes and {seconds} seconds. ")
        return result
    return wrapper

if __name__ == "__main__":
    from common_utils import setup_logger
    from datetime import datetime
    from multi_cam_switch_v2.clip_picker import ClipPicker
    from multi_cam_switch_v2.clip_picker_with_motion import ClipPickerWithMotion
        
    from multi_cam_switch_v2.frame_extractor import FrameExtractor
        
    
    import glob 
    log_dir=os.getenv('log_dir')
    setup_logger('INFO', log_file=os.path.join(log_dir, f"{script_name}.log"))
    args = analyze_args()
    workspace=Workspace(Path(__file__).name)
            
    try:
        video_files, output_file=args.input_files, args.output_file
        if args.root_folder: 
            video_files=[os.path.join(args.root_folder, v) for v in video_files]
            output_file=os.path.join(args.root_folder, output_file)
        
        active_cam_strategy= args.active_cam_strategy.upper()        
        if active_cam_strategy=='N':
            active_cam_strategy='num_first'
        else: 
            active_cam_strategy='area_first'

        @time_it
        def extract_frames():
            FrameExtractor(video_files, workspace ).process()
        extract_frames()

        @time_it
        def pick_clips():
            return ClipPicker(video_files, workspace , active_index_strategy=active_cam_strategy).process()
        active_camera_decision_file = pick_clips()

        # @time_it
        # def pick_clips():
        #     return ClipPickerWithMotion(video_files, workspace ).process()
        # active_camera_decision_file = pick_clips()

        @time_it
        def compose():
            VideoComposer(workspace,output_file, active_camera_decision_file, args.pip.upper()=='Y', args.watermark.upper()=='Y').process()
        compose()

        # fix the iphone ffmpeg -i iphone.mp4 -vcodec libx264 -crf 18 -r 30 -pix_fmt yuv420p fixed_iphone.mp4
    finally:
        if args.cleanup=='Y':
            workspace.remove_workspace()
        
